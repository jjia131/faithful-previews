import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups=min(groups, in_ch), num_channels=in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)

        self.norm2 = nn.GroupNorm(num_groups=min(groups, out_ch), num_channels=out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)

        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    """Spatial self-attention with multi-head scaled dot-product attention."""
    def __init__(self, ch: int, num_heads: int = 8, groups: int = 8):
        super().__init__()
        assert ch % num_heads == 0, f"ch={ch} must be divisible by num_heads={num_heads}"
        self.norm = nn.GroupNorm(num_groups=min(groups, ch), num_channels=ch)
        self.attn = nn.MultiheadAttention(embed_dim=ch, num_heads=num_heads, batch_first=True)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        # flatten spatial dims → sequence
        h = h.reshape(B, C, H * W).permute(0, 2, 1)   # [B, H*W, C]
        h, _ = self.attn(h, h, h, need_weights=False)
        h = h.permute(0, 2, 1).reshape(B, C, H, W)
        return x + h                                    # residual


class Down(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 4, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Up(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.tconv = nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1)

    def forward(self, x):
        return self.tconv(x)


class ResUNetAttn(nn.Module):
    """
    ResUNet with self-attention injected at the two deepest spatial scales
    (depth-1 = 32x32 @ 512ch and depth-2 = 64x64 @ 256ch by default).

    Input :  [B, 3, H, W]  (x_T_init)
    Output:  [B, 3, H, W]  (delta)
    """
    def __init__(
        self,
        in_ch: int = 3,
        out_ch: int = 3,
        base: int = 64,
        depth: int = 4,
        attn_levels: tuple = (2, 3),   # level indices (0-based) where attention is added
        num_heads: int = 8,
    ):
        super().__init__()
        assert depth >= 2

        self.in_conv = nn.Conv2d(in_ch, base, 3, padding=1)

        enc_chs = [base * (2 ** i) for i in range(depth)]
        self.enc_blocks = nn.ModuleList()
        self.enc_attns = nn.ModuleList()   # one entry per level (Identity if no attn)
        self.downs = nn.ModuleList()

        ch = base
        for i in range(depth):
            outc = enc_chs[i]
            self.enc_blocks.append(nn.Sequential(
                ResBlock(ch, outc),
                ResBlock(outc, outc),
            ))
            ch = outc
            self.enc_attns.append(
                SelfAttention(ch, num_heads=num_heads) if i in attn_levels else nn.Identity()
            )
            if i != depth - 1:
                self.downs.append(Down(ch))

        self.mid = nn.Sequential(
            ResBlock(ch, ch),
            SelfAttention(ch, num_heads=num_heads),
            ResBlock(ch, ch),
            SelfAttention(ch, num_heads=num_heads),
        )

        self.ups = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        self.dec_attns = nn.ModuleList()

        for i in reversed(range(depth - 1)):
            self.ups.append(Up(ch))
            skip_ch = enc_chs[i]
            self.dec_blocks.append(nn.Sequential(
                ResBlock(ch + skip_ch, skip_ch),
                ResBlock(skip_ch, skip_ch),
            ))
            ch = skip_ch
            self.dec_attns.append(
                SelfAttention(ch, num_heads=num_heads) if i in attn_levels else nn.Identity()
            )

        self.out_norm = nn.GroupNorm(num_groups=min(8, ch), num_channels=ch)
        self.out_conv = nn.Conv2d(ch, out_ch, 3, padding=1)

    def forward(self, x):
        h = self.in_conv(x)

        skips = []
        for i, (block, attn) in enumerate(zip(self.enc_blocks, self.enc_attns)):
            h = block(h)
            h = attn(h)
            skips.append(h)
            if i < len(self.downs):
                h = self.downs[i](h)

        h = self.mid(h)

        skips = skips[:-1]
        for up, dec, attn in zip(self.ups, self.dec_blocks, self.dec_attns):
            h = up(h)
            skip = skips.pop()
            if h.shape[-2:] != skip.shape[-2:]:
                h = h[..., :skip.shape[-2], :skip.shape[-1]]
            h = torch.cat([h, skip], dim=1)
            h = dec(h)
            h = attn(h)

        h = F.silu(self.out_norm(h))
        return self.out_conv(h)
