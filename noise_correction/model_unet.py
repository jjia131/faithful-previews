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


class ResUNet(nn.Module):
    """
    Pure one-shot mapping model:
      Input :  [B,3,H,W] (xT_init)
      Output:  [B,3,H,W] (delta)
    """
    def __init__(self, in_ch: int = 3, out_ch: int = 3, base: int = 64, depth: int = 4):
        super().__init__()
        assert depth >= 2

        self.in_conv = nn.Conv2d(in_ch, base, 3, padding=1)

        enc_chs = [base * (2 ** i) for i in range(depth)]
        self.enc_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()

        ch = base
        for i in range(depth):
            outc = enc_chs[i]
            self.enc_blocks.append(nn.Sequential(
                ResBlock(ch, outc),
                ResBlock(outc, outc),
            ))
            ch = outc
            if i != depth - 1:
                self.downs.append(Down(ch))

        self.mid = nn.Sequential(
            ResBlock(ch, ch),
            ResBlock(ch, ch),
        )

        self.ups = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()

        for i in reversed(range(depth - 1)):
            self.ups.append(Up(ch))
            skip_ch = enc_chs[i]
            self.dec_blocks.append(nn.Sequential(
                ResBlock(ch + skip_ch, skip_ch),
                ResBlock(skip_ch, skip_ch),
            ))
            ch = skip_ch

        self.out_norm = nn.GroupNorm(num_groups=min(8, ch), num_channels=ch)
        self.out_conv = nn.Conv2d(ch, out_ch, 3, padding=1)

    def forward(self, x):
        h = self.in_conv(x)

        skips = []
        for i, block in enumerate(self.enc_blocks):
            h = block(h)
            skips.append(h)
            if i < len(self.downs):
                h = self.downs[i](h)

        h = self.mid(h)

        skips = skips[:-1]
        for up, dec in zip(self.ups, self.dec_blocks):
            h = up(h)
            skip = skips.pop()
            if h.shape[-2:] != skip.shape[-2:]:
                Hs, Ws = skip.shape[-2], skip.shape[-1]
                h = h[..., :Hs, :Ws]
            h = torch.cat([h, skip], dim=1)
            h = dec(h)

        h = F.silu(self.out_norm(h))
        return self.out_conv(h)
