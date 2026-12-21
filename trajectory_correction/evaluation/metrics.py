"""The two semantic ranking metrics used by this project: ImageReward and PickScore."""
import os
import tempfile
import torch
from PIL import Image

class MetricSet:
    def __init__(self, device):
        self.device = device
        self.available = {"pickscore": False, "imagereward": False}
        self.models = {}
        try:
            from transformers import AutoProcessor, AutoModel
            proc = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
            model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").eval().to(device)
            model.requires_grad_(False)
            self.models["pickscore"] = (proc, model)
            self.available["pickscore"] = True
        except Exception as e:
            print(f"[skip] PickScore: {e}")
        try:
            import ImageReward as RM
            self.models["imagereward"] = RM.load("ImageReward-v1.0")
            self.available["imagereward"] = True
        except Exception as e:
            print(f"[skip] ImageReward: {e}")
        if not any(self.available.values()):
            raise RuntimeError("Could not load ImageReward or PickScore; see README optional scorer dependencies.")

    @torch.inference_mode()
    def _pickscore(self, image, prompt):
        proc, model = self.models["pickscore"]
        image_in = proc(images=[image], return_tensors="pt", padding=True, truncation=True, max_length=77).to(self.device)
        text_in = proc(text=prompt, return_tensors="pt", padding=True, truncation=True, max_length=77).to(self.device)
        image_emb = model.get_image_features(**image_in)
        text_emb = model.get_text_features(**text_in)
        image_emb = image_emb / image_emb.norm(dim=-1, keepdim=True)
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
        return float((model.logit_scale.exp() * text_emb @ image_emb.T).item())

    def _imagereward(self, image, prompt):
        model = self.models["imagereward"]
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            image.save(f.name); path = f.name
        try:
            score = model.score(prompt, [path])
        finally:
            os.unlink(path)
        return float(score[0]) if isinstance(score, (list, tuple)) else float(score)

    def score(self, image: Image.Image, prompt: str):
        out = {}
        if self.available["imagereward"]:
            out["imagereward"] = self._imagereward(image, prompt)
        if self.available["pickscore"]:
            out["pickscore"] = self._pickscore(image, prompt)
        return out
