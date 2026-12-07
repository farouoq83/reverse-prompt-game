"""Semantic similarity (CLIP cosine) and the 64x64 spatial divergence heatmap."""
from __future__ import annotations

import io
import threading

import numpy as np
from PIL import Image

from . import config


def load_image(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


# ----------------------------------------------------------------- embeddings
_clip_lock = threading.Lock()
_clip = None


def _get_clip():
    global _clip
    with _clip_lock:
        if _clip is None:
            import torch  # noqa: F401  (lazy: only needed in clip mode)
            from transformers import CLIPModel, CLIPProcessor

            model = CLIPModel.from_pretrained(config.CLIP_MODEL).eval()
            proc = CLIPProcessor.from_pretrained(config.CLIP_MODEL)
            _clip = (model, proc)
    return _clip


def _get_open_clip():
    global _clip
    with _clip_lock:
        if _clip is None:
            import open_clip
            from huggingface_hub import hf_hub_download
            from safetensors import safe_open

            arch = "ViT-L-14-336"
            repo = "timm/vit_large_patch14_clip_336.openai"
            rev = "81e38efc4637de5023b10e75a7f9bd1c6fa6b010"
            clip_path = hf_hub_download(repo, "open_clip_model.safetensors", revision=rev, local_files_only=True)
            model, _, preprocess = open_clip.create_model_and_transforms(arch, force_quick_gelu=True, pretrained=None)
            with safe_open(clip_path, framework="pt", device="cpu") as f:
                vis_sd = {k[len("visual."):]: f.get_tensor(k) for k in f.keys() if k.startswith("visual.")}
            model.visual.load_state_dict(vis_sd, strict=True)
            visual = model.visual.eval().requires_grad_(False)
            _clip = (visual, preprocess)
    return _clip


def embed(data: bytes) -> np.ndarray:
    """L2-normalised image embedding."""
    img = load_image(data)
    if config.SCORER_MODE == "open_clip":
        import torch

        visual, preprocess = _get_open_clip()
        with torch.inference_mode():
            feats = visual(preprocess(img).unsqueeze(0))
        v = feats[0].cpu().numpy().astype(np.float64)
    elif config.SCORER_MODE == "clip":
        import torch

        model, proc = _get_clip()
        with torch.no_grad():
            feats = model.get_image_features(**proc(images=img, return_tensors="pt"))
        v = feats[0].numpy().astype(np.float64)
    else:  # mock: centred 16x16 RGB thumbnail
        v = (np.asarray(img.resize((16, 16), Image.BILINEAR), dtype=np.float64) / 255.0 - 0.5).ravel()
    n = np.linalg.norm(v)
    return v / n if n else v


def cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d else 0.0


def to_percent(cos: float) -> float:
    """Map raw cosine to the 0-100 progress meter (floor is calibratable)."""
    f = config.COSINE_FLOOR
    return round(max(0.0, min(1.0, (cos - f) / (1.0 - f))) * 100.0, 1)


def similarity_percent(guess_emb, target_emb) -> float:
    return to_percent(cosine(guess_emb, target_emb))


# -------------------------------------------------------------------- heatmap
def downsample(img: Image.Image, n: int = config.HEATMAP_SIZE) -> np.ndarray:
    return np.asarray(img.resize((n, n), Image.BOX), dtype=np.float64)


def heatmap(target_grid: np.ndarray, guess_img: Image.Image) -> list[list[int]]:
    """Per-cell chromatic+luminance difference, quantised to 0-100.

    Pure numpy, no ML inference: cheap enough for any host."""
    g = downsample(guess_img, target_grid.shape[0])
    chroma = np.linalg.norm(g - target_grid, axis=2) / (255.0 * np.sqrt(3))
    lum_w = np.array([0.299, 0.587, 0.114])
    lum = np.abs(g @ lum_w - target_grid @ lum_w) / 255.0
    diff = np.clip(0.6 * chroma + 0.4 * lum, 0, 1)
    # gamma lifts small differences so subtle mismatches are still visible
    return np.rint((diff ** 0.7) * 100).astype(int).tolist()
