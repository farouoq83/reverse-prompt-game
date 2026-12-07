"""Semantic similarity (GPU/CPU CLIP cosine) and the 64x64 spatial divergence heatmap."""
from __future__ import annotations

import io
import threading

import numpy as np
from PIL import Image

from . import config

_LUM_W = np.array([0.299, 0.587, 0.114], dtype=np.float32)
_INV_CHROMA = np.float32(1.0 / (255.0 * np.sqrt(3.0)))
_INV_255 = np.float32(1.0 / 255.0)


def load_image(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


# ----------------------------------------------------------------- embeddings
_clip_lock = threading.Lock()
_clip = None


def _resolve_clip_device() -> str:
    import torch

    if config.CLIP_DEVICE == "cpu":
        return "cpu"
    if config.CLIP_DEVICE == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _get_clip():
    global _clip
    with _clip_lock:
        if _clip is None:
            import torch
            from transformers import CLIPModel, CLIPProcessor

            dev = _resolve_clip_device()
            dtype = torch.bfloat16 if dev == "cuda" else torch.float32
            model = CLIPModel.from_pretrained(config.CLIP_MODEL, torch_dtype=dtype).to(dev).eval()
            proc = CLIPProcessor.from_pretrained(config.CLIP_MODEL)
            _clip = (model, proc, dev, dtype)
    return _clip


def _get_open_clip():
    global _clip
    with _clip_lock:
        if _clip is None:
            import open_clip
            import torch
            from huggingface_hub import hf_hub_download
            from safetensors import safe_open

            dev = _resolve_clip_device()
            dtype = torch.bfloat16 if dev == "cuda" else torch.float32
            arch = "ViT-L-14-336"
            repo = "timm/vit_large_patch14_clip_336.openai"
            rev = "81e38efc4637de5023b10e75a7f9bd1c6fa6b010"
            clip_path = hf_hub_download(repo, "open_clip_model.safetensors", revision=rev, local_files_only=True)

            # Meta-device init avoids allocating ~1.7 GB of throwaway FP32 CPU weights
            model, _, preprocess = open_clip.create_model_and_transforms(
                arch, force_quick_gelu=True, pretrained=None, device="meta"
            )
            visual = model.visual
            del model
            with safe_open(clip_path, framework="pt", device="cpu") as f:
                vis_sd = {
                    k[len("visual."):]: f.get_tensor(k).to(device=dev, dtype=dtype)
                    for k in f.keys()
                    if k.startswith("visual.")
                }
            visual.load_state_dict(vis_sd, strict=True, assign=True)
            del vis_sd
            visual = visual.eval().requires_grad_(False)
            mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev, dtype=dtype).view(1, 3, 1, 1)
            std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev, dtype=dtype).view(1, 3, 1, 1)
            _clip = (visual, preprocess, dev, dtype, mean, std)
    return _clip


def embed_image(img: Image.Image, arr: np.ndarray | None = None) -> np.ndarray:
    """L2-normalised image embedding directly from an in-memory PIL image / RGB array."""
    if config.SCORER_MODE == "open_clip":
        import torch
        import torch.nn.functional as F

        visual, preprocess, dev, dtype, mean, std = _get_open_clip()
        with torch.inference_mode():
            if dev == "cuda":
                if arr is None:
                    arr = np.asarray(img, dtype=np.uint8)
                arr_c = np.ascontiguousarray(arr, dtype=np.uint8)
                t = (
                    torch.from_numpy(arr_c)
                    .to(device=dev, non_blocking=True)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .float()
                    .div_(255.0)
                )
                if t.shape[-2:] != (336, 336):
                    t = F.interpolate(t, size=(336, 336), mode="bicubic", align_corners=False, antialias=True)
                    t.clamp_(0.0, 1.0)
                t = (t.to(dtype) - mean) / std
                feats = visual(t)
            else:
                feats = visual(preprocess(img).unsqueeze(0))
        v = feats[0].float().cpu().numpy().astype(np.float64)
    elif config.SCORER_MODE == "clip":
        import torch

        model, proc, dev, dtype = _get_clip()
        with torch.inference_mode():
            inputs = proc(images=img, return_tensors="pt")
            inputs = {k: v.to(dev) for k, v in inputs.items()}
            if dtype == torch.bfloat16 and "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
            feats = model.get_image_features(**inputs)
        v = feats[0].float().cpu().numpy().astype(np.float64)
    else:  # mock: centred 16x16 RGB thumbnail
        v = (np.asarray(img.resize((16, 16), Image.BILINEAR), dtype=np.float64) / 255.0 - 0.5).ravel()
    n = np.linalg.norm(v)
    return v / n if n else v


def embed(data: bytes) -> np.ndarray:
    """L2-normalised image embedding from encoded image bytes."""
    return embed_image(load_image(data))


def warmup() -> None:
    """Preload CLIP scorer and warm up CUDA kernels."""
    if config.SCORER_MODE not in ("open_clip", "clip"):
        return
    dummy = np.zeros((512, 512, 3), dtype=np.uint8)
    embed_image(Image.fromarray(dummy), dummy)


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
    return np.asarray(img.resize((n, n), Image.BOX), dtype=np.float32)


def heatmap(target_grid: np.ndarray, guess_img: Image.Image) -> list[list[int]]:
    """Per-cell chromatic+luminance difference, quantised to 0-100.

    Uses Pillow SIMD Image.BOX + float32 NumPy (~0.45 ms per 512px image)."""
    tg = target_grid if target_grid.dtype == np.float32 else target_grid.astype(np.float32)
    g = downsample(guess_img, tg.shape[0])
    d_rgb = g - tg
    chroma = np.sqrt(np.einsum("ijk,ijk->ij", d_rgb, d_rgb)) * _INV_CHROMA
    lum = np.abs(d_rgb @ _LUM_W) * _INV_255
    diff = np.clip(0.6 * chroma + 0.4 * lum, 0.0, 1.0)
    # gamma lifts small differences so subtle mismatches are still visible
    return np.rint((diff ** 0.7) * 100.0).astype(np.int32).tolist()
