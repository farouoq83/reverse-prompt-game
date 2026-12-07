"""Image synthesis: local Jeveration-Enhanced, fal.ai FLUX.1 [schnell], or deterministic mock."""
from __future__ import annotations

import asyncio
import gc
import hashlib
import io
import random
import re
import sys
import threading

import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from . import config

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "with", "and", "to", "by", "over",
    "through", "like", "from", "for", "is", "are", "made", "that", "where", "its",
}


def tokenize(prompt: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", prompt.lower())
    out = []
    for w in words:
        if w in STOPWORDS:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return sorted(set(out))


def _h(s: str) -> bytes:
    return hashlib.sha256(s.encode()).digest()


def _encode_jpeg(img: Image.Image, quality: int | None = None) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality or config.JPEG_QUALITY)
    return buf.getvalue()


def _enhance_pil(img: Image.Image, strength: float = 0.30) -> Image.Image:
    """Luma-only detail enhancement matching Jeveration-Enhanced without extra numpy round-trips."""
    if strength <= 0:
        return img
    y, cb, cr = img.convert("YCbCr").split()
    y = y.filter(ImageFilter.UnsharpMask(radius=1.2, percent=int(round(80 * strength)), threshold=3))
    out = Image.merge("YCbCr", (y, cb, cr)).convert("RGB")
    if strength >= 0.2:
        out = ImageEnhance.Contrast(out).enhance(1.0 + 0.04 * strength)
    return out


def _mock_generate_pil(prompt: str, seed: int, width: int, height: int) -> Image.Image:
    """Deterministic fake 'diffusion': a seed-locked background tinted by the prompt's
    tokens, plus one shape per token.  Same token set + seed -> identical pixels, so
    convergence behaves like the real thing (partial overlap -> partial similarity)."""
    rng = random.Random(seed)
    c1 = tuple(rng.randint(30, 200) for _ in range(3))
    c2 = tuple(rng.randint(30, 200) for _ in range(3))
    tokens = tokenize(prompt)

    tok_colors = [tuple(_h(t)[:3]) for t in tokens]
    if tok_colors:
        mean = tuple(sum(c[i] for c in tok_colors) // len(tok_colors) for i in range(3))
        tint = 0.35
        c1 = tuple(int(c1[i] * (1 - tint) + mean[i] * tint) for i in range(3))
        c2 = tuple(int(c2[i] * (1 - tint) + mean[i] * tint) for i in range(3))

    # work at 128 px for speed, upscale at the end
    w, h = 128, 128
    t_row = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    c1_arr = np.array(c1, dtype=np.float32)
    c2_arr = np.array(c2, dtype=np.float32)
    grad = np.rint(c1_arr * (1.0 - t_row) + c2_arr * t_row).astype(np.uint8)
    img = Image.fromarray(np.broadcast_to(grad[:, None, :], (h, w, 3)).copy(), "RGB")

    d = ImageDraw.Draw(img, "RGBA")
    for t in tokens:
        b = _h(t)
        color = (b[0], b[1], b[2], 235)
        cx, cy = 14 + b[3] % 100, 14 + b[4] % 100
        r = 10 + b[5] % 22
        if b[6] % 3 == 0:
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
        elif b[6] % 3 == 1:
            d.rectangle([cx - r, cy - r // 2, cx + r, cy + r // 2], fill=color)
        else:
            d.polygon([(cx, cy - r), (cx + r, cy + r), (cx - r, cy + r)], fill=color)
    return img.filter(ImageFilter.GaussianBlur(1.2)).resize((width, height), Image.BICUBIC)


def mock_generate(prompt: str, seed: int, width: int, height: int) -> bytes:
    return _encode_jpeg(_mock_generate_pil(prompt, seed, width, height), quality=88)


_fal_client: httpx.AsyncClient | None = None


async def fal_generate(prompt: str, seed: int, width: int, height: int, steps: int) -> bytes:
    global _fal_client
    if not config.FAL_KEY:
        raise RuntimeError("FAL_KEY is not set (or use IMAGEGEN_MODE=mock)")
    if _fal_client is None or _fal_client.is_closed:
        _fal_client = httpx.AsyncClient(timeout=60)
    payload = {
        "prompt": prompt,
        "seed": seed,
        "image_size": {"width": width, "height": height},
        "num_inference_steps": steps,
        "num_images": 1,
        "enable_safety_checker": True,
        "output_format": "jpeg",
    }
    headers = {"Authorization": f"Key {config.FAL_KEY}"}
    r = await _fal_client.post(config.FAL_ENDPOINT, json=payload, headers=headers)
    r.raise_for_status()
    url = r.json()["images"][0]["url"]
    img = await _fal_client.get(url)
    img.raise_for_status()
    return img.content


_pipe = None
_pipe_lock = threading.Lock()  # one GPU forward pass at a time; also guards lazy load


def _get_pipe():
    """Lazy-load JeverationPipeline and prune unused non-T2I modules to save ~224 MB VRAM."""
    global _pipe
    if _pipe is None:
        if config.JEVERATION_DIR and config.JEVERATION_DIR not in sys.path:
            sys.path.insert(0, config.JEVERATION_DIR)
        import torch
        from jeveration import JeverationPipeline  # type: ignore

        weights = config.JEVERATION_WEIGHTS
        decoder = config.JEVERATION_DECODER
        if not weights or not decoder:
            from huggingface_hub import hf_hub_download
            if not weights:
                weights = hf_hub_download("linlinlinlinsdada/Jeveration", "jeveration.pt", local_files_only=True)
            if not decoder:
                decoder = hf_hub_download("linlinlinlinsdada/Jeveration", "decoder512.pt", local_files_only=True)

        kw = {"decoder": decoder, "low_vram": config.JEVERATION_LOW_VRAM}
        if config.JEVERATION_SOURCE_DECODER:
            kw["source_decoder"] = config.JEVERATION_SOURCE_DECODER
        pipe = JeverationPipeline(weights, **kw)

        # Text-to-image never uses the vision encoder or dense-prediction heads: free their VRAM
        # so GPU CLIP scoring fits comfortably alongside Jeveration in 6 GB VRAM.
        for attr in ("visual", "dense_heads", "dense_q_vis", "dense_queries"):
            if hasattr(pipe.model, attr) and getattr(pipe.model, attr) is not None:
                try:
                    delattr(pipe.model, attr)
                    setattr(pipe.model, attr, None)
                except Exception:
                    pass
        if hasattr(pipe, "_ensure_decoder"):
            pipe._ensure_decoder()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _pipe = pipe
    return _pipe


def _local_generate_full(prompt: str, seed: int) -> tuple[bytes, Image.Image, np.ndarray]:
    """Run on-device Jeveration-Enhanced and return (jpeg_bytes, pil_image, rgb_uint8_array)."""
    with _pipe_lock:
        pipe = _get_pipe()
        arr = pipe.text_to_image(
            [prompt],
            generator=pipe.generator(seed),
            temperature=config.JEVERATION_TEMPERATURE,
            top_p=config.JEVERATION_TOP_P,
            cfg_scale=config.JEVERATION_CFG_SCALE,
            steps=config.JEVERATION_STEPS,
        )[0]  # uint8 [512, 512, 3]
        arr = arr.cpu().numpy() if hasattr(arr, "cpu") else np.asarray(arr)
        arr = np.ascontiguousarray(arr, dtype=np.uint8)

    # CPU postprocess & JPEG encode happen outside _pipe_lock so GPU isn't held unnecessarily
    pil_img = Image.fromarray(arr)
    if config.JEVERATION_ENHANCE:
        pil_img = _enhance_pil(pil_img, strength=0.30)
        arr = np.ascontiguousarray(np.asarray(pil_img, dtype=np.uint8))
    return _encode_jpeg(pil_img), pil_img, arr


def _local_generate(prompt: str, seed: int) -> bytes:
    return _local_generate_full(prompt, seed)[0]


def warmup() -> None:
    """Preload the local Jeveration model and warm up CUDA kernels."""
    if config.IMAGEGEN_MODE != "local":
        return
    _local_generate_full("a red apple", 0)


async def generate_with_image(
    prompt: str, seed: int, params: dict | None = None
) -> tuple[bytes, Image.Image, np.ndarray | None]:
    """Returns (jpeg_bytes, pil_image, optional_rgb_array) without redundant JPEG decoding."""
    p = {**config.GEN_PARAMS, **(params or {})}
    if config.IMAGEGEN_MODE == "local":
        return await asyncio.to_thread(_local_generate_full, prompt, seed)
    if config.IMAGEGEN_MODE == "fal":
        raw = await fal_generate(prompt, seed, p["width"], p["height"], p["num_inference_steps"])
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return raw, img, None
    img = _mock_generate_pil(prompt, seed, p["width"], p["height"])
    return _encode_jpeg(img, quality=88), img, None


async def generate(prompt: str, seed: int, params: dict | None = None) -> bytes:
    """Returns encoded image bytes for (prompt, seed) under the locked parameters."""
    raw, _, _ = await generate_with_image(prompt, seed, params)
    return raw
