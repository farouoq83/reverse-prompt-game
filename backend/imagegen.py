"""Image synthesis: fal.ai FLUX.1 [schnell] (real) or a deterministic procedural mock."""
from __future__ import annotations

import asyncio
import hashlib
import io
import random
import re
import sys
import threading

import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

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


def mock_generate(prompt: str, seed: int, width: int, height: int) -> bytes:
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
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        t = y / (h - 1)
        row = tuple(int(c1[i] * (1 - t) + c2[i] * t) for i in range(3))
        for x in range(w):
            px[x, y] = row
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
    img = img.filter(ImageFilter.GaussianBlur(1.2)).resize((width, height), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return buf.getvalue()


async def fal_generate(prompt: str, seed: int, width: int, height: int, steps: int) -> bytes:
    if not config.FAL_KEY:
        raise RuntimeError("FAL_KEY is not set (or use IMAGEGEN_MODE=mock)")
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
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(config.FAL_ENDPOINT, json=payload, headers=headers)
        r.raise_for_status()
        url = r.json()["images"][0]["url"]
        img = await client.get(url)
        img.raise_for_status()
        return img.content


_pipe = None
_pipe_lock = threading.Lock()  # one GPU forward pass at a time; also guards lazy load


def _local_generate(prompt: str, seed: int) -> bytes:
    """Run the on-device Jeveration / Jeveration-Enhanced model (fixed 512x512)."""
    global _pipe
    with _pipe_lock:
        if _pipe is None:
            if config.JEVERATION_DIR and config.JEVERATION_DIR not in sys.path:
                sys.path.insert(0, config.JEVERATION_DIR)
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
            _pipe = JeverationPipeline(weights, **kw)

        arr = _pipe.text_to_image(
            [prompt],
            generator=_pipe.generator(seed),
            temperature=config.JEVERATION_TEMPERATURE,
            top_p=config.JEVERATION_TOP_P,
            cfg_scale=config.JEVERATION_CFG_SCALE,
            steps=config.JEVERATION_STEPS,
        )[0]  # uint8 [512, 512, 3]
        arr = arr.cpu().numpy() if hasattr(arr, "cpu") else np.asarray(arr)
        if config.JEVERATION_ENHANCE:
            try:
                from jeveration.upscaler import enhance_details  # type: ignore
                arr = enhance_details(arr, strength=0.30)
            except Exception:
                pass
        buf = io.BytesIO()
        Image.fromarray(arr.astype("uint8")).save(buf, "JPEG", quality=92)
        return buf.getvalue()


async def generate(prompt: str, seed: int, params: dict | None = None) -> bytes:
    """Returns encoded image bytes for (prompt, seed) under the locked parameters."""
    p = {**config.GEN_PARAMS, **(params or {})}
    if config.IMAGEGEN_MODE == "local":
        return await asyncio.to_thread(_local_generate, prompt, seed)
    if config.IMAGEGEN_MODE == "fal":
        return await fal_generate(prompt, seed, p["width"], p["height"], p["num_inference_steps"])
    return mock_generate(prompt, seed, p["width"], p["height"])
