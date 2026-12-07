"""Milestone 1: build levels.json, target images and CLIP (or mock) embeddings.

Usage:  python -m scripts.generate_levels            # honours IMAGEGEN_MODE / SCORER_MODE
        python -m scripts.generate_levels --only 4   # regenerate a single level
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from backend import config, imagegen, scoring

SOURCE = Path(__file__).with_name("levels_source.json")


async def main(only: int | None) -> None:
    config.TARGET_DIR.mkdir(parents=True, exist_ok=True)
    existing = {}
    if config.LEVELS_PATH.exists():
        existing = {lv["id"]: lv for lv in json.loads(config.LEVELS_PATH.read_text())}

    out = []
    for src in json.loads(SOURCE.read_text()):
        if only and src["id"] != only and src["id"] in existing:
            out.append(existing[src["id"]])
            continue
        print(f"level {src['id']:>2} (tier {src['tier']}): {src['prompt']!r}  seed={src['seed']}")
        img = await imagegen.generate(src["prompt"], src["seed"], config.GEN_PARAMS)
        fname = f"level_{src['id']:02d}.jpg"
        (config.TARGET_DIR / fname).write_bytes(img)
        out.append({
            **src,
            "word_count": len(src["prompt"].split()),
            "params": config.GEN_PARAMS,
            "target_file": fname,
            "embedding": [round(float(x), 6) for x in scoring.embed(img)],
            "model": {"fal": "fal-ai/flux/schnell", "local": "jeveration"}.get(config.IMAGEGEN_MODE, "mock"),
            "scorer": config.SCORER_MODE,
        })
    config.LEVELS_PATH.write_text(json.dumps(out))
    print(f"wrote {config.LEVELS_PATH} ({len(out)} levels)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, default=None)
    asyncio.run(main(ap.parse_args().only))
