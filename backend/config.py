"""Central configuration. All values can be overridden via environment / .env."""
from __future__ import annotations

import os
from pathlib import Path

_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
try:  # optional
    from dotenv import load_dotenv

    load_dotenv(_ENV_PATH)
except Exception:  # pragma: no cover
    if _ENV_PATH.exists():
        for _line in _ENV_PATH.read_text(encoding="utf-8").splitlines():
            _line = _line.strip()
            if not _line or _line.startswith("#") or "=" not in _line:
                continue
            _k, _v = _line.split("=", 1)
            _k, _v = _k.strip(), _v.strip().strip('"').strip("'")
            os.environ.setdefault(_k, _v)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
TARGET_DIR = DATA_DIR / "targets"
GENERATED_DIR = DATA_DIR / "generated"
LEVELS_PATH = DATA_DIR / "levels.json"
API_LOG_PATH = DATA_DIR / "api_log.jsonl"
FRONTEND_DIR = ROOT / "frontend"

# "mock" runs fully offline (procedural images + pixel-feature embeddings).
# "fal" uses fal.ai FLUX.1 [schnell].  "clip" scorer uses real CLIP weights.
IMAGEGEN_MODE = os.getenv("IMAGEGEN_MODE", "mock").lower()   # mock | fal | local
SCORER_MODE = os.getenv("SCORER_MODE", "mock").lower()       # mock | clip

# Local Jeveration model (IMAGEGEN_MODE=local): github.com/Carol-lyh/Jeveration / Jeveration-Enhanced
JEVERATION_DIR = os.getenv("JEVERATION_DIR", "")  # path of the cloned repo (added to sys.path)
JEVERATION_WEIGHTS = os.getenv("JEVERATION_WEIGHTS", "")
JEVERATION_DECODER = os.getenv("JEVERATION_DECODER", "")
JEVERATION_SOURCE_DECODER = os.getenv("JEVERATION_SOURCE_DECODER", "")  # optional for text-to-image
JEVERATION_LOW_VRAM = os.getenv("JEVERATION_LOW_VRAM", "true").lower() in ("1", "true", "yes")
JEVERATION_STEPS = int(os.getenv("JEVERATION_STEPS", "1"))
JEVERATION_CFG_SCALE = float(os.getenv("JEVERATION_CFG_SCALE", "1.5"))
JEVERATION_TEMPERATURE = float(os.getenv("JEVERATION_TEMPERATURE", "0.85"))
JEVERATION_TOP_P = float(os.getenv("JEVERATION_TOP_P", "0.92"))
JEVERATION_ENHANCE = os.getenv("JEVERATION_ENHANCE", "true").lower() in ("1", "true", "yes")
CLIP_DEVICE = os.getenv("CLIP_DEVICE", "auto").lower()  # auto | cuda | cpu
PRELOAD_MODELS = os.getenv("PRELOAD_MODELS", "false").lower() in ("1", "true", "yes")
GUESS_CACHE_MAX = int(os.getenv("GUESS_CACHE_MAX", "256"))
JPEG_QUALITY = int(os.getenv("JPEG_QUALITY", "88"))

FAL_KEY = os.getenv("FAL_KEY", "")
FAL_ENDPOINT = os.getenv("FAL_ENDPOINT", "https://fal.run/fal-ai/flux/schnell")
CLIP_MODEL = os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")

# Locked generation parameters (identical for every guess and for the targets).
GEN_PARAMS = {
    "width": int(os.getenv("GEN_WIDTH", 512)),
    "height": int(os.getenv("GEN_HEIGHT", 512)),
    "num_inference_steps": int(os.getenv("GEN_STEPS", 4)),
    "guidance_scale": float(os.getenv("GEN_GUIDANCE", 3.5)),  # ignored by schnell, kept for SDXL-Turbo swaps
}

# Gameplay
MAX_ATTEMPTS = 6
WIN_THRESHOLD = 90.0
MAX_PROMPT_CHARS = 200
HEATMAP_SIZE = 64

# Raw cosine value that maps to 0 %.  CLIP image-image cosines for unrelated
# natural images sit around 0.45-0.6, so 0.5 is a sane default; calibrate in
# Milestone 4 using data/api_log.jsonl.  Mock embeddings use a different floor.
COSINE_FLOOR = float(os.getenv("COSINE_FLOOR", 0.5))

# Cost guardrails
EST_COST_PER_GUESS = float(os.getenv("EST_COST_PER_GUESS", 0.0025 if IMAGEGEN_MODE == "fal" else 0.0))
RATE_LIMIT_WINDOW_S = int(os.getenv("RATE_LIMIT_WINDOW_S", 600))
RATE_LIMIT_MAX_GUESSES = int(os.getenv("RATE_LIMIT_MAX_GUESSES", 30))   # per session per window
SESSION_MAX_GUESSES = int(os.getenv("SESSION_MAX_GUESSES", 300))        # hard cap per session lifetime
GLOBAL_DAILY_BUDGET_USD = float(os.getenv("GLOBAL_DAILY_BUDGET_USD", 5.0))
GENERATED_KEEP = int(os.getenv("GENERATED_KEEP", 300))
