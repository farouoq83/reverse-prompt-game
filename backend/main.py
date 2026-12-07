"""FastAPI proxy: hides the image API key, scores guesses, builds heatmaps, logs cost."""
from __future__ import annotations

import asyncio
import base64
import json
import re
import threading
import time
import uuid
from collections import OrderedDict, defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import numpy as np
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, imagegen, scoring

# --------------------------------------------------------------- warmup state
MODEL_STATUS = {"ready": True, "loading": False, "error": None}


def _warmup_worker() -> None:
    try:
        # Load Jeveration first so unused non-T2I modules are pruned before GPU CLIP allocates VRAM
        imagegen.warmup()
        scoring.warmup()
        MODEL_STATUS["ready"] = True
        MODEL_STATUS["error"] = None
    except Exception as exc:  # pragma: no cover
        MODEL_STATUS["error"] = str(exc)
        MODEL_STATUS["ready"] = True  # unblock requests so the real error surfaces on demand
    finally:
        MODEL_STATUS["loading"] = False


@asynccontextmanager
async def lifespan(_app: FastAPI):
    needs_preload = config.PRELOAD_MODELS and (
        config.IMAGEGEN_MODE == "local" or config.SCORER_MODE in ("clip", "open_clip")
    )
    if needs_preload:
        MODEL_STATUS["ready"] = False
        MODEL_STATUS["loading"] = True
        threading.Thread(target=_warmup_worker, name="model-warmup", daemon=True).start()
    yield
    if imagegen._fal_client is not None and not imagegen._fal_client.is_closed:
        await imagegen._fal_client.aclose()


app = FastAPI(title="Reverse Prompt Game", version="0.2.0", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=500)

config.GENERATED_DIR.mkdir(parents=True, exist_ok=True)
config.TARGET_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ level store
LEVELS: dict[int, dict] = {}
TARGET_GRIDS: dict[int, np.ndarray] = {}
TARGET_EMBS: dict[int, np.ndarray] = {}
TARGET_BYTES: dict[int, bytes] = {}
ZERO_HEATMAP: list[list[int]] = [[0] * config.HEATMAP_SIZE for _ in range(config.HEATMAP_SIZE)]


def load_levels() -> None:
    LEVELS.clear()
    TARGET_GRIDS.clear()
    TARGET_EMBS.clear()
    TARGET_BYTES.clear()
    GUESS_CACHE.clear()
    if not config.LEVELS_PATH.exists():
        return
    for lv in json.loads(config.LEVELS_PATH.read_text(encoding="utf-8")):
        lid = lv["id"]
        LEVELS[lid] = lv
        emb = np.asarray(lv["embedding"], dtype=np.float64)
        n = np.linalg.norm(emb)
        TARGET_EMBS[lid] = emb / n if n else emb
        path = config.TARGET_DIR / lv["target_file"]
        if path.exists():
            raw = path.read_bytes()
            TARGET_BYTES[lid] = raw
            TARGET_GRIDS[lid] = scoring.downsample(scoring.load_image(raw))


# ------------------------------------------------------- per-session game state
# In-memory on purpose (V1: no database).  Keyed by (session_id, level_id).
STATE: dict[tuple[str, int], dict] = defaultdict(lambda: {"attempts": 0, "passed": False, "hint": False})
RECENT: dict[str, deque] = defaultdict(deque)
TOTAL: dict[str, int] = defaultdict(int)
SPEND_DAY = {"day": "", "usd": 0.0}

# Bounded in-memory caches for instant repeated guesses & zero-disk image serving
GUESS_CACHE: OrderedDict[tuple, tuple[bytes, str, float, list[list[int]]]] = OrderedDict()
GENERATED_MEM_CACHE: OrderedDict[str, bytes] = OrderedDict()
_WRITE_COUNT = 0
_LOG_LOCK = threading.Lock()


load_levels()


def norm(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def _cache_put_guess(key: tuple, val: tuple[bytes, str, float, list[list[int]]]) -> None:
    if config.GUESS_CACHE_MAX <= 0:
        return
    GUESS_CACHE[key] = val
    GUESS_CACHE.move_to_end(key)
    while len(GUESS_CACHE) > config.GUESS_CACHE_MAX:
        GUESS_CACHE.popitem(last=False)


def _cache_put_image(name: str, data: bytes) -> None:
    GENERATED_MEM_CACHE[name] = data
    GENERATED_MEM_CACHE.move_to_end(name)
    while len(GENERATED_MEM_CACHE) > config.GENERATED_KEEP:
        GENERATED_MEM_CACHE.popitem(last=False)


def public_level(lv: dict, sid: str) -> dict:
    st = STATE[(sid, lv["id"])]
    return {
        "level_id": lv["id"],
        "tier": lv["tier"],
        "target_image_url": f"/assets/targets/{lv['target_file']}",
        "max_attempts": config.MAX_ATTEMPTS,
        "attempts_used": st["attempts"],
        "hint_used": st["hint"],
        "passed": st["passed"],
    }


def get_level(level_id: int) -> dict:
    lv = LEVELS.get(level_id)
    if not lv:
        raise HTTPException(404, "Unknown level (did you run scripts/generate_levels.py?)")
    return lv


def finished(st: dict) -> bool:
    return st["passed"] or st["attempts"] >= config.MAX_ATTEMPTS


def check_rate_limit(sid: str) -> None:
    now = time.time()
    q = RECENT[sid]
    while q and now - q[0] > config.RATE_LIMIT_WINDOW_S:
        q.popleft()
    if len(q) >= config.RATE_LIMIT_MAX_GUESSES:
        raise HTTPException(429, f"Rate limit: max {config.RATE_LIMIT_MAX_GUESSES} guesses per "
                                 f"{config.RATE_LIMIT_WINDOW_S // 60} min. Take a breather!")
    if TOTAL[sid] >= config.SESSION_MAX_GUESSES:
        raise HTTPException(429, "Session guess cap reached for this prototype.")
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if SPEND_DAY["day"] != today:
        SPEND_DAY.update(day=today, usd=0.0)
    if SPEND_DAY["usd"] >= config.GLOBAL_DAILY_BUDGET_USD:
        raise HTTPException(503, "Daily API budget reached. Come back tomorrow.")
    q.append(now)
    TOTAL[sid] += 1


def prune_generated() -> None:
    files = sorted(config.GENERATED_DIR.glob("*.jpg"), key=lambda p: p.stat().st_mtime)
    for p in files[: max(0, len(files) - config.GENERATED_KEEP)]:
        p.unlink(missing_ok=True)


def _persist_guess(name: str, img_bytes: bytes, log_entry: dict) -> None:
    """Off-critical-path disk persistence: save generated image, append JSONL log, periodic prune."""
    global _WRITE_COUNT
    try:
        (config.GENERATED_DIR / name).write_bytes(img_bytes)
        _WRITE_COUNT += 1
        if _WRITE_COUNT % 25 == 0:
            prune_generated()
    except OSError:
        pass
    line = json.dumps(log_entry) + "\n"
    with _LOG_LOCK:
        with config.API_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line)


# -------------------------------------------------------------------- endpoints
def sess(x_session_id: str | None) -> str:
    return (x_session_id or "anon")[:64]


@app.get("/api/levels")
def list_levels(x_session_id: str | None = Header(default=None)):
    sid = sess(x_session_id)
    return [
        {"level_id": lv["id"], "tier": lv["tier"], "passed": STATE[(sid, lv["id"])]["passed"]}
        for lv in LEVELS.values()
    ]


@app.get("/api/levels/{level_id}")
def get_level_info(level_id: int, x_session_id: str | None = Header(default=None)):
    return public_level(get_level(level_id), sess(x_session_id))


class GuessIn(BaseModel):
    level_id: int
    prompt: str = Field(min_length=1, max_length=config.MAX_PROMPT_CHARS)


@app.post("/api/guess")
async def guess(body: GuessIn, bg: BackgroundTasks, x_session_id: str | None = Header(default=None)):
    sid = sess(x_session_id)
    lv = get_level(body.level_id)
    st = STATE[(sid, lv["id"])]
    prompt = " ".join(body.prompt.strip().split())
    if not prompt:
        raise HTTPException(422, "Prompt is empty.")
    if finished(st):
        raise HTTPException(409, "Level finished. Reset it to play again.")
    check_rate_limit(sid)

    exact = norm(prompt) == norm(lv["prompt"])
    cache_key = (config.IMAGEGEN_MODE, config.SCORER_MODE, lv["id"], prompt)
    cached_hit = GUESS_CACHE.get(cache_key)
    t_gen = 0.0
    t_score = 0.0
    was_cached = False

    if cached_hit is not None:
        GUESS_CACHE.move_to_end(cache_key)
        img_bytes, data_url, similarity, grid = cached_hit
        was_cached = True
    elif exact and lv["id"] in TARGET_BYTES:
        # Locked seed + identical prompt reproduces the target image: instant fast path
        img_bytes = TARGET_BYTES[lv["id"]]
        data_url = "data:image/jpeg;base64," + base64.b64encode(img_bytes).decode("ascii")
        similarity = 100.0
        grid = ZERO_HEATMAP if lv["id"] in TARGET_GRIDS else []
        _cache_put_guess(cache_key, (img_bytes, data_url, similarity, grid))
        was_cached = True
    else:
        t0 = time.perf_counter()
        try:
            img_bytes, guess_img, guess_arr = await imagegen.generate_with_image(
                prompt, lv["seed"], lv.get("params")
            )
        except Exception as e:  # network / provider failure: don't burn an attempt
            raise HTTPException(502, f"Image generation failed: {e}") from e
        t_gen = time.perf_counter() - t0

        t1 = time.perf_counter()

        def _score():
            emb = scoring.embed_image(guess_img, guess_arr)
            target_emb = TARGET_EMBS.get(lv["id"], lv["embedding"])
            sim = scoring.similarity_percent(emb, target_emb)
            hm = scoring.heatmap(TARGET_GRIDS[lv["id"]], guess_img) if lv["id"] in TARGET_GRIDS else []
            b64 = "data:image/jpeg;base64," + base64.b64encode(img_bytes).decode("ascii")
            return sim, hm, b64

        similarity, grid, data_url = await asyncio.to_thread(_score)
        t_score = time.perf_counter() - t1

        if exact:
            similarity = max(similarity, 100.0)
        _cache_put_guess(cache_key, (img_bytes, data_url, similarity, grid))

    if exact:
        similarity = max(similarity, 100.0)
    passed = similarity >= config.WIN_THRESHOLD or exact

    st["attempts"] += 1
    st["passed"] = st["passed"] or passed

    name = f"{uuid.uuid4().hex}.jpg"
    _cache_put_image(name, img_bytes)

    cost = 0.0 if was_cached else config.EST_COST_PER_GUESS
    SPEND_DAY["usd"] += cost
    log_entry = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "level": lv["id"], "attempt": st["attempts"], "mode": config.IMAGEGEN_MODE,
        "gen_latency_ms": round(t_gen * 1000), "score_latency_ms": round(t_score * 1000),
        "cached": was_cached, "similarity": similarity, "passed": passed,
        "est_cost_usd": cost,
    }
    bg.add_task(_persist_guess, name, img_bytes, log_entry)

    out = {
        "generated_image_url": f"/generated/{name}",
        "generated_image_data_url": data_url,
        "similarity_score": similarity,
        "passed": passed,
        "heatmap_grid": grid,
        "attempts_used": st["attempts"],
        "attempts_left": config.MAX_ATTEMPTS - st["attempts"],
        "latency_ms": round((t_gen + t_score) * 1000),
        "gen_ms": round(t_gen * 1000),
        "score_ms": round(t_score * 1000),
        "cached": was_cached,
    }
    if finished(st):
        out["reveal_prompt"] = lv["prompt"]
    return out


class HintIn(BaseModel):
    level_id: int


@app.post("/api/hint")
def hint(body: HintIn, x_session_id: str | None = Header(default=None)):
    sid = sess(x_session_id)
    lv = get_level(body.level_id)
    st = STATE[(sid, lv["id"])]
    words = lv["prompt"].split()
    key = norm(lv["hint_word"])
    pattern = " ".join(w if norm(w) == key else "•" * len(norm(w)) for w in words)
    st["hint"] = True
    return {"word_count": len(words), "pattern": pattern}


@app.post("/api/levels/{level_id}/reset")
def reset(level_id: int, x_session_id: str | None = Header(default=None)):
    sid = sess(x_session_id)
    lv = get_level(level_id)
    st = STATE[(sid, lv["id"])]
    if not finished(st):
        raise HTTPException(409, "Finish the level first.")
    keep_hint = st["hint"]
    STATE[(sid, lv["id"])] = {"attempts": 0, "passed": False, "hint": keep_hint}
    return public_level(lv, sid)


@app.get("/api/stats")
def stats():
    """Unit-economics summary from the call log (Milestone 4)."""
    rows = []
    if config.API_LOG_PATH.exists():
        rows = [json.loads(l) for l in config.API_LOG_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        return {"calls": 0}

    def pct(xs, p):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(len(xs) * p))]

    gen = [r["gen_latency_ms"] for r in rows]
    tot = [r["gen_latency_ms"] + r["score_latency_ms"] for r in rows]
    per_level: dict[int, list] = defaultdict(list)
    for r in rows:
        per_level[r["level"]].append(r["similarity"])
    return {
        "calls": len(rows),
        "total_est_cost_usd": round(sum(r["est_cost_usd"] for r in rows), 4),
        "gen_latency_ms": {"p50": pct(gen, .5), "p95": pct(gen, .95)},
        "total_latency_ms": {"p50": pct(tot, .5), "p95": pct(tot, .95)},
        "win_rate": round(sum(r["passed"] for r in rows) / len(rows), 3),
        "similarity_by_level": {k: {"n": len(v), "mean": round(sum(v) / len(v), 1), "max": max(v)}
                                for k, v in sorted(per_level.items())},
    }


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "ready": MODEL_STATUS["ready"],
        "loading": MODEL_STATUS["loading"],
        "imagegen": config.IMAGEGEN_MODE,
        "scorer": config.SCORER_MODE,
        "levels": len(LEVELS),
    }


# ----------------------------------------------------------------- static files
@app.get("/generated/{name}")
def serve_generated(name: str):
    if "/" in name or "\\" in name or ".." in name:
        raise HTTPException(400, "Invalid filename")
    data = GENERATED_MEM_CACHE.get(name)
    if data is not None:
        return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})
    path = config.GENERATED_DIR / name
    if not path.exists():
        raise HTTPException(404, "Not found")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/assets/targets/{name}")
def serve_target(name: str):
    if "/" in name or "\\" in name or ".." in name:
        raise HTTPException(400, "Invalid filename")
    for lv in LEVELS.values():
        if lv["target_file"] == name and lv["id"] in TARGET_BYTES:
            return Response(
                content=TARGET_BYTES[lv["id"]],
                media_type="image/jpeg",
                headers={"Cache-Control": "public, max-age=86400"},
            )
    path = config.TARGET_DIR / name
    if not path.exists():
        raise HTTPException(404, "Not found")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/")
def index():
    return FileResponse(config.FRONTEND_DIR / "index.html")


app.mount("/", StaticFiles(directory=config.FRONTEND_DIR), name="frontend")
