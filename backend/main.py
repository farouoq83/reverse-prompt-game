"""FastAPI proxy: hides the image API key, scores guesses, builds heatmaps, logs cost."""
from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, imagegen, scoring

app = FastAPI(title="Reverse Prompt Game", version="0.1.0")

config.GENERATED_DIR.mkdir(parents=True, exist_ok=True)
config.TARGET_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ level store
LEVELS: dict[int, dict] = {}
TARGET_GRIDS: dict = {}


def load_levels() -> None:
    LEVELS.clear()
    TARGET_GRIDS.clear()
    if not config.LEVELS_PATH.exists():
        return
    for lv in json.loads(config.LEVELS_PATH.read_text()):
        LEVELS[lv["id"]] = lv
        path = config.TARGET_DIR / lv["target_file"]
        if path.exists():
            TARGET_GRIDS[lv["id"]] = scoring.downsample(scoring.load_image(path.read_bytes()))


load_levels()

# ------------------------------------------------------- per-session game state
# In-memory on purpose (V1: no database).  Keyed by (session_id, level_id).
STATE: dict[tuple[str, int], dict] = defaultdict(lambda: {"attempts": 0, "passed": False, "hint": False})
RECENT: dict[str, deque] = defaultdict(deque)
TOTAL: dict[str, int] = defaultdict(int)
SPEND_DAY = {"day": "", "usd": 0.0}


def norm(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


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


def log_call(entry: dict) -> None:
    SPEND_DAY["usd"] += entry.get("est_cost_usd", 0.0)
    with config.API_LOG_PATH.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def prune_generated() -> None:
    files = sorted(config.GENERATED_DIR.glob("*.jpg"), key=lambda p: p.stat().st_mtime)
    for p in files[: max(0, len(files) - config.GENERATED_KEEP)]:
        p.unlink(missing_ok=True)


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
async def guess(body: GuessIn, x_session_id: str | None = Header(default=None)):
    sid = sess(x_session_id)
    lv = get_level(body.level_id)
    st = STATE[(sid, lv["id"])]
    prompt = body.prompt.strip()
    if not prompt:
        raise HTTPException(422, "Prompt is empty.")
    if finished(st):
        raise HTTPException(409, "Level finished. Reset it to play again.")
    check_rate_limit(sid)

    t0 = time.perf_counter()
    try:
        img_bytes = await imagegen.generate(prompt, lv["seed"], lv.get("params"))
    except Exception as e:  # network / provider failure: don't burn an attempt
        raise HTTPException(502, f"Image generation failed: {e}") from e
    t_gen = time.perf_counter() - t0

    t1 = time.perf_counter()
    guess_img = scoring.load_image(img_bytes)

    def _score():
        emb = scoring.embed(img_bytes)
        sim = scoring.similarity_percent(emb, lv["embedding"])
        grid = scoring.heatmap(TARGET_GRIDS[lv["id"]], guess_img) if lv["id"] in TARGET_GRIDS else []
        return sim, grid

    similarity, grid = await asyncio.to_thread(_score)
    t_score = time.perf_counter() - t1

    exact = norm(prompt) == norm(lv["prompt"])
    if exact:
        similarity = max(similarity, 100.0)
    passed = similarity >= config.WIN_THRESHOLD or exact

    st["attempts"] += 1
    st["passed"] = st["passed"] or passed

    name = f"{uuid.uuid4().hex}.jpg"
    (config.GENERATED_DIR / name).write_bytes(img_bytes)
    prune_generated()

    log_call({
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "level": lv["id"], "attempt": st["attempts"], "mode": config.IMAGEGEN_MODE,
        "gen_latency_ms": round(t_gen * 1000), "score_latency_ms": round(t_score * 1000),
        "similarity": similarity, "passed": passed,
        "est_cost_usd": config.EST_COST_PER_GUESS,
    })

    out = {
        "generated_image_url": f"/generated/{name}",
        "similarity_score": similarity,
        "passed": passed,
        "heatmap_grid": grid,
        "attempts_used": st["attempts"],
        "attempts_left": config.MAX_ATTEMPTS - st["attempts"],
        "latency_ms": round((t_gen + t_score) * 1000),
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
    if st["hint"]:
        pass  # idempotent: re-showing the same hint is free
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
        rows = [json.loads(l) for l in config.API_LOG_PATH.read_text().splitlines() if l.strip()]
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
    return {"ok": True, "imagegen": config.IMAGEGEN_MODE, "scorer": config.SCORER_MODE,
            "levels": len(LEVELS)}


# ----------------------------------------------------------------- static files
app.mount("/assets/targets", StaticFiles(directory=config.TARGET_DIR), name="targets")
app.mount("/generated", StaticFiles(directory=config.GENERATED_DIR), name="generated")


@app.get("/")
def index():
    return FileResponse(config.FRONTEND_DIR / "index.html")


app.mount("/", StaticFiles(directory=config.FRONTEND_DIR), name="frontend")
