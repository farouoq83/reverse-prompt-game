# Reverse Prompt — V1 prototype

Guess the hidden prompt behind an AI-generated target image. Each guess is rendered with the level's locked seed,
scored against the target (cosine similarity → 0–100 %), and compared cell-by-cell in a 64×64 diff heatmap.
Win at ≥ 90 % within 6 attempts.

## Run (offline mock mode, no keys)
    pip install -r requirements.txt
    python -m scripts.generate_levels          # Milestone 1 → data/levels.json + data/targets/
    uvicorn backend.main:app --reload          # open http://localhost:8000
    pytest -q tests

Mock mode swaps FLUX for a deterministic procedural generator and CLIP for a pixel-thumbnail embedding, so the whole
loop (seed locking, scoring, heatmap, hints, attempts, rate limits, cost log) can be played and tested for free.
The mock is *not* semantically meaningful — only overlap in prompt words changes the picture.

## Switch to the real stack
1. `cp .env.example .env`, set `IMAGEGEN_MODE=fal`, `FAL_KEY=…`, `SCORER_MODE=clip`; `pip install torch transformers`.
2. Edit `scripts/levels_source.json` if you want different prompts/seeds, then `python -m scripts.generate_levels`.
   (`--only 4` regenerates one level.) Eyeball the 10 targets; reroll seeds that look bad.
3. Calibrate `COSINE_FLOOR` (raw cosine that maps to 0 %) so that unrelated prompts land ~20–35 % and a faithful
   paraphrase lands ≥ 90 %. `GET /api/stats` shows per-level similarity, latency p50/p95 and estimated spend.

## Layout
    backend/   config, imagegen (fal + mock), scoring (CLIP cosine + heatmap), FastAPI app
    scripts/   levels_source.json, generate_levels.py
    data/      levels.json (secrets: prompts, seeds, embeddings), targets/, generated/, api_log.jsonl
    frontend/  index.html, style.css, app.js (vanilla, mobile-first)
    tests/     API tests

## API
- `GET /api/levels`, `GET /api/levels/{id}` — never exposes prompt/seed/embedding.
- `POST /api/guess {level_id, prompt}` → `generated_image_url, similarity_score, passed, heatmap_grid, attempts_left`
  (+ `reveal_prompt` once the level is finished).
- `POST /api/hint {level_id}` → word count + pattern revealing one key word.
- `POST /api/levels/{id}/reset`, `GET /api/stats`, `GET /api/health`.

## Notes / known V1 limits
- Session state (attempts, hints) is in server memory keyed by an anonymous `X-Session-Id`; a restart clears it.
  Anyone can mint new session ids, so the per-session rate limit is a courtesy; `GLOBAL_DAILY_BUDGET_USD` is the real
  cost brake. Add per-IP limits before exposing publicly.
- `data/levels.json` contains the answers — keep `data/` out of any public static hosting (only `/assets/targets` and
  `/generated` are served).
- Heavy work is server-side only; the client just draws a 64×64 canvas.
