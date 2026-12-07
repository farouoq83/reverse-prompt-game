import pytest
from fastapi.testclient import TestClient

from backend import config
from backend.main import app, LEVELS, STATE, RECENT, TOTAL

client = TestClient(app)


@pytest.fixture(autouse=True)
def clean():
    STATE.clear(); RECENT.clear(); TOTAL.clear()


def H(sid="t"):
    return {"X-Session-Id": sid}


def test_levels_loaded():
    assert len(LEVELS) == 10
    assert [LEVELS[i]["tier"] for i in range(1, 11)] == [1, 1, 1, 2, 2, 2, 2, 3, 3, 3]


def test_level_never_leaks_secrets():
    body = client.get("/api/levels/4", headers=H()).json()
    assert "prompt" not in body and "seed" not in body and "embedding" not in body
    assert body["max_attempts"] == 6


def test_exact_prompt_wins_and_reveals():
    p = LEVELS[1]["prompt"]
    r = client.post("/api/guess", json={"level_id": 1, "prompt": p}, headers=H()).json()
    assert r["passed"] and r["similarity_score"] >= 90
    assert r["reveal_prompt"] == p
    assert len(r["heatmap_grid"]) == 64 and len(r["heatmap_grid"][0]) == 64


def test_wrong_guess_scores_lower_and_attempts_exhaust():
    for i in range(6):
        r = client.post("/api/guess", json={"level_id": 10, "prompt": f"banana {i}"}, headers=H())
        assert r.status_code == 200
    assert not r.json()["passed"] and r.json()["attempts_left"] == 0
    assert "reveal_prompt" in r.json()
    assert client.post("/api/guess", json={"level_id": 10, "prompt": "x"}, headers=H()).status_code == 409
    assert client.post("/api/levels/10/reset", headers=H()).status_code == 200
    assert client.post("/api/guess", json={"level_id": 10, "prompt": "x"}, headers=H()).status_code == 200


def test_determinism_same_prompt_same_score():
    a = client.post("/api/guess", json={"level_id": 5, "prompt": "neon city"}, headers=H("a")).json()
    b = client.post("/api/guess", json={"level_id": 5, "prompt": "neon city"}, headers=H("b")).json()
    assert a["similarity_score"] == b["similarity_score"]


def test_closer_prompt_scores_higher():
    lv = LEVELS[4]
    far = client.post("/api/guess", json={"level_id": 4, "prompt": "purple dragon"}, headers=H()).json()
    near = client.post("/api/guess", json={"level_id": 4, "prompt": " ".join(lv["prompt"].split()[:-1])}, headers=H()).json()
    assert near["similarity_score"] > far["similarity_score"]


def test_hint_pattern():
    h = client.post("/api/hint", json={"level_id": 1}, headers=H()).json()
    assert h["word_count"] == 4 and "duck" in h["pattern"] and "yellow" not in h["pattern"]


def test_rate_limit(monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_MAX_GUESSES", 2)
    codes = []
    for lvl in (1, 2, 3):
        codes.append(client.post("/api/guess", json={"level_id": lvl, "prompt": "x"}, headers=H("rl")).status_code)
    assert codes == [200, 200, 429]


def test_validation():
    assert client.post("/api/guess", json={"level_id": 1, "prompt": ""}, headers=H()).status_code == 422
    assert client.post("/api/guess", json={"level_id": 99, "prompt": "x"}, headers=H()).status_code == 404


def test_stats_and_static():
    client.post("/api/guess", json={"level_id": 2, "prompt": "apple"}, headers=H())
    assert client.get("/api/stats").json()["calls"] >= 1
    assert client.get("/").status_code == 200
    assert client.get("/assets/targets/level_01.jpg").status_code == 200
