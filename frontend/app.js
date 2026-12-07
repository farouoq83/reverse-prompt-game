"use strict";
const $ = (id) => document.getElementById(id);
const THRESHOLD = 90;

// Anonymous per-browser session id (rate limiting + attempt tracking server-side).
let SID;
try {
  SID = localStorage.getItem("rp_sid") || crypto.randomUUID();
  localStorage.setItem("rp_sid", SID);
} catch { SID = crypto.randomUUID(); }

let solved = new Set();
try { solved = new Set(JSON.parse(localStorage.getItem("rp_solved") || "[]")); } catch {}
const saveSolved = () => { try { localStorage.setItem("rp_solved", JSON.stringify([...solved])); } catch {} };

const S = {
  level: null, info: null, levels: [], busy: false, pending: false,
  grid: null, heatOn: false, heatDrawn: false, history: [],
};
const prefetched = new Set();
let heatCtx = null, heatImgData = null, heatBuf32 = null;

function prefetchTarget(id) {
  if (!id || id < 1 || id > S.levels.length || prefetched.has(id)) return;
  prefetched.add(id);
  const im = new Image();
  im.decoding = "async";
  im.src = `/assets/targets/level_${String(id).padStart(2, "0")}.jpg`;
}

async function api(path, opts = {}) {
  const res = await fetch(path, {
    ...opts,
    headers: { "Content-Type": "application/json", "X-Session-Id": SID, ...(opts.headers || {}) },
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
  return data;
}

// ---------------------------------------------------------------- warmup pill
async function pollHealth() {
  const pill = $("gpu-status");
  try {
    const h = await api("/api/health");
    if (h.ready === false) {
      pill.hidden = false;
      setTimeout(pollHealth, 1200);
    } else {
      pill.hidden = true;
    }
  } catch {
    pill.hidden = true;
  }
}

// ---------------------------------------------------------------- menu
async function showMenu() {
  $("game").hidden = true; $("bar").hidden = true; $("menu").hidden = false;
  $("level-label").textContent = "—";
  try { S.levels = await api("/api/levels"); } catch (e) { $("level-grid").textContent = e.message; return; }
  const grid = $("level-grid"); grid.innerHTML = "";
  const frag = document.createDocumentFragment();
  for (const lv of S.levels) {
    const b = document.createElement("button");
    b.className = "level-btn" + (lv.passed || solved.has(lv.level_id) ? " done" : "");
    b.innerHTML = `${lv.level_id}<small>TIER ${lv.tier}</small>`;
    b.onclick = () => openLevel(lv.level_id);
    b.onmouseenter = () => prefetchTarget(lv.level_id);
    frag.appendChild(b);
  }
  grid.appendChild(frag);
}

// ---------------------------------------------------------------- level
async function openLevel(id) {
  S.level = id; S.history = []; S.grid = null; S.heatOn = false; S.heatDrawn = false;
  S.info = await api(`/api/levels/${id}`);
  if (S.info.passed || S.info.attempts_used >= S.info.max_attempts) {
    S.info = await api(`/api/levels/${id}/reset`, { method: "POST" }); // replaying a finished level
  }
  $("menu").hidden = true; $("game").hidden = false; $("bar").hidden = false;
  $("level-label").textContent = `Level ${id} · Tier ${S.info.tier}`;
  $("img-target").src = S.info.target_image_url;
  $("img-guess").hidden = true; $("heat").hidden = true; $("placeholder").hidden = false;
  $("btn-heat").disabled = true; $("btn-heat").setAttribute("aria-pressed", "false");
  $("hint-box").hidden = true; $("history").innerHTML = ""; $("msg").textContent = "";
  $("latency").textContent = "";
  setScore(0); renderPips();
  $("btn-hint").disabled = false;
  if (S.info.hint_used) showHint();
  S.pending = false; setBusy(false);
  $("prompt").value = ""; $("prompt").focus();
  prefetchTarget(id + 1);
}

function setBusy(b) {
  S.busy = b;
  $("btn-go").disabled = b; $("prompt").disabled = b; $("spinner").hidden = !(b && S.pending);
}

function setScore(v) {
  $("score").textContent = `${v.toFixed(v % 1 ? 1 : 0)}%`;
  const f = $("meter-fill");
  f.style.width = `${Math.min(100, v)}%`;
  f.style.background = v >= THRESHOLD ? "var(--good)" : v >= 60 ? "var(--warn)" : "var(--bad)";
}

function renderPips(won = false) {
  const el = $("pips"); el.innerHTML = "";
  const frag = document.createDocumentFragment();
  for (let i = 0; i < S.info.max_attempts; i++) {
    const p = document.createElement("i");
    if (i < S.info.attempts_used) p.className = won && i === S.info.attempts_used - 1 ? "win" : "used";
    frag.appendChild(p);
  }
  el.appendChild(frag);
}

async function showHint() {
  const h = await api("/api/hint", { method: "POST", body: JSON.stringify({ level_id: S.level }) });
  $("hint-box").hidden = false;
  $("hint-box").innerHTML = `${h.word_count} words · <code>${h.pattern}</code>`;
  $("btn-hint").disabled = true; S.info.hint_used = true;
}

// ---------------------------------------------------------------- guessing
const square = (s) => (s >= THRESHOLD ? "🟩" : s >= 60 ? "🟨" : "🟥");

function formatLatency(r, rttMs) {
  if (r.cached) return `⚡ cached (${Math.round(rttMs)}ms)`;
  if (typeof r.gen_ms === "number" && typeof r.score_ms === "number") {
    return `${(rttMs / 1000).toFixed(2)}s (gen ${r.gen_ms}ms · score ${r.score_ms}ms)`;
  }
  return `${(rttMs / 1000).toFixed(1)}s round trip`;
}

async function submitGuess(ev) {
  ev.preventDefault();
  if (S.busy) return;
  const prompt = $("prompt").value.trim();
  if (!prompt) return;
  $("msg").textContent = "";
  S.pending = true; setBusy(true); $("spinner").hidden = false;
  const t0 = performance.now();
  try {
    const r = await api("/api/guess", { method: "POST", body: JSON.stringify({ level_id: S.level, prompt }) });
    S.info.attempts_used = r.attempts_used;
    const g = $("img-guess");
    const src = r.generated_image_data_url || r.generated_image_url;
    if (r.generated_image_data_url) {
      g.src = src;
      if (g.decode) { await g.decode().catch(() => {}); }
    } else {
      await new Promise((res) => { g.onload = g.onerror = res; g.src = src; });
    }
    g.hidden = false; $("placeholder").hidden = true;
    S.grid = r.heatmap_grid; S.heatDrawn = false;
    if (S.heatOn) drawHeat();
    $("btn-heat").disabled = !S.grid || !S.grid.length;
    setScore(r.similarity_score);
    $("latency").textContent = formatLatency(r, performance.now() - t0);
    renderPips(r.passed);
    addHistory(prompt, r.similarity_score);
    $("prompt").value = "";
    S.pending = false; $("spinner").hidden = true;
    if (r.passed) { solved.add(S.level); saveSolved(); return finish(true, r); }
    if (r.attempts_left <= 0) return finish(false, r);
    setBusy(false); $("prompt").focus();
  } catch (e) {
    S.pending = false; $("spinner").hidden = true;
    $("msg").textContent = e.message; setBusy(false);
  }
}

function addHistory(prompt, score) {
  S.history.push(score);
  const li = document.createElement("li");
  li.innerHTML = `<span class="sq">${square(score)}</span><span class="t"></span><span class="s">${score}%</span>`;
  li.querySelector(".t").textContent = prompt;
  $("history").prepend(li);
}

function finish(won, r) {
  setBusy(true);
  $("end-title").textContent = won ? "Converged! 🎉" : "Out of attempts";
  $("end-prompt").textContent = r.reveal_prompt || "";
  $("end-score").textContent = S.history.map(square).join(" → ") + `  (${S.history.at(-1)}%)`;
  $("end-next").hidden = S.level >= S.levels.length;
  $("end").showModal();
}

// ---------------------------------------------------------------- heatmap
function drawHeat() {
  const c = $("heat");
  if (!S.grid || !S.grid.length) { c.hidden = true; return; }
  const n = S.grid.length;
  if (!heatCtx || c.width !== n) {
    c.width = c.height = n;
    heatCtx = c.getContext("2d");
    heatImgData = heatCtx.createImageData(n, n);
    heatBuf32 = new Uint32Array(heatImgData.data.buffer);
  }
  // Write 32-bit ABGR pixels directly (little-endian) for ~4x faster canvas fill
  for (let y = 0, idx = 0; y < n; y++) {
    const row = S.grid[y];
    for (let x = 0; x < n; x++, idx++) {
      const v = row[x] * 0.01;
      const g = (90 * (1 - v) + 0.5) | 0;
      const a = (Math.min(1, v * 1.6) * 210 + 0.5) | 0;
      heatBuf32[idx] = (a << 24) | (40 << 16) | (g << 8) | 255;
    }
  }
  heatCtx.putImageData(heatImgData, 0, 0);
  S.heatDrawn = true;
  c.hidden = !S.heatOn;
}

$("btn-heat").onclick = () => {
  S.heatOn = !S.heatOn;
  $("btn-heat").setAttribute("aria-pressed", String(S.heatOn));
  if (S.heatOn && !S.heatDrawn) drawHeat();
  else $("heat").hidden = !S.heatOn;
};

// ---------------------------------------------------------------- wiring
$("form").addEventListener("submit", submitGuess);
$("btn-hint").onclick = () => showHint().catch((e) => ($("msg").textContent = e.message));
$("btn-levels").onclick = showMenu;
$("end-next").onclick = () => { $("end").close(); openLevel(S.level + 1); };
$("end-retry").onclick = async () => {
  $("end").close();
  try { await api(`/api/levels/${S.level}/reset`, { method: "POST" }); } catch {}
  openLevel(S.level);
};

pollHealth();
showMenu();
