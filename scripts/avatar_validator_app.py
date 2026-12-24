#!/usr/bin/env python3
"""Side-by-side BISINDO real video vs. 3D avatar validation app.

Zero-dependency Python local web app with synchronized HTML5 video playback,
frame-by-frame stepping, speed control, keyboard rating shortcuts, issue tags,
and automatic resumable CSV logging.

Usage:
    python3 scripts/avatar_validator_app.py \
        --real-dir data/videos \
        --avatar-dir ~/Desktop/signesia_avatar_samples \
        --output results/avatar_validation.csv
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import mimetypes
import os
import re
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

CSV_FIELDS = [
    "stem",
    "status",
    "tags",
    "notes",
    "has_front",
    "has_side",
    "updated_at",
]

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>BISINDO Avatar Side-by-Side Validator</title>
<style>
  :root {
    --bg: #FAF7F0;
    --card: #F1EBDF;
    --ink: #331B0D;
    --taupe: #8C7753;
    --muted: #5E4B3A;
    --line: #D8CEBC;
    --pass: #2E6F40;
    --minor: #B57B1C;
    --fail: #A13226;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--ink); display: flex; height: 100vh; overflow: hidden;
  }
  /* Sidebar */
  .sidebar {
    width: 280px; border-right: 1px solid var(--line); background: var(--card);
    display: flex; flex-direction: column; flex-shrink: 0;
  }
  .sidebar-header { padding: 14px 16px; border-bottom: 1px solid var(--line); }
  .sidebar-header h1 { font-size: 16px; margin: 0 0 6px 0; color: var(--ink); }
  .stats { font-size: 12px; color: var(--muted); display: flex; gap: 8px; flex-wrap: wrap; }
  .pill { padding: 2px 7px; border-radius: 99px; font-weight: 600; font-size: 11px; background: #fff; border: 1px solid var(--line); }
  .pill.pass { color: var(--pass); border-color: var(--pass); }
  .pill.minor { color: var(--minor); border-color: var(--minor); }
  .pill.fail { color: var(--fail); border-color: var(--fail); }
  .search-box { padding: 10px 12px; border-bottom: 1px solid var(--line); display: flex; flex-direction: column; gap: 8px; }
  .search-box input {
    width: 100%; padding: 7px 10px; border: 1px solid var(--line); border-radius: 6px;
    font-size: 13px; background: #fff; color: var(--ink);
  }
  .filters { display: flex; gap: 4px; flex-wrap: wrap; }
  .filters button {
    flex: 1; padding: 4px 6px; font-size: 11px; border: 1px solid var(--line); border-radius: 5px;
    background: #fff; color: var(--muted); cursor: pointer;
  }
  .filters button.active { background: var(--taupe); color: #fff; border-color: var(--taupe); }
  .clip-list { flex: 1; overflow-y: auto; padding: 6px; }
  .clip-item {
    display: flex; justify-content: space-between; align-items: center;
    padding: 7px 10px; border-radius: 6px; cursor: pointer; font-size: 13px; margin-bottom: 2px;
  }
  .clip-item:hover { background: rgba(140, 119, 83, 0.12); }
  .clip-item.active { background: var(--taupe); color: #fff; font-weight: 600; }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--line); flex-shrink: 0; }
  .dot.pass { background: var(--pass); }
  .dot.minor { background: var(--minor); }
  .dot.fail { background: var(--fail); }

  /* Main stage */
  .main { flex: 1; display: flex; flex-direction: column; min-width: 0; overflow-y: auto; }
  .topbar {
    display: flex; justify-content: space-between; align-items: center;
    padding: 12px 20px; border-bottom: 1px solid var(--line); background: #fff;
  }
  .clip-title { font-size: 20px; font-weight: 700; display: flex; align-items: center; gap: 10px; }
  .clip-meta { font-size: 12px; color: var(--muted); }
  .nav-btns { display: flex; gap: 8px; }
  button.btn {
    padding: 7px 12px; border: 1px solid var(--line); border-radius: 6px;
    background: #fff; color: var(--ink); font-size: 13px; cursor: pointer; font-weight: 500;
  }
  button.btn:hover { background: var(--card); }
  button.btn.primary { background: var(--taupe); color: #fff; border-color: var(--taupe); }

  /* Video Grid */
  .videos {
    display: grid; gap: 14px; padding: 14px 20px 8px 20px; flex: 1; min-height: 360px;
    grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); align-items: start;
  }
  .vcard {
    background: #111; border-radius: 10px; overflow: hidden; border: 1px solid var(--line);
    display: flex; flex-direction: column;
  }
  .vlabel {
    background: var(--card); color: var(--ink); padding: 6px 12px; font-size: 12px;
    font-weight: 600; display: flex; justify-content: space-between; border-bottom: 1px solid var(--line);
  }
  video { width: 100%; max-height: 54vh; background: #000; display: block; }

  /* Transport controls */
  .transport {
    margin: 6px 20px; padding: 10px 14px; background: #fff; border: 1px solid var(--line);
    border-radius: 8px; display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
  }
  .transport input[type="range"] { flex: 1; min-width: 180px; accent-color: var(--taupe); }
  .timecode { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: var(--muted); min-width: 125px; text-align: right; }

  /* Rating bar */
  .review-panel {
    margin: 6px 20px 16px 20px; padding: 14px 16px; background: var(--card);
    border: 1px solid var(--line); border-radius: 8px; display: flex; flex-direction: column; gap: 10px;
  }
  .row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .rate-btn {
    padding: 8px 16px; border-radius: 6px; border: 2px solid var(--line); background: #fff;
    font-weight: 700; font-size: 13px; cursor: pointer;
  }
  .rate-btn.pass.selected { background: var(--pass); color: #fff; border-color: var(--pass); }
  .rate-btn.minor.selected { background: var(--minor); color: #fff; border-color: var(--minor); }
  .rate-btn.fail.selected { background: var(--fail); color: #fff; border-color: var(--fail); }
  .tag-btn {
    padding: 5px 10px; border-radius: 99px; border: 1px solid var(--line); background: #fff;
    font-size: 12px; cursor: pointer; color: var(--muted);
  }
  .tag-btn.selected { background: var(--ink); color: #fff; border-color: var(--ink); }
  .notes-input {
    flex: 1; min-width: 220px; padding: 7px 10px; border: 1px solid var(--line);
    border-radius: 6px; font-size: 13px; background: #fff;
  }
  .shortcuts { font-size: 11.5px; color: var(--muted); }
  kbd {
    background: #fff; border: 1px solid var(--line); border-radius: 4px; padding: 1px 5px;
    font-family: ui-monospace, monospace; font-size: 11px;
  }
  .save-ind { font-size: 12px; color: var(--pass); font-weight: 600; margin-left: auto; }
</style>
</head>
<body>
  <aside class="sidebar">
    <div class="sidebar-header">
      <h1>BISINDO Avatar Validator</h1>
      <div class="stats" id="statsBar">Loading...</div>
    </div>
    <div class="search-box">
      <input id="searchInput" type="text" placeholder="Search gloss (e.g. bagaimana)..." />
      <div class="filters">
        <button data-filter="all" class="active">All</button>
        <button data-filter="unreviewed">Todo</button>
        <button data-filter="pass">Pass</button>
        <button data-filter="minor">Minor</button>
        <button data-filter="fail">Fail</button>
      </div>
    </div>
    <div class="clip-list" id="clipList"></div>
  </aside>

  <main class="main">
    <header class="topbar">
      <div>
        <div class="clip-title">
          <span id="clipName">—</span>
          <span class="clip-meta" id="clipIdx"></span>
        </div>
        <div class="clip-meta" id="clipPaths"></div>
      </div>
      <div class="nav-btns">
        <button class="btn" id="prevBtn" title="Previous (B)">← Prev</button>
        <button class="btn" id="nextUnrevBtn" title="Next unreviewed (U)">Next Todo</button>
        <button class="btn primary" id="nextBtn" title="Next (N)">Next →</button>
      </div>
    </header>

    <section class="videos" id="videoGrid">
      <div class="vcard">
        <div class="vlabel"><span>Real Signer Video</span><span id="realInfo"></span></div>
        <video id="vReal" muted playsinline preload="auto"></video>
      </div>
      <div class="vcard">
        <div class="vlabel"><span>Avatar — Front Camera</span><span id="frontInfo"></span></div>
        <video id="vFront" muted playsinline preload="auto"></video>
      </div>
      <div class="vcard" id="sideCard" style="display:none;">
        <div class="vlabel"><span>Avatar — Side Camera</span><span id="sideInfo"></span></div>
        <video id="vSide" muted playsinline preload="auto"></video>
      </div>
    </section>

    <section class="transport">
      <button class="btn primary" id="playBtn">▶ Play</button>
      <button class="btn" id="stepBackBtn">−1f</button>
      <button class="btn" id="stepFwdBtn">+1f</button>
      <button class="btn" id="speedBtn">1.0×</button>
      <button class="btn" id="loopBtn">Loop: ON</button>
      <input type="range" id="scrubber" min="0" max="1000" value="0" />
      <span class="timecode" id="timecode">0.00s / 0.00s (f0)</span>
    </section>

    <section class="review-panel">
      <div class="row">
        <strong style="font-size:13px;">Verdict:</strong>
        <button class="rate-btn pass" data-status="pass">1 · Pass</button>
        <button class="rate-btn minor" data-status="minor">2 · Minor Issue</button>
        <button class="rate-btn fail" data-status="fail">3 · Fail</button>
        <span class="save-ind" id="saveInd"></span>
      </div>
      <div class="row">
        <strong style="font-size:13px;">Issue Tags:</strong>
        <button class="tag-btn" data-tag="handshape">[H] Handshape</button>
        <button class="tag-btn" data-tag="palm_roll">[P] Palm Roll</button>
        <button class="tag-btn" data-tag="depth">[D] Depth / Arm</button>
        <button class="tag-btn" data-tag="face">[F] Face / Head</button>
        <button class="tag-btn" data-tag="timing">[T] Timing / Jitter</button>
        <input class="notes-input" id="notesInput" type="text" placeholder="Optional note for supervisor..." />
      </div>
      <div class="shortcuts">
        Shortcuts: <kbd>Space</kbd> Play/Pause · <kbd>←</kbd>/<kbd>→</kbd> ±1 frame ·
        <kbd>1</kbd> Pass <kbd>2</kbd> Minor <kbd>3</kbd> Fail ·
        <kbd>H</kbd><kbd>P</kbd><kbd>D</kbd><kbd>F</kbd><kbd>T</kbd> Tags ·
        <kbd>N</kbd>/<kbd>B</kbd> Next/Prev · <kbd>U</kbd> Next Todo · <kbd>S</kbd> Speed · <kbd>L</kbd> Loop
      </div>
    </section>
  </main>

<script>
const FPS = 30.0;
const SPEEDS = [1.0, 0.5, 0.25, 1.5];
let allClips = [];
let filtered = [];
let currentStem = null;
let currentFilter = "all";
let speedIdx = 0;
let loopOn = true;
let rafId = null;

const vReal = document.getElementById("vReal");
const vFront = document.getElementById("vFront");
const vSide = document.getElementById("vSide");
const sideCard = document.getElementById("sideCard");
const scrubber = document.getElementById("scrubber");
const timecode = document.getElementById("timecode");
const playBtn = document.getElementById("playBtn");
const notesInput = document.getElementById("notesInput");
const saveInd = document.getElementById("saveInd");

function activeVideos() {
  const vids = [vReal, vFront];
  if (sideCard.style.display !== "none") vids.push(vSide);
  return vids;
}

async function fetchClips() {
  const res = await fetch("/api/clips");
  allClips = await res.json();
  updateStats();
  applyFilter();
  if (!currentStem && filtered.length) {
    loadClip(filtered[0].stem);
  }
}

function updateStats() {
  const total = allClips.length;
  const pass = allClips.filter(c => c.status === "pass").length;
  const minor = allClips.filter(c => c.status === "minor").length;
  const fail = allClips.filter(c => c.status === "fail").length;
  const done = pass + minor + fail;
  document.getElementById("statsBar").innerHTML = `
    <span class="pill">${done}/${total} done</span>
    <span class="pill pass">Pass ${pass}</span>
    <span class="pill minor">Minor ${minor}</span>
    <span class="pill fail">Fail ${fail}</span>
  `;
}

function applyFilter() {
  const q = document.getElementById("searchInput").value.trim().toLowerCase();
  filtered = allClips.filter(c => {
    if (q && !c.stem.toLowerCase().includes(q)) return false;
    if (currentFilter === "unreviewed") return !c.status;
    if (currentFilter !== "all") return c.status === currentFilter;
    return true;
  });
  renderList();
}

function renderList() {
  const el = document.getElementById("clipList");
  el.innerHTML = "";
  for (const c of filtered) {
    const div = document.createElement("div");
    div.className = "clip-item" + (c.stem === currentStem ? " active" : "");
    div.innerHTML = `<span>${c.stem}</span><span class="dot ${c.status || ''}"></span>`;
    div.onclick = () => loadClip(c.stem);
    el.appendChild(div);
  }
}

function getClip(stem) { return allClips.find(c => c.stem === stem); }

function loadClip(stem) {
  const c = getClip(stem);
  if (!c) return;
  pauseAll();
  currentStem = stem;
  document.getElementById("clipName").textContent = c.stem;
  const idx = filtered.findIndex(x => x.stem === stem);
  document.getElementById("clipIdx").textContent = idx >= 0 ? `(${idx + 1} / ${filtered.length} shown)` : "";
  document.getElementById("clipPaths").textContent =
    `Real: ${c.stem}.mp4  |  Avatar: ${c.has_front ? c.stem + '_front.mp4' : 'missing'}${c.has_side ? ' + ' + c.stem + '_side.mp4' : ''}`;

  vReal.src = `/video/real/${encodeURIComponent(c.stem)}`;
  vFront.src = `/video/front/${encodeURIComponent(c.stem)}`;
  if (c.has_side) {
    sideCard.style.display = "";
    vSide.src = `/video/side/${encodeURIComponent(c.stem)}`;
  } else {
    sideCard.style.display = "none";
    vSide.removeAttribute("src");
  }

  for (const v of activeVideos()) {
    v.playbackRate = SPEEDS[speedIdx];
    v.loop = loopOn;
    v.load();
  }
  scrubber.value = 0;
  notesInput.value = c.notes || "";
  syncRatingUI(c);
  renderList();
  saveInd.textContent = "";
}

function syncRatingUI(c) {
  document.querySelectorAll(".rate-btn").forEach(b => {
    b.classList.toggle("selected", b.dataset.status === c.status);
  });
  const tags = new Set((c.tags || "").split(";").filter(Boolean));
  document.querySelectorAll(".tag-btn").forEach(b => {
    b.classList.toggle("selected", tags.has(b.dataset.tag));
  });
}

async function saveCurrent(autoNext = false) {
  const c = getClip(currentStem);
  if (!c) return;
  const payload = {
    stem: c.stem,
    status: c.status || "",
    tags: c.tags || "",
    notes: notesInput.value.trim(),
    has_front: c.has_front,
    has_side: c.has_side,
  };
  c.notes = payload.notes;
  const res = await fetch("/api/rate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (res.ok) {
    saveInd.textContent = "Saved ✓";
    updateStats();
    renderList();
    if (autoNext) moveClip(1);
  }
}

function playAll() {
  const t = vReal.currentTime;
  for (const v of activeVideos()) {
    if (Math.abs(v.currentTime - t) > 0.04) v.currentTime = t;
    v.playbackRate = SPEEDS[speedIdx];
    v.play().catch(() => {});
  }
  playBtn.textContent = "⏸ Pause";
  tick();
}

function pauseAll() {
  for (const v of activeVideos()) v.pause();
  playBtn.textContent = "▶ Play";
  if (rafId) cancelAnimationFrame(rafId);
}

function togglePlay() {
  if (vReal.paused) playAll(); else pauseAll();
}

function seekAll(t) {
  const dur = vReal.duration || 0;
  const clamped = Math.max(0, Math.min(dur, t));
  for (const v of activeVideos()) v.currentTime = clamped;
  updateTimecode();
}

function stepFrame(delta) {
  pauseAll();
  seekAll((vReal.currentTime || 0) + delta / FPS);
}

function updateTimecode() {
  const t = vReal.currentTime || 0;
  const dur = vReal.duration || 0;
  const f = Math.round(t * FPS);
  if (dur > 0) scrubber.value = Math.round((t / dur) * 1000);
  timecode.textContent = `${t.toFixed(2)}s / ${dur.toFixed(2)}s (f${f})`;
}

function tick() {
  if (!vReal.paused) {
    // Keep avatar videos gently locked to real video time
    const t = vReal.currentTime;
    for (const v of activeVideos().slice(1)) {
      if (Math.abs(v.currentTime - t) > 0.08) v.currentTime = t;
    }
    updateTimecode();
    rafId = requestAnimationFrame(tick);
  }
}

function moveClip(delta) {
  if (!filtered.length) return;
  const idx = filtered.findIndex(c => c.stem === currentStem);
  const next = (idx + delta + filtered.length) % filtered.length;
  loadClip(filtered[next].stem);
}

function jumpNextUnreviewed() {
  const idx = allClips.findIndex(c => c.stem === currentStem);
  for (let i = 1; i <= allClips.length; i++) {
    const cand = allClips[(idx + i) % allClips.length];
    if (!cand.status) { loadClip(cand.stem); return; }
  }
}

// Event bindings
playBtn.onclick = togglePlay;
document.getElementById("stepBackBtn").onclick = () => stepFrame(-1);
document.getElementById("stepFwdBtn").onclick = () => stepFrame(1);
document.getElementById("speedBtn").onclick = () => {
  speedIdx = (speedIdx + 1) % SPEEDS.length;
  const r = SPEEDS[speedIdx];
  document.getElementById("speedBtn").textContent = `${r}×`;
  for (const v of activeVideos()) v.playbackRate = r;
};
document.getElementById("loopBtn").onclick = () => {
  loopOn = !loopOn;
  document.getElementById("loopBtn").textContent = `Loop: ${loopOn ? "ON" : "OFF"}`;
  for (const v of activeVideos()) v.loop = loopOn;
};
scrubber.oninput = () => {
  const dur = vReal.duration || 0;
  seekAll((scrubber.value / 1000) * dur);
};
document.getElementById("prevBtn").onclick = () => moveClip(-1);
document.getElementById("nextBtn").onclick = () => moveClip(1);
document.getElementById("nextUnrevBtn").onclick = jumpNextUnreviewed;
document.getElementById("searchInput").oninput = applyFilter;

document.querySelectorAll(".filters button").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll(".filters button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentFilter = btn.dataset.filter;
    applyFilter();
  };
});

document.querySelectorAll(".rate-btn").forEach(btn => {
  btn.onclick = () => {
    const c = getClip(currentStem);
    if (!c) return;
    c.status = btn.dataset.status;
    syncRatingUI(c);
    saveCurrent(false);
  };
});

document.querySelectorAll(".tag-btn").forEach(btn => {
  btn.onclick = () => {
    const c = getClip(currentStem);
    if (!c) return;
    const set = new Set((c.tags || "").split(";").filter(Boolean));
    if (set.has(btn.dataset.tag)) set.delete(btn.dataset.tag); else set.add(btn.dataset.tag);
    c.tags = Array.from(set).sort().join(";");
    syncRatingUI(c);
    saveCurrent(false);
  };
});

notesInput.onchange = () => saveCurrent(false);
vReal.onloadedmetadata = () => {
  document.getElementById("realInfo").textContent = `${vReal.videoWidth}×${vReal.videoHeight}`;
  updateTimecode();
};
vFront.onloadedmetadata = () => {
  document.getElementById("frontInfo").textContent = `${vFront.videoWidth}×${vFront.videoHeight}`;
};
vSide.onloadedmetadata = () => {
  document.getElementById("sideInfo").textContent = `${vSide.videoWidth}×${vSide.videoHeight}`;
};

document.addEventListener("keydown", (e) => {
  if (document.activeElement === notesInput || document.activeElement.id === "searchInput") {
    if (e.key === "Escape") document.activeElement.blur();
    return;
  }
  const k = e.key.toLowerCase();
  if (e.code === "Space") { e.preventDefault(); togglePlay(); }
  else if (e.key === "ArrowLeft") { e.preventDefault(); stepFrame(-1); }
  else if (e.key === "ArrowRight") { e.preventDefault(); stepFrame(1); }
  else if (k === "1") { document.querySelector('.rate-btn[data-status="pass"]').click(); }
  else if (k === "2") { document.querySelector('.rate-btn[data-status="minor"]').click(); }
  else if (k === "3") { document.querySelector('.rate-btn[data-status="fail"]').click(); }
  else if (k === "h") { document.querySelector('.tag-btn[data-tag="handshape"]').click(); }
  else if (k === "p") { document.querySelector('.tag-btn[data-tag="palm_roll"]').click(); }
  else if (k === "d") { document.querySelector('.tag-btn[data-tag="depth"]').click(); }
  else if (k === "f") { document.querySelector('.tag-btn[data-tag="face"]').click(); }
  else if (k === "t") { document.querySelector('.tag-btn[data-tag="timing"]').click(); }
  else if (k === "n" || k === "j") { moveClip(1); }
  else if (k === "b" || k === "k") { moveClip(-1); }
  else if (k === "u") { jumpNextUnreviewed(); }
  else if (k === "s") { document.getElementById("speedBtn").click(); }
  else if (k === "l") { document.getElementById("loopBtn").click(); }
});

fetchClips();
</script>
</body>
</html>
"""


class ValidationStore:
    def __init__(self, real_dir: Path, avatar_dir: Path, csv_path: Path):
        self.real_dir = real_dir
        self.avatar_dir = avatar_dir
        self.csv_path = csv_path
        self.lock = threading.Lock()
        self.ratings: dict[str, dict[str, str]] = {}
        self.clips: list[dict[str, Any]] = []
        self._load_ratings()
        self._scan_clips()

    def _load_ratings(self) -> None:
        if not self.csv_path.exists():
            return
        with self.csv_path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                stem = row.get("stem", "").strip()
                if stem:
                    self.ratings[stem] = row

    def _scan_clips(self) -> None:
        real_map = {
            p.stem: p for p in sorted(self.real_dir.glob("*.mp4")) if p.is_file()
        }
        clips = []
        for stem, real_path in real_map.items():
            front = self.avatar_dir / f"{stem}_front.mp4"
            side = self.avatar_dir / f"{stem}_side.mp4"
            if not front.exists() and not side.exists():
                continue
            saved = self.ratings.get(stem, {})
            clips.append(
                {
                    "stem": stem,
                    "real_path": str(real_path),
                    "front_path": str(front) if front.exists() else "",
                    "side_path": str(side) if side.exists() else "",
                    "has_front": front.exists(),
                    "has_side": side.exists(),
                    "status": saved.get("status", ""),
                    "tags": saved.get("tags", ""),
                    "notes": saved.get("notes", ""),
                }
            )
        self.clips = clips

    def list_public(self) -> list[dict[str, Any]]:
        with self.lock:
            return [
                {
                    "stem": c["stem"],
                    "has_front": c["has_front"],
                    "has_side": c["has_side"],
                    "status": c["status"],
                    "tags": c["tags"],
                    "notes": c["notes"],
                }
                for c in self.clips
            ]

    def get_video_path(self, kind: str, stem: str) -> Path | None:
        for c in self.clips:
            if c["stem"] == stem:
                key = {"real": "real_path", "front": "front_path", "side": "side_path"}.get(kind)
                if key and c[key]:
                    return Path(c[key])
        return None

    def save_rating(self, data: dict[str, Any]) -> None:
        stem = str(data.get("stem", "")).strip()
        if not stem:
            return
        now = datetime.datetime.now().isoformat(timespec="seconds")
        with self.lock:
            for c in self.clips:
                if c["stem"] == stem:
                    c["status"] = str(data.get("status", ""))
                    c["tags"] = str(data.get("tags", ""))
                    c["notes"] = str(data.get("notes", ""))
                    self.ratings[stem] = {
                        "stem": stem,
                        "status": c["status"],
                        "tags": c["tags"],
                        "notes": c["notes"],
                        "has_front": str(c["has_front"]),
                        "has_side": str(c["has_side"]),
                        "updated_at": now,
                    }
                    break
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.csv_path.with_suffix(".csv.tmp")
            with tmp.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                w.writeheader()
                for s in sorted(self.ratings):
                    w.writerow({k: self.ratings[s].get(k, "") for k in CSV_FIELDS})
            tmp.replace(self.csv_path)


def make_handler(store: ValidationStore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _serve_video(self, path: Path) -> None:
            if not path.exists():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            size = path.stat().st_size
            ctype = mimetypes.guess_type(str(path))[0] or "video/mp4"
            range_hdr = self.headers.get("Range")
            start, end = 0, size - 1
            status = HTTPStatus.OK
            if range_hdr:
                m = re.match(r"bytes=(\d+)-(\d*)", range_hdr)
                if m:
                    start = int(m.group(1))
                    if m.group(2):
                        end = min(int(m.group(2)), size - 1)
                    status = HTTPStatus.PARTIAL_CONTENT
            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with path.open("rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except BrokenPipeError:
                        break
                    remaining -= len(chunk)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if parsed.path == "/api/clips":
                self._send_json(store.list_public())
                return
            if parsed.path.startswith("/video/"):
                parts = parsed.path.split("/")
                if len(parts) == 4:
                    kind = parts[2]
                    stem = urllib.parse.unquote(parts[3])
                    p = store.get_video_path(kind, stem)
                    if p:
                        self._serve_video(p)
                        return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path == "/api/rate":
                n = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(n)
                data = json.loads(body.decode("utf-8"))
                store.save_rating(data)
                self._send_json({"ok": True})
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Side-by-side BISINDO real vs. avatar validator app")
    ap.add_argument("--real-dir", type=Path, default=Path("data/videos"), help="Directory of real BISINDO .mp4 videos")
    ap.add_argument(
        "--avatar-dir",
        type=Path,
        default=Path("data/avatars"),
        help="Directory of rendered avatar <stem>_front.mp4 / <stem>_side.mp4 videos",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=Path("results/avatar_validation.csv"),
        help="CSV output path for saved validation ratings",
    )
    ap.add_argument("--port", type=int, default=8765, help="Local HTTP port")
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = ap.parse_args()

    store = ValidationStore(args.real_dir.expanduser(), args.avatar_dir.expanduser(), args.output.expanduser())
    print(f"Matched {len(store.clips)} clips between:")
    print(f"  Real:   {args.real_dir.expanduser()}")
    print(f"  Avatar: {args.avatar_dir.expanduser()}")
    print(f"  Output: {args.output.expanduser()}")
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Serving validator at {url} (Ctrl+C to stop)")

    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store))
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
