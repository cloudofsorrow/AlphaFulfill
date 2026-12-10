#!/usr/bin/env python3
"""Local v7 human-review UI.

Run from the repository root:

    python static/scripts/v7_review_server.py

Then open the printed local URL. The server edits only files under
static/runs/v7.
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
import sys
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = ROOT / "static" / "runs" / "v7"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from static.src.utils.human_tags import HumanTagIndex, normalize_tags, write_individual_tags


HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>v7 Human Review</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f7f7f4;
      --panel: #ffffff;
      --text: #202124;
      --muted: #6b6f76;
      --line: #d8d9d6;
      --accent: #116a5c;
      --accent-soft: #e5f2ee;
      --bad: #a33a2b;
      --warn: #8b6408;
      --code: #171b21;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    header {
      height: 56px;
      display: flex;
      align-items: center;
      gap: 12px;
      padding: 0 18px;
      border-bottom: 1px solid var(--line);
      background: #fbfbf8;
    }
    header h1 {
      font-size: 18px;
      margin: 0 8px 0 0;
      font-weight: 650;
    }
    select, button, textarea, input {
      font: inherit;
    }
    select, input {
      height: 34px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: white;
      color: var(--text);
      padding: 0 10px;
    }
    button {
      height: 34px;
      border: 1px solid var(--accent);
      border-radius: 6px;
      background: var(--accent);
      color: white;
      padding: 0 12px;
      cursor: pointer;
    }
    button.secondary {
      background: white;
      color: var(--accent);
    }
    main {
      height: calc(100vh - 56px);
      display: grid;
      grid-template-columns: 330px minmax(420px, 1fr) 400px;
      min-height: 600px;
    }
    aside, section {
      min-width: 0;
      overflow: auto;
      border-right: 1px solid var(--line);
    }
    aside {
      background: #fcfcfa;
    }
    .run-note {
      padding: 12px 14px;
      border-bottom: 1px solid var(--line);
      color: var(--muted);
      font-size: 13px;
    }
    .individual {
      width: 100%;
      text-align: left;
      display: grid;
      grid-template-columns: 48px 1fr;
      gap: 8px;
      height: auto;
      min-height: 72px;
      border: 0;
      border-bottom: 1px solid var(--line);
      border-radius: 0;
      background: transparent;
      color: var(--text);
      padding: 10px 12px;
    }
    .individual.active {
      background: var(--accent-soft);
    }
    .rank {
      font-weight: 700;
      color: var(--accent);
    }
    .artifact {
      font-weight: 650;
      overflow-wrap: anywhere;
    }
    .meta {
      color: var(--muted);
      font-size: 12px;
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 4px;
    }
    .workspace {
      display: grid;
      grid-template-rows: auto auto minmax(0, 1fr);
      background: var(--panel);
    }
    .metrics {
      display: grid;
      grid-template-columns: repeat(6, minmax(84px, 1fr));
      gap: 1px;
      background: var(--line);
      border-bottom: 1px solid var(--line);
    }
    .metric {
      background: #fff;
      padding: 10px;
      min-height: 58px;
    }
    .metric span {
      display: block;
      color: var(--muted);
      font-size: 12px;
    }
    .metric strong {
      display: block;
      margin-top: 4px;
      font-size: 15px;
    }
    .tabs {
      display: flex;
      gap: 6px;
      padding: 10px;
      border-bottom: 1px solid var(--line);
      background: #fcfcfa;
    }
    .tabs button {
      width: 112px;
    }
    .tabs button:not(.active) {
      background: white;
      color: var(--accent);
    }
    pre {
      margin: 0;
      padding: 16px;
      background: var(--code);
      color: #edf1f5;
      min-height: 100%;
      overflow: auto;
      font: 12px/1.48 "SFMono-Regular", Consolas, monospace;
      white-space: pre;
    }
    .editor {
      display: grid;
      grid-template-rows: auto minmax(180px, 1fr) auto minmax(180px, 1fr) auto;
      background: #fcfcfa;
      border-right: 0;
    }
    .editor h2 {
      margin: 0;
      padding: 12px 14px;
      font-size: 15px;
      border-bottom: 1px solid var(--line);
    }
    textarea {
      width: 100%;
      height: 100%;
      min-height: 140px;
      resize: none;
      border: 0;
      border-bottom: 1px solid var(--line);
      padding: 12px;
      background: white;
      color: var(--text);
      font: 12px/1.45 "SFMono-Regular", Consolas, monospace;
      outline: none;
    }
    .actions {
      display: flex;
      gap: 8px;
      align-items: center;
      padding: 10px 12px;
      border-bottom: 1px solid var(--line);
    }
    #status {
      color: var(--muted);
      font-size: 12px;
      overflow-wrap: anywhere;
    }
    .empty {
      padding: 20px;
      color: var(--muted);
    }
    @media (max-width: 1100px) {
      main { grid-template-columns: 280px 1fr; }
      .editor { grid-column: 1 / -1; min-height: 520px; }
    }
  </style>
</head>
<body>
  <header>
    <h1>v7 Human Review</h1>
    <select id="runSelect"></select>
    <button id="reload" class="secondary">刷新</button>
    <button id="save">保存修改</button>
    <span id="status"></span>
  </header>
  <main>
    <aside>
      <div class="run-note" id="runNote">选择一个 run 查看末代种群。</div>
      <div id="list"></div>
    </aside>
    <section class="workspace">
      <div class="metrics" id="metrics"></div>
      <div class="tabs">
        <button class="active" data-tab="presolve">presolve</button>
        <button data-tab="dispatch">dispatch</button>
        <button data-tab="index">tag index</button>
      </div>
      <pre id="code"></pre>
    </section>
    <section class="editor">
      <h2>当前个体 tags（JSON）</h2>
      <textarea id="tags"></textarea>
      <div class="actions">
        <button id="insertTemplate" class="secondary">插入 tag 模板</button>
        <button id="formatTags" class="secondary">格式化 tags</button>
      </div>
      <h2>run rules.md</h2>
      <textarea id="rules"></textarea>
      <div class="actions">
        <span>保存会备份 summary.json 和 rules.md。</span>
      </div>
    </section>
  </main>
  <script>
    const state = { runs: [], run: null, selected: null, tab: 'presolve' };
    const $ = (id) => document.getElementById(id);

    function setStatus(text) { $('status').textContent = text || ''; }
    function fmt(x, digits=2) {
      if (x === null || x === undefined || Number.isNaN(Number(x))) return '-';
      return Number(x).toLocaleString(undefined, { maximumFractionDigits: digits });
    }
    function artifactOf(code) {
      const m = String(code || '').match(/Artifact\\s*\\(\\s*id\\s*=\\s*["']([^"']+)/);
      return m ? m[1] : '?';
    }
    async function api(path, options) {
      const res = await fetch(path, options);
      if (!res.ok) throw new Error(await res.text());
      return await res.json();
    }
    async function loadRuns() {
      state.runs = await api('/api/runs');
      $('runSelect').innerHTML = state.runs.map(r => `<option value="${r.path}">${r.name}</option>`).join('');
      if (state.runs.length) await loadRun(state.runs[0].path);
    }
    async function loadRun(path) {
      setStatus('读取中...');
      state.run = await api('/api/run?path=' + encodeURIComponent(path));
      $('rules').value = state.run.rules || '';
      $('runNote').textContent = `${state.run.name} · gen ${state.run.iteration} · pop ${state.run.population.length}`;
      renderList();
      selectIndividual(state.run.population[0]?.id);
      setStatus('已加载');
    }
    function renderList() {
      const list = $('list');
      list.innerHTML = state.run.population.map((ind, idx) => {
        const r = ind.result || {};
        const open = (ind.human_tags || []).filter(t => (t.status || 'open') === 'open').length;
        return `<button class="individual ${state.selected && state.selected.id === ind.id ? 'active' : ''}" data-id="${ind.id}">
          <div class="rank">#${idx + 1}<br>ID ${ind.id}</div>
          <div>
            <div class="artifact">${artifactOf(ind.presolve_code)}</div>
            <div class="meta">
              <span>cost ${fmt(r.cost_real)}</span>
              <span>regret ${fmt(r.regret, 4)}</span>
              <span>${open} open tag</span>
            </div>
          </div>
        </button>`;
      }).join('');
      list.querySelectorAll('.individual').forEach(btn => {
        btn.addEventListener('click', () => selectIndividual(Number(btn.dataset.id)));
      });
    }
    function selectIndividual(id) {
      state.selected = state.run.population.find(ind => ind.id === id) || null;
      renderList();
      renderSelected();
    }
    function renderSelected() {
      if (!state.selected) {
        $('metrics').innerHTML = '';
        $('code').textContent = '没有个体。';
        $('tags').value = '[]';
        return;
      }
      const r = state.selected.result || {};
      const metricData = [
        ['cost', fmt(r.cost_real)],
        ['regret', fmt(r.regret, 5)],
        ['IG random', fmt(r.ig_random)],
        ['IG shuffled', fmt(r.ig_shuffled)],
        ['fictitious', fmt(r.n_fictitious_units, 0)],
        ['split orders', fmt(r.n_split_orders, 0)],
      ];
      $('metrics').innerHTML = metricData.map(([k,v]) => `<div class="metric"><span>${k}</span><strong>${v}</strong></div>`).join('');
      $('tags').value = JSON.stringify(state.selected.human_tags || [], null, 2);
      renderCode();
    }
    function renderCode() {
      if (!state.selected) return;
      let text = '';
      if (state.tab === 'presolve') text = state.selected.presolve_code || '';
      if (state.tab === 'dispatch') text = state.selected.dispatch_code || '';
      if (state.tab === 'index') {
        const rows = (state.run.human_tag_index?.records || []).filter(x => x.individual_id === state.selected.id);
        text = rows.length ? JSON.stringify(rows, null, 2) : 'No human tag index record for this individual.';
      }
      $('code').textContent = text;
    }
    function syncTagsFromEditor() {
      if (!state.selected) return;
      state.selected.human_tags = JSON.parse($('tags').value || '[]');
    }
    async function saveRun() {
      syncTagsFromEditor();
      setStatus('保存中...');
      const tagsById = {};
      for (const ind of state.run.population) tagsById[ind.id] = ind.human_tags || [];
      const payload = { path: state.run.path, rules: $('rules').value, tags_by_id: tagsById };
      const saved = await api('/api/save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      setStatus(`已保存 ${saved.saved_at}`);
    }
    document.querySelectorAll('.tabs button').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.tabs button').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        state.tab = btn.dataset.tab;
        renderCode();
      });
    });
    $('runSelect').addEventListener('change', e => loadRun(e.target.value).catch(err => setStatus(err.message)));
    $('reload').addEventListener('click', () => loadRun($('runSelect').value).catch(err => setStatus(err.message)));
    $('save').addEventListener('click', () => saveRun().catch(err => setStatus(err.message)));
    $('formatTags').addEventListener('click', () => {
      try {
        $('tags').value = JSON.stringify(JSON.parse($('tags').value || '[]'), null, 2);
        syncTagsFromEditor();
      } catch (err) { setStatus(err.message); }
    });
    $('insertTemplate').addEventListener('click', () => {
      try {
        const tags = JSON.parse($('tags').value || '[]');
        const now = new Date();
        const yyyy = now.getFullYear();
        const mm = String(now.getMonth() + 1).padStart(2, '0');
        const dd = String(now.getDate()).padStart(2, '0');
        const stamp = now.toISOString().replace(/[-:.TZ]/g, '').slice(0, 14);
        tags.push({
          id: `human_${state.selected?.id || 'target'}_${stamp}`,
          status: 'open',
          scope: 'both',
          severity: 'medium',
          title: 'Short issue name',
          instruction: 'Preserve the useful idea, but revise the implementation so the presolve artifact semantics and dispatch usage remain consistent.',
          rationale: 'The current implementation appears to change the intended economic meaning or scale of the signal between presolve and dispatch.',
          created_at: `${yyyy}-${mm}-${dd}`,
          source: `Human intervention ${yyyy}-${mm}-${dd}`
        });
        $('tags').value = JSON.stringify(tags, null, 2);
        syncTagsFromEditor();
      } catch (err) { setStatus(err.message); }
    });
    loadRuns().catch(err => setStatus(err.message));
  </script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.send_text(HTML, "text/html; charset=utf-8")
            return
        if parsed.path == "/api/runs":
            runs = []
            if RUNS_ROOT.exists():
                for path in sorted(RUNS_ROOT.iterdir()):
                    if (path / "summary.json").is_file():
                        runs.append({"name": path.name, "path": str(path)})
            self.send_json(runs)
            return
        if parsed.path == "/api/run":
            qs = parse_qs(parsed.query)
            path = require_run_path(qs.get("path", [""])[0])
            self.send_json(load_run_payload(path))
            return
        self.send_error(404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/save":
            self.send_error(404)
            return
        length = int(self.headers.get("content-length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        path = require_run_path(str(payload.get("path", "")))
        saved_at = save_run_payload(path, payload)
        self.send_json({"ok": True, "saved_at": saved_at})

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def send_text(self, text: str, content_type: str) -> None:
        data = text.encode("utf-8")
        self.send_response(200)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, payload: Any) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("content-type", "application/json; charset=utf-8")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def require_run_path(value: str) -> Path:
    path = Path(value).resolve()
    root = RUNS_ROOT.resolve()
    if root not in path.parents and path != root:
        raise ValueError("run path must be under static/runs/v7")
    if not (path / "summary.json").is_file():
        raise ValueError(f"summary.json not found: {html.escape(str(path))}")
    return path


def load_run_payload(path: Path) -> dict[str, Any]:
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    population = summary.get("population") or []
    population.sort(key=lambda ind: float((ind.get("result") or {}).get("cost_real", float("inf"))))
    rules = (path / "rules.md").read_text(encoding="utf-8") if (path / "rules.md").exists() else ""
    human_tag_index = HumanTagIndex(path).load()
    return {
        "name": path.name,
        "path": str(path),
        "iteration": summary.get("iteration"),
        "api_calls": summary.get("api_calls"),
        "population": population,
        "rules": rules,
        "human_tag_index": human_tag_index,
    }


def save_run_payload(path: Path, payload: dict[str, Any]) -> str:
    saved_at = datetime.now().isoformat(timespec="seconds")
    summary_path = path / "summary.json"
    rules_path = path / "rules.md"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    backup_suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
    shutil.copyfile(summary_path, path / f"summary.json.bak_{backup_suffix}")
    if rules_path.exists():
        shutil.copyfile(rules_path, path / f"rules.md.bak_{backup_suffix}")

    before_tags_by_id = {
        int(ind.get("id")): normalize_tags(ind.get("human_tags", []))
        for ind in summary.get("population", [])
        if ind.get("id") is not None
    }
    tags_by_id = {int(k): v for k, v in (payload.get("tags_by_id") or {}).items()}
    for ind in summary.get("population", []):
        ind_id = int(ind.get("id"))
        if ind_id in tags_by_id:
            ind["human_tags"] = normalize_tags(tags_by_id[ind_id])
            write_individual_tags(path / "individuals" / f"{ind_id:05d}", ind["human_tags"])
    tag_changes = summarize_tag_changes(before_tags_by_id, tags_by_id)
    rounds = summary.setdefault("human_review_rounds", [])
    rounds.append(
        {
            "review_id": f"ui_save_{backup_suffix}",
            "saved_at": saved_at,
            "source": "static/scripts/v7_review_server.py",
            "note": "Structured tag/rules edit from local review UI.",
            "tag_changes": tag_changes,
        }
    )
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    rules_path.write_text(str(payload.get("rules", "")), encoding="utf-8")
    HumanTagIndex.from_population(path, summary.get("population", [])).save()
    return saved_at


def summarize_tag_changes(
    before_tags_by_id: dict[int, list[dict[str, Any]]],
    after_tags_by_id: dict[int, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    changes: list[dict[str, Any]] = []
    all_ids = sorted(set(before_tags_by_id) | set(after_tags_by_id))
    for ind_id in all_ids:
        before = {str(tag.get("id")): tag for tag in normalize_tags(before_tags_by_id.get(ind_id, []))}
        after = {str(tag.get("id")): tag for tag in normalize_tags(after_tags_by_id.get(ind_id, []))}
        for tag_id in sorted(set(before) | set(after)):
            if not tag_id or tag_id == "None":
                continue
            if tag_id not in before:
                event = "added"
            elif tag_id not in after:
                event = "removed"
            elif before[tag_id] != after[tag_id]:
                event = "updated"
            else:
                continue
            tag = after.get(tag_id) or before.get(tag_id) or {}
            changes.append(
                {
                    "event": event,
                    "individual_id": ind_id,
                    "tag_id": tag_id,
                    "status": tag.get("status", "open"),
                    "scope": tag.get("scope", "both"),
                    "severity": tag.get("severity", "medium"),
                    "title": tag.get("title", ""),
                    "instruction": tag.get("instruction", ""),
                    "rationale": tag.get("rationale", ""),
                    "source": tag.get("source", ""),
                }
            )
    return changes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args(argv)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"v7 review UI: http://{args.host}:{args.port}")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
