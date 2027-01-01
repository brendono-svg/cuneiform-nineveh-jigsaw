#!/usr/bin/env python3
"""
Build the unified Nineveh Cuneiform Workbench (`viewer/nineveh_workbench.html`),
combining BOTH the Precision v8.2 Direct Touching-Join (+) 3D WebGL Inspector
and the Precision v9.0/v9.1 Indirect Same-Tablet (+) & Same-Scribe (~) Explorer
into a single self-contained, zero-CDN application with a fast searchable master list.

Inputs (already built in `viewer/`):
  - `viewer/nineveh_master_desk.html`   (14 verified 3D models & direct-join metrics)
  - `viewer/nineveh_indirect_desk.html` (12 verified 1:1 / 4x loupe indirect & scribe pairs)

Outputs:
  - `viewer/nineveh_workbench.html`     (unified single-file app, ~2.4 MB)
  - `viewer/index.html`                 (tiny instant redirect to nineveh_workbench.html)
  - `$JIGSAW_ARTIFACTS/nineveh_workbench.html` (optional copy when JIGSAW_ARTIFACTS is set)
"""
import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from jigsaw_paths import *  # noqa: E402,F401,F403

import json
import os
import re


def extract_json_var(html_text, var_name):
    m = re.search(rf'const\s+{re.escape(var_name)}\s*=\s*(\{{.*?\}});\n', html_text, re.S)
    if not m:
        raise RuntimeError(f'Could not find `const {var_name} = {{...}};`')
    return json.loads(m.group(1))


def clean_title(headline, a, b):
    t = (headline or '').strip()
    # Strip redundant leading museum number prefixes like "K.3903+ ... — "
    if ' — ' in t:
        left, right = t.split(' — ', 1)
        if any(tok in left for tok in (a.rstrip('+'), b.rstrip('+'), 'Unclassified')):
            return right.strip()
    return t


def build_unified_dataset():
    master_html = open(os.path.join(VIEWER_DIR, 'nineveh_master_desk.html'), encoding='utf-8').read()
    indirect_html = open(os.path.join(VIEWER_DIR, 'nineveh_indirect_desk.html'), encoding='utf-8').read()

    B = extract_json_var(master_html, 'BUNDLE')
    D = extract_json_var(indirect_html, 'DATA')

    wall_by_id = {w['nj_id']: w for w in B['wall']}
    d3_by_id = B['deep_3d']
    ind_by_id = {p['id']: p for p in D['pairs']}

    # Curated display order:
    #   1. Direct Physical Joins (+) — newest v8.2 breakthroughs first, then flagship Tier-1 joins
    #   2. Indirect Same-Tablet (+)  — newest v9 discoveries first, then Tier-2 (which also have 3D!)
    #   3. Same-Scribe Editions (~)  — newest v9 scribe attributions first, then companion pair
    #   4. Calibration Benchmark     — BENCH-01
    preferred_order = [
        'NJ-V8-01', 'NJ-V8-02', 'NJ-NB-0186', 'NJ-V6-01', 'NJ-15K-030',
        'NJ-V7-03', 'NJ-V6-02', 'NJ-NB-0087', 'NJ-V7-05',
        'IND-V9-01', 'IND-V9-02', 'IND-V9-03', 'NJ-V7-02', 'NJ-NV-0236', 'NJ-V7-07',
        'IND-V9-04', 'IND-V9-05', 'IND-V9-06', 'IND-V9-07', 'IND-V9-08', 'NJ-NB-0183',
        'BENCH-01',
    ]
    all_ids = list(preferred_order)
    for x in list(wall_by_id.keys()) + list(ind_by_id.keys()):
        if x not in all_ids:
            all_ids.append(x)

    items = []
    for pid in all_ids:
        w = wall_by_id.get(pid)
        d3 = d3_by_id.get(pid)
        ind = ind_by_id.get(pid)

        if ind:
            kind = 'scribe' if ind['category'] == 'scribe' else 'indirect'
            sym = '(~)' if kind == 'scribe' else '(+)'
            is_new = bool(ind.get('is_new'))
            a, b = ind['a'], ind['b']
            cdli_a, cdli_b = ind.get('ca', ''), ind.get('cb', '')
            title = ind['title']
            subtitle = f"{ind.get('work', '')} · {ind.get('script', '')}".strip(' ·')
            badge = ind.get('badge', '')
            score = float(ind.get('p_v9', 0.0))
            score_label = f"v9 {round(score * 100)}%"
            default_view = 'obv'
        else:
            kind = 'bench' if pid.startswith('BENCH') else 'direct'
            sym = '+'
            is_new = pid in ('NJ-V8-01', 'NJ-V8-02')
            a = (d3 or w)['a']
            b = (d3 or w)['b']
            cdli_a = (d3 or w).get('cdli_a', '')
            cdli_b = (d3 or w).get('cdli_b', '')
            title = clean_title(d3.get('headline', '') if d3 else w.get('ai_note', ''), a, b)
            subtitle = f"{w.get('genre_a', '')} ↔ {w.get('genre_b', '')}" if w else ''
            badge = d3.get('tier', 'Direct Physical Join') if d3 else 'Direct Join'
            score = float(w.get('rank_prob', 0.0)) if w else 0.99
            score_label = f"v8 {round(score * 100)}%"
            default_view = '3d'

        wave = (d3 or w or {}).get('wave', 'v9')
        wave_label = (d3 or w or {}).get('wave_label', ind.get('source', 'v9.0') if ind else 'Nineveh')

        # Build compact searchable haystack
        hay_parts = [pid, a, b, cdli_a, cdli_b, title, subtitle, badge, wave_label]
        if w:
            hay_parts.extend([w.get('genre_a', ''), w.get('genre_b', ''), w.get('ai_note', ''), ' '.join(w.get('rare_words') or [])])
        if d3:
            hay_parts.extend([d3.get('headline', ''), d3.get('verdict', ''), ' '.join(d3.get('highlights') or [])])
        if ind:
            hay_parts.extend([ind.get('work', ''), ind.get('script', ''), ind.get('verdict', ''), ind.get('summary', '')])

        items.append({
            'id': pid,
            'kind': kind,            # 'direct' | 'indirect' | 'scribe' | 'bench'
            'sym': sym,              # '+' | '(+)' | '(~)'
            'is_new': is_new,
            'a': a,
            'b': b,
            'cdli_a': cdli_a,
            'cdli_b': cdli_b,
            'title': title,
            'subtitle': subtitle,
            'badge': badge,
            'score': round(score, 4),
            'score_label': score_label,
            'wave': wave,
            'wave_label': wave_label,
            'has_3d': bool(d3 and d3.get('mesh')),
            'has_plates': bool(ind and ind.get('img_obv')),
            'default_view': default_view,
            'search_text': ' '.join(str(x) for x in hay_parts if x).lower(),
            'direct': {
                'wall': w,
                'deep_3d': d3,
            } if (w or d3) else None,
            'indirect': ind,
        })

    return {
        'items': items,
        'direct_stats': B.get('stats', {}),
        'clusters': B.get('clusters', []),
        'indirect_bench': D.get('bench', {}),
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Nineveh Cuneiform Workbench — Direct (+) &amp; Indirect (+) / Same-Scribe (~)</title>
<meta name="description" content="Unified interactive digital epigraphy workbench for inspecting verified Direct Physical Joins (+), Indirect Same-Tablet Joins (+), and Same-Scribe Editions (~) from the Nineveh Kuyunjik Collection.">
<link rel="icon" href="data:,">
<style>
  :root {
    --bg: #0d0c0a;
    --surface: #151310;
    --surface-2: #1c1915;
    --surface-3: #24201b;
    --hover: #29241e;
    --border: #2c2721;
    --border-strong: #3e372e;
    --text: #f3ede2;
    --text-2: #d6cec0;
    --muted: #988f80;

    --direct: #e08a3c;
    --direct-soft: rgba(224, 138, 60, 0.14);
    --direct-line: rgba(224, 138, 60, 0.42);

    --indirect: #d9a94e;
    --indirect-soft: rgba(217, 169, 78, 0.14);
    --indirect-line: rgba(217, 169, 78, 0.42);

    --scribe: #4da89b;
    --scribe-soft: rgba(77, 168, 155, 0.14);
    --scribe-line: rgba(77, 168, 155, 0.42);

    --bench: #8d9eb5;
    --bench-soft: rgba(141, 158, 181, 0.14);
    --bench-line: rgba(141, 158, 181, 0.4);

    --ok: #58b67b;
    --ok-soft: rgba(88, 182, 123, 0.15);
    --warn: #e09c46;
    --warn-soft: rgba(224, 156, 70, 0.15);
    --danger: #d1645a;
    --danger-soft: rgba(209, 100, 90, 0.15);

    --header-h: 56px;
    --sidebar-w: 356px;
    --radius: 12px;
    --font-sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }

  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    background: var(--bg); color: var(--text);
    font-family: var(--font-sans);
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
    overflow-x: hidden;
  }
  a { color: var(--indirect); text-decoration: none; }
  a:hover { text-decoration: underline; }
  button, input, select { font-family: inherit; color: inherit; }
  .mono { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
  .hidden { display: none !important; }

  /* ==================== TOP BAR ==================== */
  .topbar {
    position: sticky; top: 0; z-index: 40;
    height: var(--header-h);
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 0 16px;
    background: rgba(17, 15, 12, 0.94);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
  }
  .brand-wrap { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .drawer-toggle {
    display: none; align-items: center; gap: 6px;
    padding: 7px 10px; border-radius: 9px;
    border: 1px solid var(--border-strong); background: var(--surface-2);
    font-size: 0.8rem; font-weight: 600; cursor: pointer; white-space: nowrap;
  }
  .brand-mark {
    width: 30px; height: 30px; border-radius: 8px; flex: 0 0 auto;
    display: grid; place-items: center;
    background: linear-gradient(145deg, #2b2319, #1b1610);
    border: 1px solid var(--border-strong);
    color: var(--direct); font-size: 0.95rem; font-weight: 800;
  }
  .brand-text { min-width: 0; }
  .brand-text h1 {
    margin: 0; font-size: 0.96rem; font-weight: 700; letter-spacing: -0.01em;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .brand-text p {
    margin: 0; font-size: 0.72rem; color: var(--muted);
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }

  .nav-seg {
    display: inline-flex; padding: 3px; border-radius: 10px;
    background: var(--surface-2); border: 1px solid var(--border);
    gap: 2px;
  }
  .nav-btn {
    border: none; background: transparent; color: var(--muted);
    padding: 6px 12px; border-radius: 7px;
    font-size: 0.8rem; font-weight: 600; cursor: pointer;
    transition: background .15s, color .15s; white-space: nowrap;
  }
  .nav-btn:hover { color: var(--text); }
  .nav-btn.active { background: var(--surface-3); color: var(--text); box-shadow: 0 1px 2px rgba(0,0,0,0.35); }

  .top-actions { display: flex; align-items: center; gap: 8px; flex: 0 0 auto; }
  .btn {
    display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    padding: 6px 11px; border-radius: 8px;
    border: 1px solid var(--border-strong); background: var(--surface-2);
    color: var(--text-2); font-size: 0.78rem; font-weight: 600;
    cursor: pointer; transition: background .15s, border-color .15s, color .15s;
    white-space: nowrap;
  }
  .btn:hover { background: var(--hover); color: var(--text); border-color: #50473c; }
  .btn:disabled { opacity: 0.4; cursor: not-allowed; }
  .btn-primary { background: var(--direct-soft); color: var(--direct); border-color: var(--direct-line); }
  .btn-primary:hover { background: rgba(224,138,60,0.22); }
  .btn-active { background: var(--direct); color: #120f0b; border-color: var(--direct); }
  .btn-active:hover { background: #ec9749; color: #120f0b; }
  .btn-ok { background: var(--ok-soft); color: var(--ok); border-color: rgba(88,182,123,0.45); }
  .btn-warn { background: var(--warn-soft); color: var(--warn); border-color: rgba(224,156,70,0.45); }
  .btn-danger { background: var(--danger-soft); color: var(--danger); border-color: rgba(209,100,90,0.45); }
  .kept-chip {
    font-size: 0.74rem; padding: 4px 9px; border-radius: 999px;
    background: var(--ok-soft); color: var(--ok); border: 1px solid rgba(88,182,123,0.35);
    font-weight: 600;
  }

  /* ==================== WORKBENCH SPLIT SHELL ==================== */
  .shell {
    display: grid;
    grid-template-columns: var(--sidebar-w) minmax(0, 1fr);
    min-height: calc(100vh - var(--header-h));
  }

  /* ==================== LEFT CATALOGUE SIDEBAR ==================== */
  .sidebar {
    position: sticky; top: var(--header-h);
    height: calc(100vh - var(--header-h));
    display: flex; flex-direction: column;
    background: var(--surface);
    border-right: 1px solid var(--border);
    overflow: hidden;
  }
  .sb-head {
    padding: 12px 12px 10px;
    border-bottom: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 9px;
    background: #13110e;
  }
  .sb-mobile-top { display: none; align-items: center; justify-content: space-between; }
  .sb-mobile-top strong { font-size: 0.88rem; }

  .mode-tabs {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px;
    background: var(--bg); padding: 3px; border-radius: 9px; border: 1px solid var(--border);
  }
  .m-tab {
    border: none; background: transparent; color: var(--muted);
    padding: 6px 4px; border-radius: 6px; cursor: pointer;
    font-size: 0.72rem; font-weight: 600; text-align: center;
    transition: .14s; line-height: 1.2;
  }
  .m-tab .mc { display: block; font-size: 0.66rem; opacity: 0.8; margin-top: 1px; }
  .m-tab:hover { color: var(--text); }
  .m-tab.active { background: var(--surface-3); color: var(--text); }
  .m-tab.active[data-mode="direct"] { background: var(--direct-soft); color: var(--direct); }
  .m-tab.active[data-mode="indirect"] { background: var(--indirect-soft); color: var(--indirect); }
  .m-tab.active[data-mode="scribe"] { background: var(--scribe-soft); color: var(--scribe); }

  .search-box { position: relative; display: flex; align-items: center; }
  .search-box input {
    width: 100%; padding: 8px 28px 8px 30px; border-radius: 8px;
    border: 1px solid var(--border-strong); background: var(--surface-2);
    font-size: 0.8rem; outline: none; transition: border-color .15s;
  }
  .search-box input:focus { border-color: var(--direct); }
  .search-box input::placeholder { color: var(--muted); }
  .search-ico { position: absolute; left: 9px; color: var(--muted); font-size: 0.82rem; pointer-events: none; }
  .search-clr {
    position: absolute; right: 6px; border: none; background: transparent;
    color: var(--muted); cursor: pointer; font-size: 0.9rem; padding: 2px 5px; border-radius: 4px;
  }
  .search-clr:hover { color: var(--text); background: var(--hover); }

  .sb-filters {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
  }
  .mini-pills { display: flex; gap: 4px; flex-wrap: wrap; }
  .mpill {
    border: 1px solid var(--border); background: var(--surface-2); color: var(--muted);
    padding: 3px 7px; border-radius: 6px; font-size: 0.69rem; font-weight: 600; cursor: pointer;
  }
  .mpill:hover { color: var(--text); }
  .mpill.active { background: var(--surface-3); color: var(--text); border-color: var(--border-strong); }
  .sort-sel {
    border: 1px solid var(--border); background: var(--surface-2); color: var(--text-2);
    border-radius: 6px; padding: 3px 6px; font-size: 0.7rem; cursor: pointer; outline: none;
  }

  .pair-list {
    flex: 1 1 auto; overflow-y: auto; padding: 8px;
    display: flex; flex-direction: column; gap: 5px;
    scrollbar-width: thin; scrollbar-color: #353028 transparent;
  }
  .pair-group-hdr {
    padding: 8px 6px 3px; font-size: 0.68rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted);
    display: flex; justify-content: space-between; align-items: center;
  }
  .pair-row {
    width: 100%; text-align: left; cursor: pointer;
    display: grid; grid-template-columns: 44px minmax(0, 1fr); gap: 9px; align-items: center;
    padding: 8px 9px; border-radius: 10px;
    border: 1px solid transparent; background: var(--surface-2);
    transition: background .12s, border-color .12s, transform .1s;
    position: relative;
  }
  .pair-row:hover { background: var(--hover); border-color: var(--border-strong); }
  .pair-row.active {
    background: #252018;
    border-color: var(--border-strong);
  }
  .pair-row.active::before {
    content: ""; position: absolute; left: 0; top: 8px; bottom: 8px; width: 3px; border-radius: 0 3px 3px 0;
    background: var(--direct);
  }
  .pair-row.active.k-indirect::before { background: var(--indirect); }
  .pair-row.active.k-scribe::before { background: var(--scribe); }
  .pair-row.active.k-bench::before { background: var(--bench); }

  .row-thumb {
    width: 44px; height: 44px; border-radius: 7px; overflow: hidden;
    background: #0c0b09; border: 1px solid var(--border);
    display: flex; align-items: center; justify-content: center; flex-shrink: 0;
  }
  .row-thumb img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .row-main { min-width: 0; }
  .row-top {
    display: flex; align-items: center; justify-content: space-between; gap: 5px;
    font-size: 0.69rem;
  }
  .row-id-wrap { display: flex; align-items: center; gap: 5px; min-width: 0; }
  .row-id { font-weight: 700; color: var(--direct); }
  .k-indirect .row-id { color: var(--indirect); }
  .k-scribe .row-id { color: var(--scribe); }
  .k-bench .row-id { color: var(--bench); }

  .tag-new {
    font-size: 0.6rem; font-weight: 700; padding: 1px 5px; border-radius: 4px;
    background: var(--ok-soft); color: var(--ok); letter-spacing: 0.03em;
  }
  .row-score { font-size: 0.68rem; color: var(--muted); font-weight: 600; flex-shrink: 0; }
  .row-nums {
    font-size: 0.8rem; font-weight: 700; color: var(--text); margin-top: 2px;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .row-nums .sym { font-weight: 700; opacity: 0.85; padding: 0 2px; }
  .k-direct .row-nums .sym { color: var(--direct); }
  .k-indirect .row-nums .sym { color: var(--indirect); }
  .k-scribe .row-nums .sym { color: var(--scribe); }
  .k-bench .row-nums .sym { color: var(--bench); }

  .row-sub {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    margin-top: 2px;
  }
  .row-title {
    font-size: 0.71rem; color: var(--muted);
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .cap-dots { display: flex; align-items: center; gap: 3px; flex-shrink: 0; }
  .cap {
    font-size: 0.6rem; font-weight: 700; padding: 1px 4px; border-radius: 4px;
    background: var(--bg); color: var(--muted); border: 1px solid var(--border);
  }
  .dec-dot { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }
  .dec-keep { background: var(--ok); }
  .dec-maybe { background: var(--warn); }
  .dec-dismiss { background: var(--danger); }

  .sb-foot {
    padding: 9px 12px; border-top: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    background: #13110e; font-size: 0.75rem; color: var(--muted);
  }

  /* ==================== MAIN DETAIL STAGE ==================== */
  .main-pane {
    min-width: 0; padding: 18px 22px 56px;
    max-width: 1240px; width: 100%; margin: 0 auto;
  }
  .pair-header {
    display: flex; flex-wrap: wrap; align-items: flex-start; justify-content: space-between; gap: 14px;
    padding-bottom: 14px; border-bottom: 1px solid var(--border);
  }
  .ph-left { min-width: 0; flex: 1 1 380px; }
  .ph-kicker {
    display: flex; flex-wrap: wrap; align-items: center; gap: 7px; margin-bottom: 6px;
  }
  .kind-pill {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 3px 9px; border-radius: 999px; font-size: 0.72rem; font-weight: 700;
    border: 1px solid var(--border-strong); background: var(--surface-2);
  }
  .kind-pill.direct { background: var(--direct-soft); color: var(--direct); border-color: var(--direct-line); }
  .kind-pill.indirect { background: var(--indirect-soft); color: var(--indirect); border-color: var(--indirect-line); }
  .kind-pill.scribe { background: var(--scribe-soft); color: var(--scribe); border-color: var(--scribe-line); }
  .kind-pill.bench { background: var(--bench-soft); color: var(--bench); border-color: var(--bench-line); }

  .ph-title {
    margin: 0; font-size: 1.38rem; font-weight: 750; letter-spacing: -0.015em;
    color: var(--text); line-height: 1.25; overflow-wrap: anywhere;
  }
  .ph-sub { margin: 4px 0 0; font-size: 0.88rem; color: var(--text-2); }
  .ph-links {
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    margin-top: 8px; font-size: 0.75rem; color: var(--muted);
  }
  .ph-links a {
    display: inline-flex; align-items: center; gap: 4px;
    padding: 2px 7px; border-radius: 6px;
    background: var(--surface-2); border: 1px solid var(--border);
    color: var(--text-2); font-weight: 500;
  }
  .ph-links a:hover { border-color: var(--border-strong); color: var(--text); text-decoration: none; }

  .triage-box {
    display: flex; flex-direction: column; align-items: flex-end; gap: 6px; flex: 0 0 auto;
  }
  .triage-btns { display: flex; gap: 6px; }
  .triage-hint { font-size: 0.69rem; color: var(--muted); }

  /* ==================== STAGE CARD (3D & 2D PLATES) ==================== */
  .stage-card {
    margin-top: 16px;
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--radius); overflow: hidden;
  }
  .stage-toolbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;
    padding: 10px 12px; background: #12100d; border-bottom: 1px solid var(--border);
  }
  .stage-tabs { display: flex; flex-wrap: wrap; gap: 6px; }
  .st-btn {
    border: 1px solid var(--border); background: var(--surface-2); color: var(--muted);
    padding: 7px 12px; border-radius: 8px; font-size: 0.79rem; font-weight: 600;
    cursor: pointer; transition: .14s; display: inline-flex; align-items: center; gap: 6px;
  }
  .st-btn:hover { color: var(--text); border-color: var(--border-strong); }
  .st-btn.active { background: var(--text); color: #12100d; border-color: var(--text); }
  .st-btn .kbd {
    font-size: 0.66rem; opacity: 0.65; font-family: var(--font-mono);
    padding: 0 4px; border-radius: 4px; border: 1px solid currentColor;
  }
  .stage-tip { font-size: 0.74rem; color: var(--muted); }

  /* 2D Plate Viewport */
  .plate-stage {
    background: #0a0908; padding: 14px; text-align: center; cursor: zoom-in;
    position: relative;
  }
  .plate-stage img {
    max-width: 100%; max-height: 600px; width: auto; height: auto;
    border-radius: 8px; display: block; margin: 0 auto;
    box-shadow: 0 8px 28px rgba(0,0,0,0.55);
  }
  .plate-zoom-pill {
    position: absolute; right: 20px; bottom: 20px;
    background: rgba(15, 13, 11, 0.85); color: var(--text-2);
    border: 1px solid var(--border-strong); border-radius: 8px;
    padding: 5px 10px; font-size: 0.73rem; font-weight: 600; pointer-events: none;
  }

  /* Split Thumbnails & Transects view (for direct joins) */
  .split-photos {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px;
    padding: 14px; background: #0b0a09;
  }
  .split-photo-box {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px; text-align: center;
  }
  .split-photo-box img {
    max-width: 100%; max-height: 360px; object-fit: contain; border-radius: 6px;
    cursor: zoom-in; display: block; margin: 0 auto;
  }
  .split-photo-cap {
    margin-top: 8px; font-size: 0.76rem; color: var(--text-2); font-weight: 600;
  }

  /* 3D WebGL Viewport */
  .gl-wrap {
    position: relative; width: 100%; height: 460px;
    background: #141210; overflow: hidden;
  }
  .gl-wrap.is-fullscreen {
    position: fixed; inset: 0; z-index: 90; width: 100vw; height: 100vh;
    border-radius: 0;
  }
  #gl-canvas {
    width: 100%; height: 100%; display: block;
    touch-action: pan-y; cursor: grab;
  }
  #gl-canvas:active { cursor: grabbing; }
  .gl-wrap.is-fullscreen #gl-canvas { touch-action: none; }
  #overlay-canvas {
    position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none;
  }
  .gl-hud {
    position: absolute; left: 12px; top: 12px; display: flex; flex-wrap: wrap; gap: 6px;
    pointer-events: none;
  }
  .hud-pill {
    background: rgba(15, 13, 11, 0.84); border: 1px solid rgba(255,255,255,0.12);
    color: var(--text-2); padding: 4px 8px; border-radius: 7px; font-size: 0.7rem;
  }
  .gl-zoom-stack {
    position: absolute; right: 12px; bottom: 12px;
    display: flex; flex-direction: column; gap: 5px; z-index: 5;
  }
  .gl-zbtn {
    width: 34px; height: 34px; border-radius: 8px;
    border: 1px solid var(--border-strong); background: rgba(20, 18, 15, 0.88);
    color: var(--text); font-size: 1rem; font-weight: 700; cursor: pointer;
    display: grid; place-items: center;
  }
  .gl-zbtn:hover { background: var(--surface-3); }
  .ruler-hud {
    position: absolute; left: 50%; top: 12px; transform: translateX(-50%);
    background: rgba(224, 138, 60, 0.92); color: #120f0b;
    padding: 5px 12px; border-radius: 999px; font-size: 0.76rem; font-weight: 700;
    z-index: 6;
  }
  .fs-topbar {
    position: absolute; top: 0; left: 0; right: 0; z-index: 10;
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 14px; background: rgba(13, 12, 10, 0.86); border-bottom: 1px solid var(--border);
  }
  .fs-dock {
    position: absolute; left: 12px; right: 12px; bottom: 12px; z-index: 10;
    background: rgba(17, 15, 12, 0.9); border: 1px solid var(--border-strong);
    border-radius: 12px; padding: 10px 12px;
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px; justify-content: space-between;
  }

  .gl-controls {
    padding: 12px 14px; background: #12100d; border-top: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 10px;
  }
  .gl-ctrl-row {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;
  }
  .btn-group { display: flex; flex-wrap: wrap; gap: 5px; }
  .sliders-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px;
    padding-top: 8px; border-top: 1px solid var(--border);
  }
  .sl-item { display: flex; flex-direction: column; gap: 4px; }
  .sl-item label {
    display: flex; justify-content: space-between; font-size: 0.72rem; color: var(--muted);
  }
  .sl-item label span:last-child { color: var(--text-2); font-family: var(--font-mono); }
  .sl-item input[type="range"] { width: 100%; accent-color: var(--direct); cursor: pointer; margin: 0; }

  /* ==================== METRICS STRIP ==================== */
  .metrics-grid {
    margin-top: 14px;
    display: grid; grid-template-columns: repeat(auto-fit, minmax(128px, 1fr)); gap: 8px;
  }
  .metric-box {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 10px; padding: 9px 11px;
  }
  .metric-box .ml { font-size: 0.67rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .metric-box .mv { font-size: 1rem; font-weight: 700; color: var(--text); margin-top: 2px; font-family: var(--font-mono); }
  .metric-box .mv.hi { color: var(--ok); }
  .metric-box .mv.accent { color: var(--direct); }

  /* ==================== VERDICT, TRANSECTS & EPIGRAPHY ==================== */
  .info-stack { margin-top: 14px; display: flex; flex-direction: column; gap: 14px; }
  .verdict-box {
    background: var(--surface); border: 1px solid var(--border);
    border-left: 3px solid var(--direct); border-radius: 10px; padding: 13px 15px;
    overflow-wrap: anywhere;
  }
  .verdict-box.indirect { border-left-color: var(--indirect); }
  .verdict-box.scribe { border-left-color: var(--scribe); }
  .verdict-box.bench { border-left-color: var(--bench); }
  .verdict-label {
    font-size: 0.74rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em;
    color: var(--direct);
  }
  .verdict-box.indirect .verdict-label { color: var(--indirect); }
  .verdict-box.scribe .verdict-label { color: var(--scribe); }
  .verdict-box.bench .verdict-label { color: var(--bench); }
  .verdict-box p { margin: 5px 0 0; font-size: 0.89rem; color: var(--text-2); line-height: 1.55; }

  .caveat-box {
    background: rgba(224, 156, 70, 0.08); border: 1px solid rgba(224, 156, 70, 0.25);
    border-radius: 10px; padding: 10px 13px; font-size: 0.81rem; color: var(--text-2);
    overflow-wrap: anywhere;
  }
  .caveat-box strong { color: var(--warn); }

  .dual-grid {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px;
  }
  .frag-card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 11px; padding: 13px; min-width: 0; overflow: hidden;
  }
  .frag-head {
    display: flex; align-items: baseline; justify-content: space-between; gap: 8px;
    padding-bottom: 8px; margin-bottom: 9px; border-bottom: 1px solid var(--border);
  }
  .frag-head h3 { margin: 0; font-size: 0.88rem; color: var(--text); }
  .frag-head span { font-size: 0.74rem; color: var(--muted); font-family: var(--font-mono); }
  .frag-tr { font-size: 0.84rem; color: var(--text-2); line-height: 1.5; margin-bottom: 10px; overflow-wrap: anywhere; }
  .tr-line-list { display: flex; flex-direction: column; gap: 6px; margin-bottom: 10px; }
  .tr-line {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 10px;
  }
  .tr-line-top { display: flex; flex-wrap: wrap; gap: 6px; align-items: baseline; }
  .tr-ln { font-size: 0.7rem; color: var(--muted); font-weight: 700; }
  .tr-atf { font-size: 0.76rem; color: var(--text); font-weight: 600; overflow-wrap: anywhere; }
  .tr-en { font-size: 0.8rem; color: var(--text-2); margin-top: 3px; overflow-wrap: anywhere; }
  .hl-term { background: rgba(217, 169, 78, 0.25); color: #ffe4ad; padding: 0 3px; border-radius: 3px; }

  .atf-pre {
    margin: 0; background: #0c0b09; border: 1px solid var(--border); border-radius: 8px;
    padding: 10px; font-family: var(--font-mono); font-size: 0.73rem; line-height: 1.5;
    color: #d8d1c2; max-height: 290px; overflow: auto;
    white-space: pre-wrap; overflow-wrap: anywhere;
  }

  .transect-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 11px; padding: 12px;
  }
  .transect-head {
    display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;
    font-size: 0.76rem; font-weight: 600; color: var(--text-2);
  }
  .transect-head span:last-child { color: var(--muted); font-family: var(--font-mono); font-size: 0.72rem; }

  /* ==================== GALLERY GRID VIEW ==================== */
  .gallery-wrap { max-width: 1380px; margin: 0 auto; padding: 18px 20px 56px; }
  .gallery-bar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    margin-bottom: 16px; padding: 12px 14px;
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  }
  .gallery-grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 14px;
  }
  .g-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 12px; display: flex; flex-direction: column; justify-content: space-between; gap: 10px;
    transition: border-color .15s, transform .15s; cursor: pointer;
  }
  .g-card:hover { border-color: var(--border-strong); transform: translateY(-2px); }
  .g-card.dec-keep-card { border-color: rgba(88, 182, 123, 0.55); }
  .g-card.dec-maybe-card { border-color: rgba(224, 156, 70, 0.55); }
  .g-card.dec-dismiss-card { opacity: 0.7; border-color: rgba(209, 100, 90, 0.45); }
  .g-img-box {
    height: 155px; border-radius: 8px; background: #0b0a09; border: 1px solid var(--border);
    overflow: hidden; display: flex; align-items: center; justify-content: center; gap: 6px; padding: 6px;
  }
  .g-img-box img { max-height: 100%; max-width: 100%; object-fit: contain; border-radius: 4px; }
  .g-img-box.dual img { width: 48%; height: 100%; object-fit: contain; }
  .g-title { font-size: 0.9rem; font-weight: 700; color: var(--text); margin-top: 4px; }
  .g-desc { font-size: 0.77rem; color: var(--muted); margin-top: 2px; line-height: 1.4; }
  .g-actions { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }

  /* ==================== BENCHMARKS VIEW ==================== */
  .bench-wrap { max-width: 1120px; margin: 0 auto; padding: 20px 20px 56px; display: flex; flex-direction: column; gap: 18px; }
  .bench-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 18px 20px; display: flex; flex-direction: column; gap: 14px;
  }
  .bench-card h2 { margin: 0; font-size: 1.08rem; }
  .bench-card p { margin: 0; font-size: 0.86rem; color: var(--muted); line-height: 1.55; }
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }
  .kpi {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px; padding: 11px 13px;
  }
  .kpi .kl { font-size: 0.69rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .kpi .kv { font-size: 1.25rem; font-weight: 750; color: var(--direct); margin-top: 3px; font-family: var(--font-mono); }
  .kpi.v9 .kv { color: var(--indirect); }

  .abl-table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
  .abl-table th, .abl-table td { padding: 9px 10px; text-align: left; border-bottom: 1px solid var(--border); }
  .abl-table th { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .abl-table tr.best td { background: var(--indirect-soft); color: #fbf4e4; font-weight: 700; }
  .bar-bg { height: 7px; border-radius: 99px; background: var(--surface-3); overflow: hidden; min-width: 85px; }
  .bar-fg { height: 100%; border-radius: 99px; background: var(--indirect); }

  .cluster-item {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 9px;
    padding: 10px 12px; font-size: 0.8rem; color: var(--text-2); overflow-wrap: anywhere;
  }

  /* ==================== MODALS (LIGHTBOX & CURATOR PACKET) ==================== */
  .modal-backdrop {
    position: fixed; inset: 0; z-index: 100;
    background: rgba(7, 6, 5, 0.9); backdrop-filter: blur(6px);
    display: flex; align-items: center; justify-content: center; padding: 18px;
  }
  .lightbox-inner {
    position: relative; max-width: 96vw; max-height: 92vh; overflow: auto;
    display: flex; flex-direction: column; align-items: center; gap: 10px;
  }
  .lightbox-bar {
    position: sticky; top: 0; z-index: 2;
    display: flex; align-items: center; gap: 8px;
    background: rgba(20, 18, 15, 0.92); border: 1px solid var(--border-strong);
    padding: 6px 10px; border-radius: 10px;
  }
  .lightbox-img {
    max-width: 92vw; max-height: 82vh; border-radius: 8px; cursor: zoom-in;
    transition: width .15s;
  }
  .lightbox-img.zoomed { max-width: none; max-height: none; width: 175%; cursor: zoom-out; }

  .curator-dialog {
    width: min(760px, 100%); max-height: 90vh;
    background: var(--surface); border: 1px solid var(--border-strong);
    border-radius: 14px; padding: 18px; display: flex; flex-direction: column; gap: 12px;
  }
  .curator-dialog textarea {
    width: 100%; height: 340px; resize: vertical;
    background: #0c0b09; color: var(--text-2);
    border: 1px solid var(--border-strong); border-radius: 9px;
    padding: 12px; font-family: var(--font-mono); font-size: 0.76rem; line-height: 1.5;
  }

  /* ==================== MOBILE & TABLET RESPONSIVENESS ==================== */
  .drawer-scrim {
    display: none; position: fixed; inset: 0; z-index: 48;
    background: rgba(0, 0, 0, 0.65); backdrop-filter: blur(2px);
  }
  @media (max-width: 960px) {
    .shell { grid-template-columns: minmax(0, 1fr); }
    .topbar { height: auto; flex-wrap: wrap; padding: 8px 12px; gap: 8px; }
    .brand-wrap { flex: 1 1 auto; }
    .drawer-toggle { display: inline-flex; flex: 0 0 auto; }
    .brand-text p { display: none; }
    .nav-seg { order: 3; width: 100%; display: grid; grid-template-columns: repeat(3, 1fr); }
    .nav-btn { text-align: center; }
    .sidebar {
      position: fixed; left: 0; top: 0; bottom: 0; z-index: 50;
      width: min(360px, 88vw); height: 100vh;
      transform: translateX(-105%); transition: transform .22s ease;
      box-shadow: 12px 0 36px rgba(0,0,0,0.65);
    }
    .sidebar.open { transform: translateX(0); }
    .drawer-scrim.open { display: block; }
    .sb-mobile-top { display: flex; }
    .main-pane { padding: 14px 14px 48px; }
    .gl-wrap { height: 340px; }
  }
  @media (max-width: 720px) {
    .topbar { padding: 8px 10px; gap: 6px; }
    .brand-mark, .kept-chip, .triage-hint { display: none; }
    .brand-text h1 { font-size: 0.88rem; }
    .nav-btn { padding: 6px 6px; font-size: 0.76rem; }
    .dual-grid, .split-photos { grid-template-columns: minmax(0, 1fr); }
    .triage-box { align-items: flex-start; width: 100%; }
    .ph-title { font-size: 1.15rem; }
  }
</style>
</head>
<body>

<header class="topbar">
  <div class="brand-wrap">
    <button class="drawer-toggle" id="btn-open-drawer" onclick="toggleDrawer(true)">&#9776; Pairs (<span id="mob-cnt">22</span>)</button>
    <div class="brand-mark" aria-hidden="true">&#x12000;</div>
    <div class="brand-text">
      <h1>Nineveh Cuneiform Workbench</h1>
      <p>Direct Touching Joins (+) &middot; Indirect Same-Tablet (+) &middot; Same-Scribe (~)</p>
    </div>
  </div>

  <nav class="nav-seg" aria-label="Primary view">
    <button class="nav-btn active" id="nav-workbench" onclick="setPage('workbench')">Inspector</button>
    <button class="nav-btn" id="nav-gallery" onclick="setPage('gallery')">All 22 Grid</button>
    <button class="nav-btn" id="nav-bench" onclick="setPage('bench')">Benchmarks</button>
  </nav>

  <div class="top-actions">
    <span class="kept-chip" id="kept-chip">0 Kept</span>
    <button class="btn btn-primary" onclick="openCuratorModal()">Curator Export</button>
  </div>
</header>

<div class="drawer-scrim" id="drawer-scrim" onclick="toggleDrawer(false)"></div>

<!-- ==================== PAGE 1: MASTER-DETAIL INSPECTOR ==================== -->
<div class="shell" id="page-workbench">
  <aside class="sidebar" id="sidebar" aria-label="Fragment pair catalogue">
    <div class="sb-head">
      <div class="sb-mobile-top">
        <strong>Select Fragment Pair</strong>
        <button class="btn" onclick="toggleDrawer(false)">Close &#10005;</button>
      </div>

      <div class="mode-tabs" role="tablist">
        <button class="m-tab active" data-mode="all" onclick="setMode('all')">All<span class="mc" id="mc-all">22</span></button>
        <button class="m-tab" data-mode="direct" onclick="setMode('direct')">Direct +<span class="mc" id="mc-direct">10</span></button>
        <button class="m-tab" data-mode="indirect" onclick="setMode('indirect')">Indirect (+)<span class="mc" id="mc-indirect">6</span></button>
        <button class="m-tab" data-mode="scribe" onclick="setMode('scribe')">Scribe (~)<span class="mc" id="mc-scribe">6</span></button>
      </div>

      <div class="search-box">
        <span class="search-ico">&#128269;</span>
        <input id="sb-search" type="search" placeholder="Filter K.3903, Thebes, EAE, scribe... (/)" oninput="onSearchInput(this.value)">
        <button class="search-clr hidden" id="sb-clr" onclick="clearSearch()" title="Clear search">&times;</button>
      </div>

      <div class="sb-filters">
        <div class="mini-pills">
          <button class="mpill active" id="flt-all" onclick="setSubFilter('all')">All</button>
          <button class="mpill" id="flt-new" onclick="setSubFilter('new')">New</button>
          <button class="mpill" id="flt-3d" onclick="setSubFilter('3d')">3D</button>
          <button class="mpill" id="flt-keep" onclick="setSubFilter('keep')">Kept</button>
        </div>
        <select class="sort-sel" id="sb-sort" onchange="setSort(this.value)" aria-label="Sort pairs">
          <option value="featured">Featured</option>
          <option value="score">Score &darr;</option>
          <option value="id">Museum No.</option>
        </select>
      </div>
    </div>

    <div class="pair-list" id="pair-list" role="listbox" aria-label="Verified fragment pairs"></div>

    <div class="sb-foot">
      <button class="btn" onclick="stepPair(-1)" title="Previous pair (Up / [)">&larr; Prev</button>
      <span class="mono" id="list-pos">1 / 22</span>
      <button class="btn" onclick="stepPair(1)" title="Next pair (Down / ])">Next &rarr;</button>
    </div>
  </aside>

  <main class="main-pane" id="detail-main">
    <div class="pair-header" id="pair-header"></div>

    <section class="stage-card" id="stage-card">
      <div class="stage-toolbar">
        <div class="stage-tabs" id="stage-tabs"></div>
        <div class="stage-tip" id="stage-tip"></div>
      </div>

      <!-- 2D Plate Panel -->
      <div class="plate-stage hidden" id="panel-plate" onclick="openLightbox()">
        <img id="plate-img" src="" alt="Forensic comparison plate">
      </div>

      <!-- Split Photos Panel (Direct joins) -->
      <div class="split-photos hidden" id="panel-split"></div>

      <!-- 3D WebGL Panel -->
      <div class="hidden" id="panel-3d">
        <div class="gl-wrap" id="gl-viewport">
          <canvas id="gl-canvas"></canvas>
          <canvas id="overlay-canvas"></canvas>

          <div class="fs-topbar hidden" id="fs-topbar">
            <span class="mono" id="fs-title" style="font-size:0.84rem;font-weight:700;"></span>
            <button class="btn" onclick="toggleFullscreen3D(false)">Exit Fullscreen (Esc)</button>
          </div>

          <div class="gl-hud" id="inline-hud">
            <span class="hud-pill mono" id="hud-dims-a"></span>
            <span class="hud-pill mono" id="hud-dims-b"></span>
            <span class="hud-pill mono" id="hud-seam"></span>
          </div>

          <div class="ruler-hud hidden" id="ruler-hud">Tap 2 points on clay to measure mm</div>

          <div class="gl-zoom-stack" id="zoom-stack">
            <button class="gl-zbtn" onclick="zoomCam(0.82)" title="Zoom in">+</button>
            <button class="gl-zbtn" onclick="zoomCam(1.22)" title="Zoom out">&minus;</button>
          </div>

          <div class="fs-dock hidden" id="fs-dock">
            <div class="btn-group">
              <button class="btn" onclick="setCameraPreset('iso')">Iso</button>
              <button class="btn" onclick="setCameraPreset('obv')">Obverse</button>
              <button class="btn" onclick="setCameraPreset('rev')">Reverse</button>
              <button class="btn" onclick="setCameraPreset('edge')">Edge</button>
            </div>
            <div style="display:flex;gap:12px;align-items:center;font-size:0.74rem;">
              <label>Tilt <span class="mono" id="fs-val-tilt">25&deg;</span> <input id="fs-ctrl-tilt" type="range" min="-180" max="180" value="25" oninput="updateOrbitSliders('fs')" style="width:100px;vertical-align:middle;"></label>
              <label>Yaw <span class="mono" id="fs-val-spin">-20&deg;</span> <input id="fs-ctrl-spin" type="range" min="-180" max="180" value="-20" oninput="updateOrbitSliders('fs')" style="width:100px;vertical-align:middle;"></label>
            </div>
          </div>
        </div>

        <div class="gl-controls">
          <div class="gl-ctrl-row">
            <div class="btn-group">
              <button class="btn" onclick="setCameraPreset('iso')">Iso</button>
              <button class="btn" onclick="setCameraPreset('obv')">Obverse</button>
              <button class="btn" onclick="setCameraPreset('rev')">Reverse</button>
              <button class="btn" onclick="setCameraPreset('edge')">Edge</button>
              <button class="btn" onclick="resetNudge()">Reset</button>
            </div>
            <div class="btn-group">
              <button class="btn btn-active" id="btn-seam" onclick="toggleFlag('seam')">Seam</button>
              <button class="btn" id="btn-xray" onclick="toggleFlag('xray')">X-Ray</button>
              <button class="btn" id="btn-ruler" onclick="toggleRuler()">Ruler</button>
              <button class="btn" id="btn-spin" onclick="toggleFlag('spin')">Spin</button>
              <button class="btn btn-primary" onclick="toggleFullscreen3D(true)">Fullscreen 3D</button>
            </div>
          </div>
          <div class="sliders-grid">
            <div class="sl-item">
              <label><span>Explode Seam</span><span id="val-explode">0.0 mm</span></label>
              <input id="ctrl-explode" type="range" min="0" max="35" step="0.5" value="0" oninput="updateControls()">
            </div>
            <div class="sl-item">
              <label><span>Raking Light</span><span id="val-light">42&deg;</span></label>
              <input id="ctrl-light" type="range" min="0" max="360" step="2" value="42" oninput="updateControls()">
            </div>
            <div class="sl-item">
              <label><span>Tilt</span><span id="val-tilt">25&deg;</span></label>
              <input id="ctrl-tilt" type="range" min="-180" max="180" step="1" value="25" oninput="updateOrbitSliders('inline')">
            </div>
            <div class="sl-item">
              <label><span>Yaw</span><span id="val-spin-ang">-20&deg;</span></label>
              <input id="ctrl-spin-ang" type="range" min="-180" max="180" step="1" value="-20" oninput="updateOrbitSliders('inline')">
            </div>
            <div class="sl-item">
              <label><span>Micro-Nudge X / Y</span><span id="val-nudge">0.0, 0.0 mm</span></label>
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
                <input id="ctrl-nx" type="range" min="-8" max="8" step="0.2" value="0" oninput="updateControls()" title="Nudge X (mm)">
                <input id="ctrl-ny" type="range" min="-8" max="8" step="0.2" value="0" oninput="updateControls()" title="Nudge Y (mm)">
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <div class="metrics-grid" id="metrics-grid"></div>
    <div class="info-stack" id="info-stack"></div>
  </main>
</div>

<!-- ==================== PAGE 2: VISUAL GALLERY GRID ==================== -->
<div class="gallery-wrap hidden" id="page-gallery">
  <div class="gallery-bar">
    <div class="btn-group" id="gal-modes">
      <button class="btn btn-active" data-gmode="all" onclick="setGalleryMode('all')">All (22)</button>
      <button class="btn" data-gmode="direct" onclick="setGalleryMode('direct')">Direct Touching + (10)</button>
      <button class="btn" data-gmode="indirect" onclick="setGalleryMode('indirect')">Indirect Same-Tablet (+) (6)</button>
      <button class="btn" data-gmode="scribe" onclick="setGalleryMode('scribe')">Same-Scribe (~) (6)</button>
    </div>
    <div class="search-box" style="width:min(320px, 100%);">
      <span class="search-ico">&#128269;</span>
      <input id="gal-search" type="search" placeholder="Search all 22 pairs..." oninput="renderGallery()">
    </div>
  </div>
  <div class="gallery-grid" id="gallery-grid"></div>
</div>

<!-- ==================== PAGE 3: BENCHMARKS & PIPELINE ==================== -->
<div class="bench-wrap hidden" id="page-bench"></div>

<!-- ==================== LIGHTBOX MODAL ==================== -->
<div class="modal-backdrop hidden" id="lightbox-modal" onclick="if(event.target===this) closeLightbox()">
  <div class="lightbox-inner">
    <div class="lightbox-bar">
      <span class="mono" id="lb-caption" style="font-size:0.78rem;color:var(--text-2);margin-right:6px;"></span>
      <button class="btn" id="lb-zoom-btn" onclick="toggleLightboxZoom()">Zoom 175%</button>
      <button class="btn" onclick="closeLightbox()">Close (Esc)</button>
    </div>
    <img id="lb-img" class="lightbox-img" src="" alt="High-resolution plate" onclick="toggleLightboxZoom()">
  </div>
</div>

<!-- ==================== CURATOR EXPORT MODAL ==================== -->
<div class="modal-backdrop hidden" id="curator-modal" onclick="if(event.target===this) closeCuratorModal()">
  <div class="curator-dialog">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;">
      <div>
        <strong style="font-size:1rem;">Combined eBL / British Museum Curatorial Packet</strong>
        <div style="font-size:0.76rem;color:var(--muted);margin-top:2px;">Includes your Kept Direct (+) and Indirect (+) / Same-Scribe (~) pairs (or all curated discoveries if none marked yet).</div>
      </div>
      <button class="btn" onclick="closeCuratorModal()">Close &#10005;</button>
    </div>
    <textarea id="curator-text" readonly></textarea>
    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px;">
      <div class="btn-group">
        <button class="btn btn-primary" onclick="copyCuratorPacket()">Copy Email Text</button>
        <button class="btn" onclick="exportLedgerJSON()">Download Ledger JSON</button>
      </div>
      <button class="btn btn-danger" onclick="resetLedger()">Reset All Triage Marks</button>
    </div>
  </div>
</div>

<script>
const WORKBENCH = __WORKBENCH_JSON__;

// ==================== STATE ====================
const STORAGE_KEY = 'nineveh_unified_ledger_v1';
let ledger = {};
try { ledger = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}') || {}; } catch (_) {}
function saveLedger() { try { localStorage.setItem(STORAGE_KEY, JSON.stringify(ledger)); } catch (_) {} }

let activePage = 'workbench';     // 'workbench' | 'gallery' | 'bench'
let activeMode = 'all';           // 'all' | 'direct' | 'indirect' | 'scribe'
let subFilter = 'all';            // 'all' | 'new' | '3d' | 'keep'
let sortBy = 'featured';          // 'featured' | 'score' | 'id'
let searchQuery = '';
let galleryMode = 'all';
let activeId = WORKBENCH.items[0].id;
let activeStageView = WORKBENCH.items[0].default_view; // '3d' | 'split' | 'obv' | 'loupe' | 'rev'

function esc(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function eblUrl(id) { return 'https://www.ebl.lmu.de/library/' + encodeURIComponent(id); }
function cdliUrl(p) { return p ? 'https://cdli.earth/artifacts/' + encodeURIComponent(p.replace(/^P0*/, '')) : ''; }
function kindMeta(kind) {
  if (kind === 'direct') return { label: 'Direct Touching Join (+)', short: 'Direct +', cls: 'direct' };
  if (kind === 'indirect') return { label: 'Indirect Same-Tablet (+)', short: 'Indirect (+)', cls: 'indirect' };
  if (kind === 'scribe') return { label: 'Same-Scribe Edition (~)', short: 'Scribe (~)', cls: 'scribe' };
  return { label: 'Calibration Benchmark', short: 'Benchmark', cls: 'bench' };
}
function thumbForItem(it) {
  if (it.direct?.wall?.thumb_a) return it.direct.wall.thumb_a;
  if (it.indirect?.img_obv) return it.indirect.img_obv;
  return '';
}

// ==================== FILTERING & SORTING ====================
function matchesMode(it, mode) {
  if (mode === 'all') return true;
  if (mode === 'direct') return it.kind === 'direct' || it.kind === 'bench';
  return it.kind === mode;
}

function getFilteredItems() {
  const q = searchQuery.trim().toLowerCase();
  let list = WORKBENCH.items.filter(it => {
    if (!matchesMode(it, activeMode)) return false;
    if (subFilter === 'new' && !it.is_new) return false;
    if (subFilter === '3d' && !it.has_3d) return false;
    if (subFilter === 'keep' && ledger[it.id]?.decision !== 'keep') return false;
    if (q && !it.search_text.includes(q)) return false;
    return true;
  });
  if (sortBy === 'score') list = [...list].sort((a, b) => b.score - a.score);
  else if (sortBy === 'id') list = [...list].sort((a, b) => a.a.localeCompare(b.a, undefined, { numeric: true }));
  return list;
}

function updateCounts() {
  const all = WORKBENCH.items;
  const kept = all.filter(it => ledger[it.id]?.decision === 'keep').length;
  document.getElementById('kept-chip').textContent = `${kept} Kept`;
  document.getElementById('mc-all').textContent = all.length;
  document.getElementById('mc-direct').textContent = all.filter(it => matchesMode(it, 'direct')).length;
  document.getElementById('mc-indirect').textContent = all.filter(it => it.kind === 'indirect').length;
  document.getElementById('mc-scribe').textContent = all.filter(it => it.kind === 'scribe').length;
  document.getElementById('mob-cnt').textContent = all.length;
}

// ==================== NAVIGATION ====================
function setPage(page) {
  activePage = page;
  ['workbench', 'gallery', 'bench'].forEach(p => {
    document.getElementById('page-' + p).classList.toggle('hidden', p !== page);
    document.getElementById('nav-' + p).classList.toggle('active', p === page);
  });
  if (page === 'gallery') renderGallery();
  if (page === 'bench') renderBenchmarks();
  if (page === 'workbench' && activeStageView === '3d') {
    setTimeout(() => { resizeGL(); drawScene(); }, 30);
  }
}

function toggleDrawer(open) {
  document.getElementById('sidebar').classList.toggle('open', !!open);
  document.getElementById('drawer-scrim').classList.toggle('open', !!open);
}

function setMode(mode) {
  activeMode = mode;
  document.querySelectorAll('.m-tab').forEach(el => el.classList.toggle('active', el.dataset.mode === mode));
  const list = getFilteredItems();
  if (list.length && !list.some(x => x.id === activeId)) selectPair(list[0].id, false);
  else renderSidebarList();
}

function setSubFilter(f) {
  subFilter = f;
  ['all', 'new', '3d', 'keep'].forEach(k => document.getElementById('flt-' + k).classList.toggle('active', k === f));
  const list = getFilteredItems();
  if (list.length && !list.some(x => x.id === activeId)) selectPair(list[0].id, false);
  else renderSidebarList();
}

function setSort(val) {
  sortBy = val;
  renderSidebarList();
}

function onSearchInput(val) {
  searchQuery = val;
  document.getElementById('sb-clr').classList.toggle('hidden', !val);
  const list = getFilteredItems();
  if (list.length && !list.some(x => x.id === activeId)) selectPair(list[0].id, false);
  else renderSidebarList();
}

function clearSearch() {
  const inp = document.getElementById('sb-search');
  inp.value = '';
  onSearchInput('');
  inp.focus();
}

function stepPair(delta) {
  const list = getFilteredItems();
  if (!list.length) return;
  const idx = list.findIndex(x => x.id === activeId);
  const next = list[((idx < 0 ? 0 : idx) + delta + list.length) % list.length];
  selectPair(next.id, false);
}

function renderSidebarList() {
  const list = getFilteredItems();
  const el = document.getElementById('pair-list');
  const posEl = document.getElementById('list-pos');
  const idx = list.findIndex(x => x.id === activeId);
  posEl.textContent = list.length ? `${idx >= 0 ? idx + 1 : 0} / ${list.length}` : '0 / 0';

  if (!list.length) {
    el.innerHTML = `<div style="padding:28px 14px;text-align:center;color:var(--muted);font-size:0.82rem;">No fragment pairs match this filter.<br><button class="btn" style="margin-top:10px;" onclick="setMode('all');setSubFilter('all');clearSearch();">Show All 22</button></div>`;
    return;
  }

  const groupHeaders = (activeMode === 'all' && sortBy === 'featured' && !searchQuery.trim() && subFilter === 'all');
  const groupLabels = {
    direct: 'Direct Physical Joins (+)',
    indirect: 'Indirect Same-Tablet (+)',
    scribe: 'Same-Scribe Editions (~)',
    bench: 'Calibration Control',
  };
  let lastGroup = null;
  let html = '';

  list.forEach(it => {
    if (groupHeaders && it.kind !== lastGroup) {
      lastGroup = it.kind;
      const gCnt = list.filter(x => x.kind === it.kind).length;
      html += `<div class="pair-group-hdr"><span>${groupLabels[it.kind]}</span><span class="mono">${gCnt}</span></div>`;
    }
    const dec = ledger[it.id]?.decision;
    const decDot = dec ? `<span class="dec-dot dec-${dec}" title="${dec}"></span>` : '';
    const thumb = thumbForItem(it);
    const caps = [];
    if (it.has_3d) caps.push('<span class="cap">3D</span>');
    if (it.has_plates) caps.push('<span class="cap">1:1</span>');
    html += `
      <button class="pair-row k-${it.kind} ${it.id === activeId ? 'active' : ''}" data-id="${esc(it.id)}" role="option" aria-selected="${it.id === activeId}" onclick="selectPair('${esc(it.id)}', true)">
        <div class="row-thumb">${thumb ? `<img src="${thumb}" alt="" loading="lazy">` : esc(it.sym)}</div>
        <div class="row-main">
          <div class="row-top">
            <div class="row-id-wrap">
              <span class="row-id mono">${esc(it.id)}</span>
              ${it.is_new ? '<span class="tag-new">NEW</span>' : ''}
            </div>
            <span class="row-score mono">${Math.round(it.score * 100)}%</span>
          </div>
          <div class="row-nums">${esc(it.a)} <span class="sym">${esc(it.sym)}</span> ${esc(it.b)}</div>
          <div class="row-sub">
            <span class="row-title">${esc(it.title)}</span>
            <span class="cap-dots">${caps.join('')}${decDot}</span>
          </div>
        </div>
      </button>`;
  });
  el.innerHTML = html;

  const activeBtn = el.querySelector('.pair-row.active');
  if (activeBtn) activeBtn.scrollIntoView({ block: 'nearest' });
}

// ==================== DETAIL VIEW ====================
function availableViews(it) {
  const views = [];
  if (it.has_plates) {
    views.push({ id: 'obv', label: '1:1 Obverse (10mm gap)', tip: 'Click plate for full-resolution zoom' });
    views.push({ id: 'loupe', label: '4× Scribe & Clay Loupe', tip: 'Top-matching 6 px/mm interior scribe-hand patches' });
    if (it.indirect?.img_rev) {
      views.push({ id: 'rev', label: '1:1 Reverse [BM flipV]', tip: 'Bottom-over-top British Museum flipV orientation' });
    }
  }
  if (it.has_3d) {
    views.push({ id: '3d', label: '3D Interactive Seam', tip: 'Drag to orbit · Scroll/pinch to zoom · Shift+Drag to pan' });
  }
  if (it.direct?.wall && !it.has_plates) {
    views.push({ id: 'split', label: 'Split Photos', tip: 'Click either photograph for full-resolution zoom' });
  }
  return views;
}

function selectPair(id, closeDrawer = false) {
  const it = WORKBENCH.items.find(x => x.id === id);
  if (!it) return;
  activeId = id;
  if (closeDrawer) toggleDrawer(false);
  const views = availableViews(it);
  if (!views.some(v => v.id === activeStageView)) {
    activeStageView = it.default_view;
    if (!views.some(v => v.id === activeStageView)) activeStageView = views[0].id;
  }
  renderSidebarList();
  renderDetail();
}

function setStageView(viewId) {
  activeStageView = viewId;
  renderStage();
}

function setDecision(id, decision) {
  if (!ledger[id]) ledger[id] = {};
  if (ledger[id].decision === decision) delete ledger[id].decision; // toggle off on second click
  else ledger[id].decision = decision;
  saveLedger();
  updateCounts();
  renderSidebarList();
  renderHeaderOnly();
  if (activePage === 'gallery') renderGallery();
}

function renderHeaderOnly() {
  const it = WORKBENCH.items.find(x => x.id === activeId);
  if (!it) return;
  const km = kindMeta(it.kind);
  const dec = ledger[it.id]?.decision;
  const linkA = `<a href="${eblUrl(it.a)}" target="_blank" rel="noopener">eBL ${esc(it.a)} &#8599;</a>` +
                (it.cdli_a ? `<a href="${cdliUrl(it.cdli_a)}" target="_blank" rel="noopener">CDLI ${esc(it.cdli_a)} &#8599;</a>` : '');
  const linkB = `<a href="${eblUrl(it.b)}" target="_blank" rel="noopener">eBL ${esc(it.b)} &#8599;</a>` +
                (it.cdli_b ? `<a href="${cdliUrl(it.cdli_b)}" target="_blank" rel="noopener">CDLI ${esc(it.cdli_b)} &#8599;</a>` : '');

  document.getElementById('pair-header').innerHTML = `
    <div class="ph-left">
      <div class="ph-kicker">
        <span class="kind-pill ${km.cls}">${km.label}</span>
        <span class="kind-pill mono">${esc(it.id)}</span>
        ${it.is_new ? '<span class="tag-new" style="font-size:0.7rem;padding:2px 7px;">NEW DISCOVERY</span>' : ''}
        <span class="kind-pill">${esc(it.wave_label)}</span>
        ${it.has_3d && it.has_plates ? '<span class="kind-pill" style="color:var(--ok);">3D + v9 1:1 Plates</span>' : ''}
      </div>
      <h2 class="ph-title">${esc(it.a)} <span style="color:var(--${km.cls})">${esc(it.sym)}</span> ${esc(it.b)}</h2>
      <div class="ph-sub">${esc(it.title)}${it.subtitle ? ' &middot; <span style="color:var(--muted)">' + esc(it.subtitle) + '</span>' : ''}</div>
      <div class="ph-links">${linkA}${linkB}</div>
    </div>
    <div class="triage-box">
      <div class="triage-btns">
        <button class="btn ${dec === 'keep' ? 'btn-ok' : ''}" onclick="setDecision('${esc(it.id)}','keep')">&#10003; Keep</button>
        <button class="btn ${dec === 'maybe' ? 'btn-warn' : ''}" onclick="setDecision('${esc(it.id)}','maybe')">? Maybe</button>
        <button class="btn ${dec === 'dismiss' ? 'btn-danger' : ''}" onclick="setDecision('${esc(it.id)}','dismiss')">&#10005; Dismiss</button>
      </div>
      <div class="triage-hint">Keys: <strong>A</strong> Keep &middot; <strong>S</strong> Maybe &middot; <strong>D</strong> Dismiss &middot; <strong>&uarr;/&darr;</strong> Next Pair</div>
    </div>`;
}

function renderStage() {
  const it = WORKBENCH.items.find(x => x.id === activeId);
  if (!it) return;
  const views = availableViews(it);
  const curV = views.find(v => v.id === activeStageView) || views[0];
  activeStageView = curV.id;

  document.getElementById('stage-tabs').innerHTML = views.map((v, i) => `
    <button class="st-btn ${v.id === activeStageView ? 'active' : ''}" onclick="setStageView('${v.id}')">
      <span class="kbd">${i + 1}</span> ${v.label}
    </button>`).join('');
  document.getElementById('stage-tip').textContent = curV.tip;

  const pPlate = document.getElementById('panel-plate');
  const pSplit = document.getElementById('panel-split');
  const p3d = document.getElementById('panel-3d');

  pPlate.classList.add('hidden');
  pSplit.classList.add('hidden');
  p3d.classList.add('hidden');

  if (activeStageView === '3d' && it.has_3d) {
    p3d.classList.remove('hidden');
    load3DMesh(it.direct.deep_3d);
  } else if (activeStageView === 'split' && it.direct?.wall) {
    pSplit.classList.remove('hidden');
    const w = it.direct.wall;
    pSplit.innerHTML = `
      <div class="split-photo-box">
        <img src="${w.thumb_a}" alt="${esc(it.a)}" onclick="openLightboxSrc('${w.thumb_a}', '${esc(it.a)} (${esc(it.cdli_a)})')">
        <div class="split-photo-cap">Fragment A: ${esc(it.a)} <span class="mono" style="color:var(--muted)">${esc(it.cdli_a)}</span></div>
      </div>
      <div class="split-photo-box">
        <img src="${w.thumb_b}" alt="${esc(it.b)}" onclick="openLightboxSrc('${w.thumb_b}', '${esc(it.b)} (${esc(it.cdli_b)})')">
        <div class="split-photo-cap">Fragment B: ${esc(it.b)} <span class="mono" style="color:var(--muted)">${esc(it.cdli_b)}</span></div>
      </div>`;
  } else if (it.has_plates) {
    pPlate.classList.remove('hidden');
    const ind = it.indirect;
    const src = activeStageView === 'loupe' ? ind.img_loupe : (activeStageView === 'rev' ? (ind.img_rev || ind.img_obv) : ind.img_obv);
    document.getElementById('plate-img').src = src;
  }
}

function highlightTerms(text, terms) {
  let out = esc(text || '');
  (terms || []).forEach(t => {
    if (!t) return;
    const re = new RegExp(t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'gi');
    out = out.replace(re, m => `<span class="hl-term">${m}</span>`);
  });
  return out;
}

function renderDetail() {
  const it = WORKBENCH.items.find(x => x.id === activeId);
  if (!it) return;
  renderHeaderOnly();
  renderStage();

  // Metrics strip (shows both Direct and Indirect metrics cleanly when available)
  const boxes = [];
  if (it.indirect) {
    const m = it.indirect.metrics;
    boxes.push(['v9.0 Posterior', (it.indirect.p_v9 * 100).toFixed(1) + '%', 'hi']);
    boxes.push(['Scribe Chamfer', m.obvCh.toFixed(3), '']);
    boxes.push(['Clay Hue Δab', m.dAB.toFixed(1), '']);
    boxes.push(['Lightness ΔL*', String(m.dL), '']);
    boxes.push(['Wedge Pitch', m.pitR.toFixed(2) + '×', '']);
    boxes.push(['Rev Hue Δab', m.revAB.toFixed(1), '']);
  }
  if (it.direct?.wall) {
    const w = it.direct.wall;
    const mesh = it.direct.deep_3d?.mesh;
    if (!it.indirect) boxes.push(['Direct Rank P', Math.round(w.rank_prob * 100) + '%', 'hi']);
    boxes.push(['Edge Geom', String(w.obv_score), 'accent']);
    boxes.push(['Clay ΔE', String(w.dE), '']);
    if (mesh) boxes.push(['Seam Contact', mesh.contact_mm + ' mm', '']);
    if (w.th_mae != null) boxes.push(['Thick Δ MAE', w.th_mae + ' mm', '']);
    if (w.phase_corr != null) boxes.push(['Row Phase r', (w.phase_corr >= 0 ? '+' : '') + w.phase_corr.toFixed(2), '']);
  }
  document.getElementById('metrics-grid').innerHTML = boxes.map(([l, v, cls]) => `
    <div class="metric-box"><div class="ml">${l}</div><div class="mv ${cls}">${v}</div></div>`).join('');

  // Narrative, transects, translations & ATF
  const parts = [];
  const verdictTitle = it.indirect ? it.indirect.verdict : (it.direct?.deep_3d?.tier || it.badge);
  const verdictBody = it.indirect ? it.indirect.summary : (it.direct?.deep_3d?.verdict || it.direct?.wall?.ai_note || '');
  parts.push(`
    <div class="verdict-box ${it.kind}">
      <div class="verdict-label">${esc(verdictTitle)}</div>
      <p>${esc(verdictBody)}</p>
    </div>`);

  if (it.indirect?.caveat) {
    parts.push(`<div class="caveat-box"><strong>Curatorial Note:</strong> ${esc(it.indirect.caveat)}</div>`);
  }

  // Direct Transect SVGs if available
  if (it.direct?.deep_3d?.transects) {
    parts.push(`
      <div class="dual-grid">
        <div class="transect-card">
          <div class="transect-head"><span>Thickness Profile Across Seam</span><span id="chart-th-meta"></span></div>
          <svg id="svg-thickness" viewBox="0 0 360 100" style="width:100%;height:88px;display:block;"></svg>
        </div>
        <div class="transect-card">
          <div class="transect-head"><span>Row-Phase Alignment Grid</span><span id="chart-ph-meta"></span></div>
          <svg id="svg-phase" viewBox="0 0 360 100" style="width:100%;height:88px;display:block;"></svg>
        </div>
      </div>`);
  }

  // Side-by-side Epigraphy & Translations
  const d3 = it.direct?.deep_3d;
  const ind = it.indirect;
  const renderDirectRows = (rows, hl) => (rows || []).map(r => `
    <div class="tr-line">
      <div class="tr-line-top">
        <span class="tr-ln mono">${esc(r.ln)}</span>
        <span class="tr-atf mono">${highlightTerms(r.atf, hl)}</span>
      </div>
      <div class="tr-en">${highlightTerms(r.en, hl)}</div>
    </div>`).join('');

  parts.push(`
    <div class="dual-grid">
      <div class="frag-card">
        <div class="frag-head"><h3>Fragment A: ${esc(it.a)}</h3><span>${esc(it.cdli_a || 'eBL')}</span></div>
        ${ind?.trans_a ? `<div class="frag-tr">${esc(ind.trans_a)}</div>` : ''}
        ${d3?.trans_a?.length ? `<div class="tr-line-list">${renderDirectRows(d3.trans_a, d3.highlights)}</div>` : ''}
        ${ind?.atf_a ? `<pre class="atf-pre">${esc(ind.atf_a)}</pre>` : ''}
      </div>
      <div class="frag-card">
        <div class="frag-head"><h3>Fragment B: ${esc(it.b)}</h3><span>${esc(it.cdli_b || 'eBL')}</span></div>
        ${ind?.trans_b ? `<div class="frag-tr">${esc(ind.trans_b)}</div>` : ''}
        ${d3?.trans_b?.length ? `<div class="tr-line-list">${renderDirectRows(d3.trans_b, d3.highlights)}</div>` : ''}
        ${ind?.atf_b ? `<pre class="atf-pre">${esc(ind.atf_b)}</pre>` : ''}
      </div>
    </div>`);

  document.getElementById('info-stack').innerHTML = parts.join('');
  if (it.direct?.deep_3d?.transects) renderTransects(it.direct.deep_3d, it.direct.wall);
}

function renderTransects(pair, wallItem) {
  const t = pair.transects || {};
  const thA = t.thick_a || [], thB = t.thick_b || [];
  const svgT = document.getElementById('svg-thickness');
  if (!svgT) return;
  const maxT = Math.max(24, ...thA, ...thB, 1);
  const toPath = (arr) => arr.map((v, i) => `${i===0?'M':'L'}${(14 + i*(332/Math.max(1,arr.length-1))).toFixed(1)},${(90 - (v/maxT)*76).toFixed(1)}`).join(' ');
  const diffs = thA.map((v, i) => Math.abs(v - (thB[i] ?? v)));
  const mae = diffs.length ? diffs.reduce((a,b)=>a+b,0)/diffs.length : 0;
  document.getElementById('chart-th-meta').textContent = `Mean Δ = ${mae.toFixed(1)} mm`;
  svgT.innerHTML = `
    <line x1="14" y1="90" x2="346" y2="90" stroke="#2c2721" stroke-width="1"/>
    <line x1="14" y1="52" x2="346" y2="52" stroke="#2c2721" stroke-dasharray="3,3" stroke-width="1"/>
    <text x="14" y="12" fill="#988f80" font-size="9" class="mono">${Math.round(maxT)}mm</text>
    <text x="14" y="50" fill="#988f80" font-size="9" class="mono">${Math.round(maxT/2)}mm</text>
    <path d="${toPath(thA)}" fill="none" stroke="#4da89b" stroke-width="2.4" stroke-linecap="round"/>
    <path d="${toPath(thB)}" fill="none" stroke="#e08a3c" stroke-width="2.4" stroke-linecap="round" stroke-dasharray="5,3"/>`;
  const phA = t.phase_a || [], phB = t.phase_b || [];
  const svgP = document.getElementById('svg-phase');
  const toP = (arr) => arr.map((v, i) => `${i===0?'M':'L'}${(14 + i*(332/Math.max(1,arr.length-1))).toFixed(1)},${(52 - v*38).toFixed(1)}`).join(' ');
  const phR = wallItem?.phase_corr;
  document.getElementById('chart-ph-meta').textContent = phR != null ? `r = ${phR>=0?'+':''}${phR.toFixed(3)}` : 'Phase Grid';
  svgP.innerHTML = `
    <line x1="14" y1="52" x2="346" y2="52" stroke="#2c2721" stroke-width="1"/>
    <path d="${toP(phA)}" fill="none" stroke="#4da89b" stroke-width="2"/>
    <path d="${toP(phB)}" fill="none" stroke="#e08a3c" stroke-width="2" opacity="0.9"/>`;
}

// ==================== GALLERY VIEW ====================
function setGalleryMode(m) {
  galleryMode = m;
  document.querySelectorAll('#gal-modes .btn').forEach(b => b.classList.toggle('btn-active', b.dataset.gmode === m));
  renderGallery();
}

function renderGallery() {
  const q = (document.getElementById('gal-search')?.value || '').trim().toLowerCase();
  const list = WORKBENCH.items.filter(it => matchesMode(it, galleryMode) && (!q || it.search_text.includes(q)));
  const grid = document.getElementById('gallery-grid');
  if (!list.length) {
    grid.innerHTML = `<div style="grid-column:1/-1;text-align:center;padding:40px;color:var(--muted);">No pairs match this filter.</div>`;
    return;
  }
  grid.innerHTML = list.map(it => {
    const km = kindMeta(it.kind);
    const dec = ledger[it.id]?.decision;
    const decCls = dec ? `dec-${dec}-card` : '';
    let imgHtml = '';
    if (it.has_plates) {
      imgHtml = `<div class="g-img-box"><img src="${it.indirect.img_obv}" alt="${esc(it.id)}" loading="lazy"></div>`;
    } else if (it.direct?.wall) {
      imgHtml = `<div class="g-img-box dual"><img src="${it.direct.wall.thumb_a}" alt="${esc(it.a)}" loading="lazy"><img src="${it.direct.wall.thumb_b}" alt="${esc(it.b)}" loading="lazy"></div>`;
    }
    return `
      <article class="g-card ${decCls}" onclick="openPairInWorkbench('${esc(it.id)}')">
        <div>
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
            <div style="display:flex;align-items:center;gap:5px;">
              <span class="kind-pill ${km.cls}" style="padding:2px 7px;font-size:0.67rem;">${km.short}</span>
              <span class="mono" style="font-size:0.74rem;font-weight:700;color:var(--text-2);">${esc(it.id)}</span>
              ${it.is_new ? '<span class="tag-new">NEW</span>' : ''}
            </div>
            <span class="mono" style="font-size:0.75rem;font-weight:700;color:var(--ok);">${Math.round(it.score * 100)}%</span>
          </div>
          <div class="g-title">${esc(it.a)} <span style="color:var(--${km.cls})">${esc(it.sym)}</span> ${esc(it.b)}</div>
          <div class="g-desc">${esc(it.title)}</div>
        </div>
        ${imgHtml}
        <div class="g-actions" onclick="event.stopPropagation()">
          <button class="btn ${dec === 'keep' ? 'btn-ok' : ''}" onclick="setDecision('${esc(it.id)}','keep')">Keep</button>
          <button class="btn ${dec === 'maybe' ? 'btn-warn' : ''}" onclick="setDecision('${esc(it.id)}','maybe')">Maybe</button>
          <button class="btn ${dec === 'dismiss' ? 'btn-danger' : ''}" onclick="setDecision('${esc(it.id)}','dismiss')">Dismiss</button>
        </div>
      </article>`;
  }).join('');
}

function openPairInWorkbench(id) {
  setMode('all');
  setSubFilter('all');
  selectPair(id, false);
  setPage('workbench');
}

// ==================== BENCHMARKS VIEW ====================
function renderBenchmarks() {
  const s = WORKBENCH.direct_stats || {};
  const b = WORKBENCH.indirect_bench || {};
  const bm = b.metrics || {};
  const ablRows = [
    ['Color only (Δab + ΔL*)', bm.color_only],
    ['Anti-duplicate text only', bm.text_dup_only],
    ['Scale-locked 6 px/mm Gabor + temper patches only', bm.patches_only],
    ['All physical cues (clay + patches + pitch + reverse)', bm.physical_all],
    ['Full v9.0 Logistic Regression (L2)', bm.full_lr],
    ['Full v9.0 Monotone HistGradientBoosting', bm.full_hgb],
    ['Full v9.0 Ensemble Blend (LR + Monotone HGB)', bm.full_blend, true],
  ].filter(r => r[1]);

  document.getElementById('page-bench').innerHTML = `
    <section class="bench-card">
      <div>
        <h2>A. Precision v8.2 — Direct Touching Joins (+) Pipeline</h2>
        <p>Unified 118.1M-pair Nineveh sweep combining preserved-only ATF/ABZ n-grams, 10D scribal orthography, exposure-invariant clay chromaticity, and 6-gate physical seam geometry across 15,202 Kuyunjik fragments.</p>
      </div>
      <div class="kpi-grid">
        <div class="kpi"><div class="kl">Library Catalog</div><div class="kv">${(s.total_catalog || 15202).toLocaleString()}</div></div>
        <div class="kpi"><div class="kl">Total Pairs Swept</div><div class="kv">118.1M</div></div>
        <div class="kpi"><div class="kl">BM Post-CDLI AUC</div><div class="kv">${s.bm_auc || '0.917'}</div></div>
        <div class="kpi"><div class="kl">Recall @ 3k</div><div class="kv">${s.bm_r3000 || '69.8%'}</div></div>
        <div class="kpi"><div class="kl">Verified 3D Models</div><div class="kv">${s.models_3d || 14}</div></div>
      </div>
      <div style="display:flex;flex-direction:column;gap:8px;">
        ${(WORKBENCH.clusters || []).map(cl => `<div class="cluster-item mono">${esc(cl.join(' · '))}</div>`).join('')}
      </div>
    </section>

    <section class="bench-card">
      <div>
        <h2>B. Precision v9.0 / v9.1 — Indirect Same-Tablet (+) &amp; Same-Scribe (~) Benchmark</h2>
        <p>Strict 5-fold GroupKFold out-of-fold evaluation on <strong>${b.n_pos || 155} confirmed eBL Indirect Joins (+)</strong> versus <strong>${b.n_neg_parallel || 222} confirmed Parallel Duplicate Copies (//)</strong> — zero shard leakage across folds, with within-tablet Fisher/LDA patch whitening fit strictly inside each training fold.</p>
      </div>
      <div class="kpi-grid">
        <div class="kpi v9"><div class="kl">OOF ROC-AUC</div><div class="kv">${bm.full_blend ? bm.full_blend.auc.toFixed(3) : '0.790'}</div></div>
        <div class="kpi v9"><div class="kl">Precision @ Top 20</div><div class="kv">${bm.full_blend ? (bm.full_blend.p20 * 100).toFixed(1) + '%' : '85.0%'}</div></div>
        <div class="kpi v9"><div class="kl">Precision @ Top 40</div><div class="kv">${bm.full_blend ? (bm.full_blend.p40 * 100).toFixed(1) + '%' : '80.0%'}</div></div>
        <div class="kpi v9"><div class="kl">Avg Precision (AP)</div><div class="kv">${bm.full_blend ? bm.full_blend.ap.toFixed(3) : '0.713'}</div></div>
      </div>
      <div style="overflow-x:auto;">
        <table class="abl-table">
          <thead><tr><th>Feature / Model Ablation</th><th>OOF AUC</th><th>AP</th><th>P@20</th><th>P@40</th><th>AUC Bar</th></tr></thead>
          <tbody>
            ${ablRows.map(([name, m, best]) => `
              <tr class="${best ? 'best' : ''}">
                <td>${esc(name)}</td>
                <td class="mono">${m.auc.toFixed(4)}</td>
                <td class="mono">${m.ap.toFixed(4)}</td>
                <td class="mono">${(m.p20 * 100).toFixed(1)}%</td>
                <td class="mono">${(m.p40 * 100).toFixed(1)}%</td>
                <td><div class="bar-bg"><div class="bar-fg" style="width:${Math.round(m.auc * 100)}%"></div></div></td>
              </tr>`).join('')}
          </tbody>
        </table>
      </div>
    </section>`;
}

// ==================== LIGHTBOX & CURATOR EXPORT ====================
function openLightbox() {
  const src = document.getElementById('plate-img').src;
  const it = WORKBENCH.items.find(x => x.id === activeId);
  openLightboxSrc(src, it ? `${it.id} · ${it.a} ${it.sym} ${it.b}` : '');
}
function openLightboxSrc(src, caption) {
  const img = document.getElementById('lb-img');
  img.src = src;
  img.classList.remove('zoomed');
  document.getElementById('lb-zoom-btn').textContent = 'Zoom 175%';
  document.getElementById('lb-caption').textContent = caption || '';
  document.getElementById('lightbox-modal').classList.remove('hidden');
}
function toggleLightboxZoom() {
  const img = document.getElementById('lb-img');
  const z = img.classList.toggle('zoomed');
  document.getElementById('lb-zoom-btn').textContent = z ? 'Fit Screen' : 'Zoom 175%';
}
function closeLightbox() { document.getElementById('lightbox-modal').classList.add('hidden'); }

function openCuratorModal() {
  const kept = WORKBENCH.items.filter(it => ledger[it.id]?.decision === 'keep');
  const list = kept.length ? kept : WORKBENCH.items.filter(it => it.kind !== 'bench');
  const lines = [
    'Subject: Candidate Direct (+), Indirect (+), and Same-Scribe (~) Joins — Nineveh Kuyunjik Collection',
    '',
    'Dear eBL / British Museum Cuneiform Curatorial Team,',
    '',
    'Below are our curated unjoined fragment pairs from the Precision v8.2 (Direct Touching Joins) and Precision v9.0/v9.1 (Indirect Same-Tablet & Same-Scribe) sweeps across the Kuyunjik corpus (verified unjoined in live eBL):',
    ''
  ];
  list.forEach((it, i) => {
    lines.push(`${i + 1}. [${it.id} · ${kindMeta(it.kind).label}] ${it.a} (${it.cdli_a || 'eBL'}) ${it.sym} ${it.b} (${it.cdli_b || 'eBL'})`);
    lines.push(`   Work: ${it.title}${it.subtitle ? ' — ' + it.subtitle : ''}`);
    lines.push(`   eBL:  ${eblUrl(it.a)}  |  ${eblUrl(it.b)}`);
    lines.push('');
  });
  document.getElementById('curator-text').value = lines.join('\n');
  document.getElementById('curator-modal').classList.remove('hidden');
}
function closeCuratorModal() { document.getElementById('curator-modal').classList.add('hidden'); }
function copyCuratorPacket() {
  const ta = document.getElementById('curator-text');
  ta.select();
  navigator.clipboard?.writeText(ta.value);
}
function exportLedgerJSON() {
  const blob = new Blob([JSON.stringify({ ledger, exported_at: new Date().toISOString() }, null, 2)], { type: 'application/json' });
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'nineveh_workbench_ledger.json'; a.click();
}
function resetLedger() {
  ledger = {}; saveLedger(); updateCounts(); renderSidebarList(); renderHeaderOnly();
  if (activePage === 'gallery') renderGallery();
  closeCuratorModal();
}

// ==================== 3D WEBGL ENGINE (ZERO-CDN, MULTI-TOUCH + FULLSCREEN) ====================
const glCanvas = document.getElementById('gl-canvas');
const ovCanvas = document.getElementById('overlay-canvas');
const ovCtx = ovCanvas.getContext('2d');
let gl = null, prog = null;
let uMVP, uModel, uLightDir, uUseTex, uSampler, uColor, uAlpha;
let gpuScene = null;
let cam = { rotMat: null, dist: 165, panX: 0, panY: 0 };
let explodeMm = 0, lightDeg = 42, nudgeX = 0, nudgeY = 0;
let flags = { xray: false, seam: true, spin: false, ruler: false };
let rulerPts = [];

function initWebGL() {
  gl = glCanvas.getContext('webgl', { antialias: true, alpha: false, preserveDrawingBuffer: true });
  if (!gl) return;
  const vsSrc = `attribute vec3 aPos; attribute vec3 aNorm; attribute vec2 aUV;
    uniform mat4 uMVP; uniform mat4 uModel;
    varying vec3 vNorm; varying vec2 vUV;
    void main() { vNorm = mat3(uModel) * aNorm; vUV = aUV; gl_Position = uMVP * vec4(aPos, 1.0); }`;
  const fsSrc = `precision mediump float;
    varying vec3 vNorm; varying vec2 vUV;
    uniform vec3 uLightDir; uniform int uUseTex; uniform sampler2D uSampler;
    uniform vec3 uColor; uniform float uAlpha;
    void main() {
      vec3 N = normalize(vNorm); vec3 L = normalize(uLightDir);
      float diff = max(dot(N, L), 0.0);
      float rim = max(dot(N, normalize(vec3(-L.x, -L.y, 0.45))), 0.0) * 0.25;
      float shade = 0.46 + 0.60 * diff + rim;
      vec3 base = (uUseTex == 1) ? texture2D(uSampler, vUV).rgb : uColor;
      gl_FragColor = vec4(base * shade, uAlpha);
    }`;
  function compile(type, src) { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; }
  prog = gl.createProgram();
  gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(prog); gl.useProgram(prog);
  uMVP = gl.getUniformLocation(prog, 'uMVP'); uModel = gl.getUniformLocation(prog, 'uModel');
  uLightDir = gl.getUniformLocation(prog, 'uLightDir'); uUseTex = gl.getUniformLocation(prog, 'uUseTex');
  uSampler = gl.getUniformLocation(prog, 'uSampler'); uColor = gl.getUniformLocation(prog, 'uColor');
  uAlpha = gl.getUniformLocation(prog, 'uAlpha');
  gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
}

function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
    o[c*4+r] = a[0*4+r]*b[c*4+0] + a[1*4+r]*b[c*4+1] + a[2*4+r]*b[c*4+2] + a[3*4+r]*b[c*4+3];
  return o;
}
function mat4Persp(fovy, asp, zn, zf) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (zn - zf), o = new Float32Array(16);
  o[0] = f / asp; o[5] = f; o[10] = (zf + zn) * nf; o[11] = -1; o[14] = 2 * zf * zn * nf; return o;
}
function mat4Trans(x, y, z) { const o = new Float32Array(16); o[0]=o[5]=o[10]=o[15]=1; o[12]=x; o[13]=y; o[14]=z; return o; }
function mat4RotX(a) { const c=Math.cos(a), s=Math.sin(a), o=new Float32Array(16); o[0]=o[15]=1; o[5]=c; o[6]=s; o[9]=-s; o[10]=c; return o; }
function mat4RotY(a) { const c=Math.cos(a), s=Math.sin(a), o=new Float32Array(16); o[5]=o[15]=1; o[0]=c; o[2]=-s; o[8]=s; o[10]=c; return o; }
function mat4RotZ(a) { const c=Math.cos(a), s=Math.sin(a), o=new Float32Array(16); o[10]=o[15]=1; o[0]=c; o[1]=s; o[4]=-s; o[5]=c; return o; }
function orthoNormMat4(m) {
  let x0=m[0], x1=m[1], x2=m[2]; const lx = Math.hypot(x0, x1, x2) || 1; x0/=lx; x1/=lx; x2/=lx;
  const dxy = m[4]*x0 + m[5]*x1 + m[6]*x2;
  let y0=m[4]-dxy*x0, y1=m[5]-dxy*x1, y2=m[6]-dxy*x2; const ly = Math.hypot(y0, y1, y2) || 1; y0/=ly; y1/=ly; y2/=ly;
  const z0 = x1*y2 - x2*y1, z1 = x2*y0 - x0*y2, z2 = x0*y1 - x1*y0;
  const o = new Float32Array(16);
  o[0]=x0; o[1]=x1; o[2]=x2; o[4]=y0; o[5]=y1; o[6]=y2; o[8]=z0; o[9]=z1; o[10]=z2; o[15]=1; return o;
}
function rotateTrackball(dx, dy, sens) {
  if (!cam.rotMat) cam.rotMat = mat4Mul(mat4RotX(0.42), mat4RotY(-0.25));
  cam.rotMat = orthoNormMat4(mat4Mul(mat4Mul(mat4RotX(dy * sens), mat4RotY(dx * sens)), cam.rotMat));
}
cam.rotMat = mat4Mul(mat4RotX(0.42), mat4RotY(-0.25));

function loadTexture(dataUrl, onReady) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([140, 120, 95, 255]));
  if (!dataUrl) return tex;
  const img = new Image();
  img.onload = () => {
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
    onReady();
  };
  img.src = dataUrl;
  return tex;
}

function triangulatePolygon2D(pts) {
  const n = pts.length; if (n < 3) return [];
  let area = 0;
  for (let i = 0; i < n; i++) { const a = pts[i], b = pts[(i + 1) % n]; area += a[0]*b[1] - b[0]*a[1]; }
  const idx = [];
  for (let i = 0; i < n; i++) idx.push(area < 0 ? (n - 1 - i) : i);
  const cross = (a, b, c) => (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]);
  const ptInTri = (p, a, b, c) => cross(a,b,p)>=-1e-6 && cross(b,c,p)>=-1e-6 && cross(c,a,p)>=-1e-6;
  const tris = []; let guard = n * n + 20;
  while (idx.length > 3 && guard-- > 0) {
    let clipped = false; const m = idx.length;
    for (let i = 0; i < m; i++) {
      const i0 = idx[(i+m-1)%m], i1 = idx[i], i2 = idx[(i+1)%m];
      const a = pts[i0], b = pts[i1], c = pts[i2];
      if (cross(a, b, c) <= 1e-6) continue;
      let anyIn = false;
      for (let j = 0; j < m; j++) { const k = idx[j]; if (k!==i0 && k!==i1 && k!==i2 && ptInTri(pts[k],a,b,c)) { anyIn = true; break; } }
      if (!anyIn) { tris.push([i0,i1,i2]); idx.splice(i,1); clipped = true; break; }
    }
    if (!clipped) break;
  }
  if (idx.length === 3) tris.push([idx[0], idx[1], idx[2]]);
  return tris;
}

function buildExtrudedFragment(frag) {
  const pts = frag.contour || frag.poly || [], N = pts.length, halfZ = (frag.th_mm || 16) * 0.5;
  const w = frag.w_mm, h = frag.h_mm;
  let cx = 0, cy = 0; for (let i = 0; i < N; i++) { cx += pts[i][0]; cy += pts[i][1]; }
  cx /= Math.max(1, N); cy /= Math.max(1, N);
  const uvOf = (x, y) => [Math.max(0, Math.min(1, (x + w*0.5)/w)), Math.max(0, Math.min(1, (y + h*0.5)/h))];
  const uvBack = (x, y) => { const uv = uvOf(x, y); return [uv[0], 1.0 - uv[1]]; };
  const fPos=[], fNorm=[], fUV=[], bPos=[], bNorm=[], bUV=[], sPos=[], sNorm=[], sUV=[];
  const tris = triangulatePolygon2D(pts);
  if (tris.length >= N - 4 && tris.length > 0) {
    for (let t = 0; t < tris.length; t++) {
      const p0=pts[tris[t][0]], p1=pts[tris[t][1]], p2=pts[tris[t][2]];
      const uv0=uvOf(p0[0],p0[1]), uv1=uvOf(p1[0],p1[1]), uv2=uvOf(p2[0],p2[1]);
      const bv0=uvBack(p0[0],p0[1]), bv1=uvBack(p1[0],p1[1]), bv2=uvBack(p2[0],p2[1]);
      fPos.push(p0[0],-p0[1],halfZ, p1[0],-p1[1],halfZ, p2[0],-p2[1],halfZ);
      fNorm.push(0,0,1, 0,0,1, 0,0,1); fUV.push(uv0[0],uv0[1], uv1[0],uv1[1], uv2[0],uv2[1]);
      bPos.push(p0[0],-p0[1],-halfZ, p2[0],-p2[1],-halfZ, p1[0],-p1[1],-halfZ);
      bNorm.push(0,0,-1, 0,0,-1, 0,0,-1); bUV.push(bv0[0],bv0[1], bv2[0],bv2[1], bv1[0],bv1[1]);
    }
  } else {
    for (let i = 0; i < N; i++) {
      const p0=pts[i], p1=pts[(i+1)%N];
      const uvC=uvOf(cx,cy), uv0=uvOf(p0[0],p0[1]), uv1=uvOf(p1[0],p1[1]);
      const bvC=uvBack(cx,cy), bv0=uvBack(p0[0],p0[1]), bv1=uvBack(p1[0],p1[1]);
      fPos.push(cx,-cy,halfZ, p0[0],-p0[1],halfZ, p1[0],-p1[1],halfZ);
      fNorm.push(0,0,1, 0,0,1, 0,0,1); fUV.push(uvC[0],uvC[1], uv0[0],uv0[1], uv1[0],uv1[1]);
      bPos.push(cx,-cy,-halfZ, p1[0],-p1[1],-halfZ, p0[0],-p0[1],-halfZ);
      bNorm.push(0,0,-1, 0,0,-1, 0,0,-1); bUV.push(bvC[0],bvC[1], bv1[0],bv1[1], bv0[0],bv0[1]);
    }
  }
  for (let i = 0; i < N; i++) {
    const p0=pts[i], p1=pts[(i+1)%N];
    const dx=p1[0]-p0[0], dy=-(p1[1]-p0[1]), len=Math.hypot(dx,dy)||1;
    const nx=dy/len, ny=-dx/len;
    sPos.push(p0[0],-p0[1],halfZ, p0[0],-p0[1],-halfZ, p1[0],-p1[1],-halfZ, p0[0],-p0[1],halfZ, p1[0],-p1[1],-halfZ, p1[0],-p1[1],halfZ);
    for (let k=0; k<6; k++) { sNorm.push(nx,ny,0); sUV.push(0,0); }
  }
  const mk = (a) => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(a), gl.STATIC_DRAW); return b; };
  const hasRealRev = !!(frag.tex_rev && frag.tex_rev !== frag.tex_obv);
  return {
    front: { pos: mk(fPos), norm: mk(fNorm), uv: mk(fUV), count: fPos.length/3 },
    back:  { pos: mk(bPos), norm: mk(bNorm), uv: mk(bUV), count: bPos.length/3 },
    side:  { pos: mk(sPos), norm: mk(sNorm), uv: mk(sUV), count: sPos.length/3 },
    texObv: loadTexture(frag.tex_obv, drawScene),
    texRev: hasRealRev ? loadTexture(frag.tex_rev, drawScene) : null,
    halfZ, meta: frag,
  };
}

function buildSeamGeometry(seamPts, zMax) {
  const pos=[], norm=[], uv=[], r=1.05;
  seamPts.forEach(([x, y]) => {
    const yy = -y, z0 = -zMax*0.85, z1 = zMax*1.05;
    pos.push(x-r,yy,z0, x+r,yy,z0, x+r,yy,z1, x-r,yy,z0, x+r,yy,z1, x-r,yy,z1,
             x,yy-r,z0, x,yy+r,z0, x,yy+r,z1, x,yy-r,z0, x,yy+r,z1, x,yy-r,z1);
    for (let k=0; k<12; k++) { norm.push(0,0,1); uv.push(0,0); }
  });
  const mk = (a) => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(a), gl.STATIC_DRAW); return b; };
  return { pos: mk(pos), norm: mk(norm), uv: mk(uv), count: pos.length/3 };
}

function bindAndDraw(part, useTex, tex, color, alpha) {
  if (!part || part.count === 0) return;
  const aPos = gl.getAttribLocation(prog, 'aPos'), aNorm = gl.getAttribLocation(prog, 'aNorm'), aUV = gl.getAttribLocation(prog, 'aUV');
  gl.bindBuffer(gl.ARRAY_BUFFER, part.pos); gl.enableVertexAttribArray(aPos); gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, part.norm); gl.enableVertexAttribArray(aNorm); gl.vertexAttribPointer(aNorm, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, part.uv); gl.enableVertexAttribArray(aUV); gl.vertexAttribPointer(aUV, 2, gl.FLOAT, false, 0, 0);
  gl.uniform1i(uUseTex, useTex && tex ? 1 : 0);
  if (useTex && tex) { gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1i(uSampler, 0); }
  gl.uniform3fv(uColor, color); gl.uniform1f(uAlpha, alpha);
  gl.drawArrays(gl.TRIANGLES, 0, part.count);
}

function drawScene() {
  if (!gl || !gpuScene || activeStageView !== '3d' || activePage !== 'workbench') return;
  gl.viewport(0, 0, glCanvas.width, glCanvas.height);
  gl.clearColor(0.08, 0.073, 0.064, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  const asp = glCanvas.width / Math.max(1, glCanvas.height);
  const proj = mat4Persp(0.68, asp, 2, 2200);
  const view = mat4Mul(mat4Trans(cam.panX, cam.panY, -cam.dist), cam.rotMat);
  const vp = mat4Mul(proj, view);
  const lRad = lightDeg * Math.PI / 180;
  gl.uniform3fv(uLightDir, [Math.cos(lRad)*0.82, Math.sin(lRad)*0.82, 0.58]);
  const alpha = flags.xray ? 0.56 : 1.0;
  const mA = gpuScene.a.meta, mB = gpuScene.b.meta;
  let vx = mB.offset[0] - mA.offset[0], vy = -(mB.offset[1] - mA.offset[1]);
  const vlen = Math.hypot(vx, vy) || 1; vx /= vlen; vy /= vlen;

  const modA = mat4Trans(mA.offset[0] - vx*explodeMm*0.5, -mA.offset[1] - vy*explodeMm*0.5, 0);
  gl.uniformMatrix4fv(uModel, false, modA); gl.uniformMatrix4fv(uMVP, false, mat4Mul(vp, modA));
  bindAndDraw(gpuScene.a.front, true, gpuScene.a.texObv, [0.7,0.58,0.45], alpha);
  bindAndDraw(gpuScene.a.back, !!gpuScene.a.texRev, gpuScene.a.texRev, [0.46,0.38,0.30], alpha);
  bindAndDraw(gpuScene.a.side, false, null, [0.48,0.39,0.30], alpha);

  const modB = mat4Mul(mat4Trans(mB.offset[0] + vx*explodeMm*0.5 + nudgeX, -mB.offset[1] + vy*explodeMm*0.5 - nudgeY, 0), mat4RotZ(-mB.angle*Math.PI/180));
  gl.uniformMatrix4fv(uModel, false, modB); gl.uniformMatrix4fv(uMVP, false, mat4Mul(vp, modB));
  bindAndDraw(gpuScene.b.front, true, gpuScene.b.texObv, [0.7,0.58,0.45], alpha);
  bindAndDraw(gpuScene.b.back, !!gpuScene.b.texRev, gpuScene.b.texRev, [0.54,0.43,0.32], alpha);
  bindAndDraw(gpuScene.b.side, false, null, [0.58,0.44,0.31], alpha);

  if (flags.seam && explodeMm < 4.5 && gpuScene.seam) {
    gl.uniformMatrix4fv(uModel, false, mat4Trans(0,0,0)); gl.uniformMatrix4fv(uMVP, false, vp);
    bindAndDraw(gpuScene.seam, false, null, [1.0, 0.72, 0.22], 0.92);
  }
  drawOverlayRuler();
}

function drawOverlayRuler() {
  ovCtx.clearRect(0, 0, ovCanvas.width, ovCanvas.height);
  if (!flags.ruler || !rulerPts.length) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  ovCtx.save(); ovCtx.strokeStyle = '#e08a3c'; ovCtx.fillStyle = '#e08a3c'; ovCtx.lineWidth = 2 * dpr;
  rulerPts.forEach(p => { ovCtx.beginPath(); ovCtx.arc(p.sx*dpr, p.sy*dpr, 5*dpr, 0, Math.PI*2); ovCtx.fill(); });
  if (rulerPts.length === 2) {
    ovCtx.beginPath(); ovCtx.moveTo(rulerPts[0].sx*dpr, rulerPts[0].sy*dpr);
    ovCtx.lineTo(rulerPts[1].sx*dpr, rulerPts[1].sy*dpr); ovCtx.stroke();
  }
  ovCtx.restore();
}

function handleRulerTap(clientX, clientY) {
  const rect = glCanvas.getBoundingClientRect();
  const worldH = 2 * cam.dist * Math.tan(0.68 / 2);
  const mmPerPx = worldH / Math.max(1, rect.height);
  const sx = clientX - rect.left, sy = clientY - rect.top;
  const pt = { x: (sx - rect.width*0.5)*mmPerPx - cam.panX, y: -(sy - rect.height*0.5)*mmPerPx - cam.panY, sx, sy };
  if (rulerPts.length >= 2) rulerPts = [];
  rulerPts.push(pt);
  const hud = document.getElementById('ruler-hud');
  hud.textContent = rulerPts.length === 1 ? 'Point A set — tap Point B' : `A–B: ${Math.hypot(rulerPts[1].x-rulerPts[0].x, rulerPts[1].y-rulerPts[0].y).toFixed(1)} mm`;
  drawOverlayRuler();
}

function zoomCam(factor) { cam.dist = Math.max(40, Math.min(720, cam.dist * factor)); drawScene(); }
function resizeGL() {
  const rect = glCanvas.parentElement.getBoundingClientRect();
  if (rect.width < 10 || rect.height < 10) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  glCanvas.width = Math.floor(rect.width * dpr);
  glCanvas.height = Math.floor(rect.height * dpr);
  ovCanvas.width = glCanvas.width; ovCanvas.height = glCanvas.height;
}

const glViewport = document.getElementById('gl-viewport');
const activePtrs = new Map();
let fsMode = false, lastPinchDist = 0, lastPinchMid = null;
glCanvas.addEventListener('pointerdown', (e) => {
  if (flags.ruler) { handleRulerTap(e.clientX, e.clientY); return; }
  activePtrs.set(e.pointerId, { x: e.clientX, y: e.clientY, type: e.pointerType });
  if (e.pointerType === 'mouse' || fsMode) { try { glCanvas.setPointerCapture(e.pointerId); } catch (_) {} }
  if (activePtrs.size === 2) {
    const [p0, p1] = [...activePtrs.values()];
    lastPinchDist = Math.hypot(p1.x - p0.x, p1.y - p0.y) || 1;
    lastPinchMid = { x: (p0.x + p1.x)*0.5, y: (p0.y + p1.y)*0.5 };
  }
});
glCanvas.addEventListener('pointermove', (e) => {
  const prev = activePtrs.get(e.pointerId); if (!prev) return;
  const dx = e.clientX - prev.x, dy = e.clientY - prev.y;
  prev.x = e.clientX; prev.y = e.clientY;
  if (activePtrs.size === 1) {
    if (e.pointerType === 'mouse' && e.shiftKey) {
      cam.panX += dx * cam.dist * 0.0014; cam.panY -= dy * cam.dist * 0.0014;
    } else if (e.pointerType === 'touch' && !fsMode) {
      rotateTrackball(dx, 0, 0.011);
    } else {
      rotateTrackball(dx, dy, e.pointerType === 'touch' ? 0.012 : 0.0085);
    }
    drawScene();
  } else if (activePtrs.size === 2) {
    const [p0, p1] = [...activePtrs.values()];
    const d = Math.hypot(p1.x - p0.x, p1.y - p0.y) || 1;
    const mx = (p0.x + p1.x)*0.5, my = (p0.y + p1.y)*0.5;
    if (lastPinchDist > 0) {
      cam.dist = Math.max(40, Math.min(720, cam.dist * (lastPinchDist / d)));
      cam.panX += (mx - lastPinchMid.x) * cam.dist * 0.0016;
      cam.panY -= (my - lastPinchMid.y) * cam.dist * 0.0016;
      drawScene();
    }
    lastPinchDist = d; lastPinchMid = { x: mx, y: my };
  }
});
function dropPtr(e) { activePtrs.delete(e.pointerId); if (activePtrs.size < 2) { lastPinchDist = 0; lastPinchMid = null; } }
glCanvas.addEventListener('pointerup', dropPtr);
glCanvas.addEventListener('pointercancel', dropPtr);
glCanvas.addEventListener('lostpointercapture', dropPtr);
glCanvas.addEventListener('wheel', (e) => { e.preventDefault(); zoomCam(1 + Math.sign(e.deltaY) * 0.10); }, { passive: false });

function toggleFullscreen3D(on) {
  fsMode = !!on; activePtrs.clear();
  glViewport.classList.toggle('is-fullscreen', fsMode);
  document.documentElement.style.overflow = fsMode ? 'hidden' : '';
  document.getElementById('fs-topbar').classList.toggle('hidden', !fsMode);
  document.getElementById('fs-dock').classList.toggle('hidden', !fsMode);
  document.getElementById('inline-hud').classList.toggle('hidden', fsMode);
  document.getElementById('zoom-stack').style.bottom = fsMode ? '82px' : '';
  const it = WORKBENCH.items.find(x => x.id === activeId);
  if (it) document.getElementById('fs-title').textContent = `${it.id} · ${it.a} ${it.sym} ${it.b}`;
  resizeGL(); drawScene();
}

function syncOrbitSliderUI(t, s) {
  t = Math.round(t); s = Math.round(s);
  ['ctrl-tilt','fs-ctrl-tilt'].forEach(id => { const el = document.getElementById(id); if (el) el.value = t; });
  ['ctrl-spin-ang','fs-ctrl-spin'].forEach(id => { const el = document.getElementById(id); if (el) el.value = s; });
  ['val-tilt','fs-val-tilt'].forEach(id => { const el = document.getElementById(id); if (el) el.textContent = t + '°'; });
  ['val-spin-ang','fs-val-spin'].forEach(id => { const el = document.getElementById(id); if (el) el.textContent = s + '°'; });
}
function updateOrbitSliders(src) {
  const t = parseFloat(document.getElementById(src === 'fs' ? 'fs-ctrl-tilt' : 'ctrl-tilt').value) || 0;
  const s = parseFloat(document.getElementById(src === 'fs' ? 'fs-ctrl-spin' : 'ctrl-spin-ang').value) || 0;
  syncOrbitSliderUI(t, s);
  cam.rotMat = mat4Mul(mat4RotX(t * Math.PI / 180), mat4RotY(s * Math.PI / 180));
  drawScene();
}
function setCameraPreset(mode) {
  cam.panX = 0; cam.panY = 0;
  const span = gpuScene ? Math.max(gpuScene.span, 75) : 110;
  cam.dist = span * (window.innerWidth < 640 ? 1.85 : 1.55);
  if (mode === 'obv') { cam.rotMat = mat4Mul(mat4RotX(0.04), mat4RotY(0)); syncOrbitSliderUI(2, 0); }
  else if (mode === 'rev') { cam.rotMat = mat4Mul(mat4RotX(Math.PI - 0.04), mat4RotY(0)); syncOrbitSliderUI(178, 0); }
  else if (mode === 'iso') { cam.rotMat = mat4Mul(mat4RotX(0.44), mat4RotY(-0.34)); syncOrbitSliderUI(25, -20); }
  else if (mode === 'edge') { cam.rotMat = mat4Mul(mat4RotX(1.28), mat4RotY(0.04)); syncOrbitSliderUI(73, 2); }
  drawScene();
}
function updateControls() {
  explodeMm = parseFloat(document.getElementById('ctrl-explode').value);
  lightDeg = parseFloat(document.getElementById('ctrl-light').value);
  nudgeX = parseFloat(document.getElementById('ctrl-nx').value);
  nudgeY = parseFloat(document.getElementById('ctrl-ny').value);
  document.getElementById('val-explode').textContent = explodeMm.toFixed(1) + ' mm';
  document.getElementById('val-light').textContent = Math.round(lightDeg) + '°';
  document.getElementById('val-nudge').textContent = `${nudgeX.toFixed(1)}, ${nudgeY.toFixed(1)} mm`;
  drawScene();
}
function toggleFlag(k) {
  flags[k] = !flags[k];
  document.getElementById('btn-' + k)?.classList.toggle('btn-active', flags[k]);
  drawScene();
}
function toggleRuler() {
  flags.ruler = !flags.ruler; rulerPts = [];
  document.getElementById('btn-ruler').classList.toggle('btn-active', flags.ruler);
  const hud = document.getElementById('ruler-hud');
  hud.classList.toggle('hidden', !flags.ruler);
  hud.textContent = 'Tap 2 points on clay to measure mm';
  drawOverlayRuler();
}
function resetNudge() {
  ['ctrl-explode','ctrl-nx','ctrl-ny'].forEach(id => document.getElementById(id).value = 0);
  document.getElementById('ctrl-light').value = 42;
  updateControls(); setCameraPreset('iso');
}

function load3DMesh(pair) {
  if (!pair || !pair.mesh) return;
  const mesh = pair.mesh;
  document.getElementById('hud-dims-a').textContent = `A: ${mesh.a.w_mm}×${mesh.a.h_mm}mm`;
  document.getElementById('hud-dims-b').textContent = `B: ${mesh.b.w_mm}×${mesh.b.h_mm}mm`;
  document.getElementById('hud-seam').textContent = `Seam ${mesh.contact_mm}mm · Ov ${mesh.overlap_mm2}mm²`;
  if (!gl) initWebGL();
  if (gl) {
    const fA = buildExtrudedFragment(mesh.a);
    const fB = buildExtrudedFragment(mesh.b);
    const zMax = Math.max(fA.halfZ, fB.halfZ);
    const seam = mesh.seam_pts?.length ? buildSeamGeometry(mesh.seam_pts, zMax) : null;
    const span = Math.max(mesh.a.w_mm + mesh.b.w_mm, mesh.a.h_mm + mesh.b.h_mm, 85);
    gpuScene = { a: fA, b: fB, seam, span };
    resizeGL(); setCameraPreset('iso');
  }
}

function animLoop() {
  if (flags.spin && activePage === 'workbench' && activeStageView === '3d') {
    rotateTrackball(0.75, 0, 0.01); drawScene();
  }
  requestAnimationFrame(animLoop);
}

// ==================== KEYBOARD SHORTCUTS ====================
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    if (fsMode) toggleFullscreen3D(false);
    closeLightbox(); closeCuratorModal(); toggleDrawer(false);
    return;
  }
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT') return;
  if (e.key === '/') {
    e.preventDefault();
    if (activePage === 'workbench') { toggleDrawer(true); document.getElementById('sb-search').focus(); }
    else if (activePage === 'gallery') document.getElementById('gal-search').focus();
    return;
  }
  if (activePage !== 'workbench') return;
  const k = e.key.toLowerCase();
  if (k === 'arrowdown' || k === ']') { e.preventDefault(); stepPair(1); }
  else if (k === 'arrowup' || k === '[') { e.preventDefault(); stepPair(-1); }
  else if (k === 'a') setDecision(activeId, 'keep');
  else if (k === 's') setDecision(activeId, 'maybe');
  else if (k === 'd') setDecision(activeId, 'dismiss');
  else if (['1','2','3','4'].includes(k)) {
    const it = WORKBENCH.items.find(x => x.id === activeId);
    const views = availableViews(it);
    const v = views[parseInt(k, 10) - 1];
    if (v) setStageView(v.id);
  }
});

window.addEventListener('resize', () => {
  if (activePage === 'workbench' && activeStageView === '3d') { resizeGL(); drawScene(); }
});

// ==================== BOOT ====================
initWebGL();
updateCounts();
selectPair(activeId, false);
animLoop();
</script>
</body>
</html>
"""

INDEX_REDIRECT_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="refresh" content="0; url=nineveh_workbench.html">
<title>Nineveh Cuneiform Workbench</title>
</head>
<body style="background:#0d0c0a;color:#f3ede2;font-family:sans-serif;padding:24px;">
  <p>Opening <a href="nineveh_workbench.html" style="color:#d9a94e;">Nineveh Cuneiform Workbench</a>&hellip;</p>
</body>
</html>
"""


def main():
    wb = build_unified_dataset()
    payload = json.dumps(wb, ensure_ascii=False, separators=(',', ':'))
    # Prevent accidental </script> termination inside JSON strings
    payload = payload.replace('</', '<\\/')
    html_out = HTML_TEMPLATE.replace('__WORKBENCH_JSON__', payload)

    out_repo = os.path.join(VIEWER_DIR, 'nineveh_workbench.html')
    out_idx = os.path.join(VIEWER_DIR, 'index.html')
    with open(out_repo, 'w', encoding='utf-8') as f:
        f.write(html_out)
    with open(out_idx, 'w', encoding='utf-8') as f:
        f.write(INDEX_REDIRECT_HTML)

    print(f'Built unified Nineveh Workbench ({len(wb["items"])} unique pairs) -> {out_repo} ({len(html_out)/1024:.1f} KB)')
    print(f'Wrote directory index redirect -> {out_idx}')

    if os.environ.get('JIGSAW_ARTIFACTS'):
        out_art = os.path.join(ARTIFACT_DIR, 'nineveh_workbench.html')
        with open(out_art, 'w', encoding='utf-8') as f:
            f.write(html_out)
        print(f'Copied artifact -> {out_art}')


if __name__ == '__main__':
    main()
