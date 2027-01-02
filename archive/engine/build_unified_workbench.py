#!/usr/bin/env python3
"""
Build viewer/nineveh_workbench.html (one self-contained file, no external requests).

  seed/workbench_pairs.json            hand-maintained: claim, status, evidence, prior work, text
  seed/ebl_live_workbench.json         eBL joins, notes and transliteration for those fragments, with dates
  viewer/workbench_media.json          photographs, plates and 3D meshes
  results/workbench_measurements.json  engine/measure_pairs.py workbench
  results/geometry_calibration.json    engine/measure_pairs.py calibrate
  results/text_joins/leads.json        engine/text_joins/show_leads.py
  viewer/lead_media.json               photographs for those leads (optional)
  results/v7_stage1_metrics.json, results/v9_indirect/v9_indirect_benchmark_metrics.json

Every number shown comes from a results file. Nothing numeric is typed in here or in the template.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jigsaw_paths import ENGINE_DIR, REPO_ROOT as ROOT, RESULTS_DIR, SEED_DIR, V9_RESULTS, VIEWER_DIR  # noqa: E402
import ebl_client  # noqa: E402

KIND = {'+': 'direct', '(+)': 'indirect', '(~)': 'scribe'}
STATUS_ORDER = ['open', 'proposed', 'related', 'published', 'doubtful', 'refuted', 'control']


def load(*parts):
    with open(os.path.join(*parts), encoding='utf-8') as f:
        return json.load(f)


def check_status(p, rec_a, rec_b):
    """The hand-written status may not contradict the eBL record."""
    live = ebl_client.join_status(p['a'], p['b'], rec_a, rec_b)
    allowed = {'open': {'unjoined'}, 'control': {'joined'}, 'published': {'joined', 'noted'}}
    if live not in allowed.get(p['status'], {'noted', 'unjoined'}):
        raise SystemExit(f"{p['id']}: status '{p['status']}' but eBL says '{live}'")
    if p['status'] in ('published', 'proposed') and not p['prior_work']:
        raise SystemExit(f"{p['id']}: '{p['status']}' needs its prior work cited")
    return live


def text_leads():
    """The pairs found from broken lines, strongest eBL status first, then known joins for comparison."""
    d, std = load(RESULTS_DIR, 'text_joins', 'leads.json'), load(RESULTS_DIR, 'text_joins', 'join_metrics.json')['lead_standard']
    path = os.path.join(VIEWER_DIR, 'lead_media.json')
    photos = load(path) if os.path.exists(path) else {}
    keep = ('a', 'b', 'left', 'rivals', 'rows')
    leads = []
    for group, rows in [(s, [x for x in d['leads'] if x['ebl_status'] == s]) for s in ('unjoined', 'noted', 'joined', 'unknown')] + [('known', d['known_joins'])]:
        for x in rows:
            pics = {f: photos[f] for f in (x['a'], x['b']) if f in photos}
            leads.append({**{k: x[k] for k in keep}, 'group': group, 'evidence': {'distinct_strong': int(x['evidence']['distinct_strong'])},
                          **({'photos': pics} if pics else {}), **({'notes': x['notes']} if x.get('notes') else {})})
    return {'checked': d['checked'], 'lead_standard': std, 'leads': leads}


def build_dataset():
    ebl = load(SEED_DIR, 'ebl_live_workbench.json')
    media = load(VIEWER_DIR, 'workbench_media.json')
    measured = load(RESULTS_DIR, 'workbench_measurements.json')
    cal = load(RESULTS_DIR, 'geometry_calibration.json')
    items = []
    for p in load(SEED_DIR, 'workbench_pairs.json')['pairs']:
        ra, rb = (ebl[ebl_client.bare(p[k])] for k in ('a', 'b'))
        live = check_status(p, ra, rb)
        m = media[p['id']]
        items.append({
            **p, 'kind': 'bench' if p['status'] == 'control' else KIND[p['claim']], 'sym': p['claim'], 'ebl_status': live,
            'ebl_a': {k: ra[k] for k in ('joins', 'notes', 'checked_at', 'atf')},
            'ebl_b': {k: rb[k] for k in ('joins', 'notes', 'checked_at', 'atf')},
            'media': m, 'measured': measured.get(p['id']) or {},
            'has_3d': 'mesh' in m, 'has_plates': 'img_obv' in m,
            'search_text': ' '.join([p['id'], p['a'], p['b'], p['cdli_a'], p['cdli_b'], p['title'], p['subtitle'],
                                     p['summary'], p['status'], ra['notes'], rb['notes']]).lower(),
        })
    items.sort(key=lambda it: STATUS_ORDER.index(it['status']))
    return {
        'items': items,
        'text': text_leads(),
        'stage1': load(RESULTS_DIR, 'v7_stage1_metrics.json'),
        'indirect': {k: v for k, v in load(V9_RESULTS, 'v9_indirect_benchmark_metrics.json').items() if k != 'oof_model_scores'},
        'geometry': {'n_joins': cal['n_joins'], 'n_mismatched': cal['n_mismatched'], 'pass_rate': cal['pass_rate'],
                     'n_two_piece': cal['n_two_piece'],
                     'measures': {k: {'auc': v['auc'], 'auc_ci95': v['auc_ci95']} for k, v in cal['measures'].items()}},
    }


STATUS_TEXT = {
    'open': 'Open leads (no join or note in eBL)', 'proposed': 'Proposed earlier by a scholar', 'related': 'Linked in eBL notes',
    'published': 'Already published', 'doubtful': 'Doubtful', 'refuted': 'Ruled out', 'control': 'Control (known join)'}


def catalogue(items):
    out = ['# Pair catalogue', '', 'Generated by `engine/build_unified_workbench.py` from `seed/workbench_pairs.json`. Do not edit by hand.', '',
           'These are computer suggestions. None has been checked against the tablets. `+` touching, `(+)` same tablet but not touching, `(~)` same scribe.']
    for st in STATUS_ORDER:
        group = [it for it in items if it['status'] == st]
        if group:
            out += ['', f'## {STATUS_TEXT[st]}']
        for it in group:
            out += ['', f"### {it['a']} {it['sym']} {it['b']}", '', f"{it['title']}. {it['subtitle']}. `{it['id']}`", '', it['summary'], '']
            out += [f'- For: {x}' for x in it['evidence_for']] + [f'- Against: {x}' for x in it['evidence_against']]
            out += [f'- Earlier work: {x}' for x in it['prior_work']]
            out += [f"- eBL checked {it['ebl_a']['checked_at'][:10]}"]
    return '\n'.join(out) + '\n'


def main():
    data = build_dataset()
    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
    with open(os.path.join(ENGINE_DIR, 'workbench_template.html'), encoding='utf-8') as f:
        html = f.read()
    assert html.count('__WORKBENCH_JSON__') == 1
    out = os.path.join(VIEWER_DIR, 'nineveh_workbench.html')
    with open(out, 'w', encoding='utf-8') as f:
        f.write(html.replace('__WORKBENCH_JSON__', payload))
    with open(os.path.join(ROOT, 'docs', 'DISCOVERIES_CATALOG.md'), 'w', encoding='utf-8') as f:
        f.write(catalogue(data['items']))
    print(f"{len(data['items'])} pairs -> {out}")


if __name__ == '__main__':
    main()
