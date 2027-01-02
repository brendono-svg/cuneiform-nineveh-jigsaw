#!/usr/bin/env python3
"""
Measure fragment pairs from their photographs, and say what each measurement is worth.

  python engine/measure_pairs.py calibrate    known joins vs mismatched pairs of the same fragments
                                              -> results/geometry_calibration.json
  python engine/measure_pairs.py workbench    the pairs shown in the viewer
                                              -> results/workbench_measurements.json

The jigsaw solver always returns its best fit, so "seam 17 mm, gap 0.5 mm" means nothing on its own.
`calibrate` shows how often two fragments that do NOT belong together score just as well.
"""
import json
import os
import sqlite3
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jigsaw_paths import DATA_DIR, RESULTS_DIR, SEED_DIR  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import ebl_client  # noqa: E402
import run_nineveh_v82_deep_resweep as V8  # noqa: E402
import scribe_fingerprint_v9 as FP  # noqa: E402
import train_benchmark_indirect_v9 as V9  # noqa: E402
from common import load_ebl_cache, parse_lot  # noqa: E402
from stage2_precision_jigsaw_v8 import parse_atf_col_and_breaks  # noqa: E402

CAL_JSON = os.path.join(RESULTS_DIR, 'geometry_calibration.json')
OUT_JSON = os.path.join(RESULTS_DIR, 'workbench_measurements.json')
PAIRS_JSON = os.path.join(SEED_DIR, 'workbench_pairs.json')
# measure -> +1 if larger should mean a better join
MEASURES = {'contig_mm': 1, 'rms_gap': -1, 'normal_oppose': 1, 'pitch_ratio': -1, 'seam_row_corr': 1,
            'ab_d': -1, 'L_d': -1, 'grain_r': -1}


# The photo of K.16457 already shows both pieces glued together, so there is no open break to fit.
PHOTO_ALREADY_JOINED = {('K.11957', 'K.16457')}


def _init():
    cv2.setNumThreads(1)
    V8._w_init()


def load_db():
    c = sqlite3.connect(os.path.join(DATA_DIR, 'kuyunjik.sqlite'))
    return {r[0]: {'cdli': r[1] or '', 'script': r[2] or '', 'atf': r[3] or ''}
            for r in c.execute('SELECT id, cdli, script, atf FROM fragments')}


def segment(fids, db, ebl):
    jobs = [(f, db[f]['cdli'], parse_atf_col_and_breaks(db[f]['atf']), ebl_client.is_multi_piece(f, ebl.get(f)))
            for f in fids if f in db]
    with ProcessPoolExecutor(4, initializer=_init) as ex:
        return {f: o for f, o in ex.map(V8._w_seg_bm_v82, jobs, chunksize=4) if o is not None}


def geometry(pairs, tabs):
    """[(a, b)] -> [dict or None]; None means the solver found no contact at all."""
    V8._TABS = tabs
    jobs = [(k, {'a': a, 'b': b, 'full_eval': True}) for k, (a, b) in enumerate(pairs)]
    out = [None] * len(pairs)
    with ProcessPoolExecutor(4, initializer=_init) as ex:
        for k, r in ex.map(V8._w_eval_v82, jobs, chunksize=4):
            if r is None:
                continue
            j, m, c = r['jig'], r['row_m'], r['clay_m']
            out[k] = {
                'mode': j['mode'], 'contig_mm': round(float(j['contig_mm']), 1), 'rms_gap': round(float(j['rms_gap']), 2),
                'normal_oppose': round(float(j['normal_oppose']), 2),
                'pitch_a': tabs[pairs[k][0]]['vis_pitch'] or None, 'pitch_b': tabs[pairs[k][1]]['vis_pitch'] or None,
                'pitch_ratio': m['pitch_ratio'], 'pitch_source': m['pitch_source'],
                # 0.0 exactly is the solver's "could not compare rows", not a measured zero
                'seam_row_corr': m['seam_row_corr'] if (j['is_horiz'] and m['seam_row_corr'] != 0.0) else None,
                'ab_d': c['ab_d'], 'L_d': c['L_d'], 'grain_r': c['grain_r'],
                'caliper_th_a': tabs[pairs[k][0]]['th_mm'] or None, 'caliper_th_b': tabs[pairs[k][1]]['th_mm'] or None,
                'fails': r['fails'],
            }
    return out


def fast_auc(p, n):
    p, n = np.asarray(p, float)[:, None], np.asarray(n, float)[None, :]
    return float((p > n).mean() + 0.5 * (p == n).mean())


def calibrate(n_null=300):
    db, ebl = load_db(), load_ebl_cache()
    joins = [(r['a'], r['b']) for r in json.load(open(os.path.join(RESULTS_DIR, 'real_separate_photo_joins.json')))]
    joins = [p for p in joins if p not in PHOTO_ALREADY_JOINED]
    find = V9.clusters(joins)
    tabs = segment(sorted({f for p in joins for f in p}), db, ebl)
    pos = [p for p in joins if p[0] in tabs and p[1] in tabs]
    ids = sorted({f for p in pos for f in p})
    rng = np.random.default_rng(0)
    null = [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:]
            if find(a) != find(b) and db[a]['script'] == db[b]['script']]
    null = [null[k] for k in rng.choice(len(null), min(n_null, len(null)), replace=False)]
    print(f'{len(pos)}/{len(joins)} known joins have usable photos; {len(null)} mismatched pairs')
    gp, gn = geometry(pos, tabs), geometry(null, tabs)
    # Only a join of exactly two pieces is certain to touch. In larger groups two members may be neighbours of a third.
    two = {p for p in pos if any(len(g) == 2 and p[0] in g and p[1] in g for g in (ebl.get(p[0]) or {}).get('joins', []))}
    groups = [find(a) for a, _ in pos]
    out = {'n_two_piece': len(two), 'n_joins': len(pos), 'n_mismatched': len(null), 'measures': {}}
    geo_fail = ('SHORT', 'GAP', 'LOCK')
    for name, test in {
        'geometry limits only (seam, gap, lock)': lambda f: not any(x.startswith(geo_fail) for x in f),
        'all gates': lambda f: not f,
    }.items():
        out.setdefault('pass_rate', {})[name] = {
            'joins': round(float(np.mean([g is not None and test(g['fails']) for g in gp])), 3),
            'mismatched': round(float(np.mean([g is not None and test(g['fails']) for g in gn])), 3)}
        print(name, out['pass_rate'][name])
    for m, sign in MEASURES.items():
        p = [g[m] for g in gp if g and g[m] is not None]
        n = [g[m] for g in gn if g and g[m] is not None]
        auc = fast_auc(np.array(p) * sign, np.array(n) * sign) if p and n else None
        rng = np.random.default_rng(0)
        by_group = {}
        for q, g, v in zip(pos, groups, gp):
            if v and v[m] is not None:
                by_group.setdefault(g, []).append(sign * v[m])
        keys = list(by_group)
        boots = []
        for _ in range(1000):
            bp = [v for k in rng.integers(0, len(keys), len(keys)) for v in by_group[keys[k]]]
            bn = rng.choice(n, len(n)) * sign
            boots.append(fast_auc(bp, bn))
        p2 = [v[m] for q, v in zip(pos, gp) if q in two and v and v[m] is not None]
        auc2 = fast_auc(np.array(p2) * sign, np.array(n) * sign) if len(p2) >= 5 else None
        out['measures'][m] = {'better': 'higher' if sign > 0 else 'lower', 'auc': round(auc, 3) if auc else None,
                              'auc_ci95': [round(float(v), 3) for v in np.percentile(boots, [2.5, 97.5])],
                              'auc_two_piece': round(auc2, 3) if auc2 else None, 'n_joins_measured': len(p),
                              'joins': sorted(p), 'mismatched': sorted(n)}
        print(f"  {m:14s} AUC {auc:.3f} {out['measures'][m]['auc_ci95']} two-piece {out['measures'][m]['auc_two_piece']}  n={len(p)}/{len(n)}  median {np.median(p):.2f} vs {np.median(n):.2f}")
    json.dump(out, open(CAL_JSON, 'w'), indent=None, separators=(',', ':'))


def chance(cal, name, value):
    """Share of mismatched pairs that score at least this well on one measure."""
    if value is None:
        return None
    n = np.array(cal['measures'][name]['mismatched'])
    return round(float((n >= value).mean() if MEASURES[name] > 0 else (n <= value).mean()), 3)


def workbench():
    db, ebl, cal = load_db(), load_ebl_cache(), json.load(open(CAL_JSON))
    spec = json.load(open(PAIRS_JSON))['pairs']
    pairs = [(ebl_client.bare(p['a']), ebl_client.bare(p['b'])) for p in spec]
    fids = sorted({f for p in pairs for f in p})
    tabs = segment(fids, db, ebl)
    touching = [k for k, p in enumerate(spec) if p['measure_fit'] and pairs[k][0] in tabs and pairs[k][1] in tabs]
    geo = dict(zip(touching, geometry([pairs[k] for k in touching], tabs)))
    mdl = V9.pickle.load(open(V9.MODEL_PKL, 'rb'))
    oof = json.load(open(V9.METRICS_JS))['oof_model_scores']
    fps = V9.fingerprints(fids, db, ebl)
    prof = {f: FP.extract_atf_indirect_profile(db[f]['atf']) for f in fids if f in db}
    out = {}
    for k, p in enumerate(spec):
        a, b = pairs[k]
        r = {'geometry': None, 'photo': None, 'missing_photo': [f for f in (a, b) if f not in tabs]}
        g = geo.get(k)
        if g:
            r['geometry'] = dict(g, chance={m: chance(cal, m, g[m]) for m in MEASURES})
        if a in fps and b in fps:
            d = V9.pair_features(a, b, fps, prof, mdl['W_patch'])
            s = float(V9.predict(mdl['models'], V9.matrix([d], mdl['fnames']))[0])
            r['photo'] = {
                'score': round(s, 2),
                'parallel_copies_scoring_higher': round(float((np.array(oof['parallel_copy']) >= s).mean()), 2),
                'true_pairs_scoring_higher': round(float((np.array(oof['same_tablet']) >= s).mean()), 2),
                'ab_d': d['ab_d'], 'L_d': d['L_d'], 'patch_similarity': d['obv_p_chamf'],
                'pitch_ratio': round(float(d['pitch_r']), 2) if FP.pitch_ratio(fps[a], fps[b])[0] else None,
                'shared_lines': d['n_dup'],
                'same_prefix': bool(parse_lot(a)[0] == parse_lot(b)[0]),
            }
        out[p['id']] = r
        print(p['id'], json.dumps(r)[:230])
    json.dump(out, open(OUT_JSON, 'w'), indent=1)


if __name__ == '__main__':
    {'calibrate': calibrate, 'workbench': workbench}[sys.argv[1]]()
