"""
v9 indirect-join benchmark and model.

Question: given two fragments that do not touch, can the photo + text features tell a confirmed
same-tablet pair from a confirmed DIFFERENT-tablet pair (a parallel copy of the same text)?

What changed from the first version, and why:
  * At most MAX_PER_CLUSTER positives per joined tablet. One 17-piece tablet (K.8806+) used to
    supply 40 of 157 positives, so the score mostly described that tablet.
  * Museum-number features (same prefix, same lot) are NOT model inputs. 76% of positives and 27%
    of negatives shared a prefix, so they scored AUC 0.74 without looking at any clay.
  * The headline test compares positives with negatives that share a prefix, which is the situation
    in the real sweep.
  * Confidence intervals come from resampling whole tablets, not pairs.
  * The combination rule (plain average of LR and HGB) is fixed in advance, not picked on the test.
"""
import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import json
import os
import pickle
import random
import sqlite3
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import ebl_client
from common import img_path_for, load_bm_dims, load_ebl_cache, parse_lot
from stage2_precision_jigsaw_v8 import parse_atf_col_and_breaks
from scribe_fingerprint_v9 import (
    compute_indirect_pair_features, extract_atf_indirect_profile, extract_visual_fingerprint_v9
)

KUY_DB = f'{DATA_DIR}/kuyunjik.sqlite'
BENCH_JS = os.path.join(V9_RESULTS, 'indirect_gt_benchmark.json')
METRICS_JS = os.path.join(V9_RESULTS, 'v9_indirect_benchmark_metrics.json')
MODEL_PKL = os.path.join(V9_RESULTS, 'v9_indirect_model.pkl')
# Tied to the feature code version: bump when extract_visual_fingerprint_v9 changes.
FP_CACHE = os.path.join(WORK_DIR, 'v9_fingerprints_r2.pkl')

MAX_PER_CLUSTER = 3
MAX_CROSS_PREFIX_NEG = 45

COLOUR = ['ab_d', 'L_d', 'q_d', 'rev_ab', 'rev_L']
PATCH = ['obv_p_top3', 'obv_p_chamf', 'rev_p_top3', 'rev_p_chamf', 'obv_w_top3', 'rev_w_top3']
SHAPE = ['grain_r', 'hv_d', 'pitch_r', 'hole_compat', 'rev_state_match', 'th_d']
TEXT = ['ortho_d', 'ruling_d', 'n_dup', 'dup_frac', 'eae_day_ov', 'eae_disjoint']
NUMBER = ['same_pfx', 'same_lot150']
# +1: higher means more likely the same tablet; -1: higher means less likely
SIGN = {**{c: -1 for c in COLOUR + TEXT + SHAPE}, **{c: +1 for c in PATCH + NUMBER},
        'hole_compat': +1, 'rev_state_match': +1, 'eae_disjoint': +1}
MODEL_FEATURES = COLOUR + PATCH + SHAPE + TEXT
ABLATIONS = {
    'colour only': COLOUR,
    'patches only': PATCH,
    'text only': TEXT,
    'all photo features': COLOUR + PATCH + SHAPE,
    'photo + text (the model)': MODEL_FEATURES,
    'museum number only (not used)': NUMBER,
}


# ------------------------------------------------------------------ benchmark selection
def clusters(pairs):
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return find


def same_prefix(p):
    return parse_lot(p[0])[0] == parse_lot(p[1])[0]


def select_benchmark(bench, seed=0):
    """-> [(pair, label)], capped per joined tablet, with every same-prefix negative."""
    rng = random.Random(seed)
    pos = [tuple(p) for p in bench['bench_pos']]
    find = clusters(pos)
    rng.shuffle(pos)
    seen, keep = {}, []
    for p in pos:
        g = find(p[0])
        seen[g] = seen.get(g, 0) + 1
        if seen[g] <= MAX_PER_CLUSTER:
            keep.append(p)
    neg = [tuple(p) for p in bench['bench_neg_parallel']]
    rng.shuffle(neg)
    hard = [p for p in neg if same_prefix(p)]
    easy = [p for p in neg if not same_prefix(p)][:MAX_CROSS_PREFIX_NEG]
    return [(p, 1) for p in keep] + [(p, 0) for p in hard + easy]


# ------------------------------------------------------------------ features
_BM_DIMS = None


def _w_init():
    global _BM_DIMS
    _BM_DIMS = load_bm_dims()


def _w_ext(item):
    fid, cdli, atf_info, multi = item
    return fid, extract_visual_fingerprint_v9(fid, cdli, _BM_DIMS, atf_info, is_multi_joined=multi)


def load_fragments(fids):
    want = set(fids)
    conn = sqlite3.connect(KUY_DB)
    out = {f: {'cdli': c or '', 'atf': a or ''} for f, c, a in conn.execute('SELECT id, cdli, atf FROM fragments')
           if f in want}
    conn.close()
    return out


def fingerprints(fids, db, ebl, workers=4):
    """One code path and one cache for training, sweeps and the viewer."""
    fps = pickle.load(open(FP_CACHE, 'rb')) if os.path.exists(FP_CACHE) else {}
    jobs = [(f, db[f]['cdli'], parse_atf_col_and_breaks(db[f]['atf']), ebl_client.is_multi_piece(f, ebl.get(f)))
            for f in fids if f not in fps and f in db and os.path.exists(img_path_for(f, db[f]['cdli']))]
    if jobs:
        with ProcessPoolExecutor(max_workers=workers, initializer=_w_init) as ex:
            for fid, obj in ex.map(_w_ext, jobs, chunksize=4):
                if obj is not None:
                    fps[fid] = obj
        pickle.dump(fps, open(FP_CACHE, 'wb'))
    return fps


def fit_self_supervised_patch_metric(fps_train):
    """Whiten patch features by their within-tablet scatter. Uses no join labels."""
    diffs = [row - v['obv_patches'].mean(axis=0) for v in fps_train if len(v['obv_patches']) >= 2
             for row in v['obv_patches']]
    if len(diffs) < 40:
        return np.eye(36, dtype=np.float32)
    D = np.stack(diffs).astype(np.float64)
    vals, vecs = np.linalg.eigh(D.T @ D / len(D) + 0.035 * np.eye(36))
    return (vecs @ np.diag(1.0 / np.sqrt(np.maximum(vals, 1e-4))) @ vecs.T).astype(np.float32)


def project_patches(P, W):
    if len(P) == 0:
        return P
    Q = P @ W.T
    return Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-6)


def _top3(Pa, Pb, W):
    if len(Pa) == 0 or len(Pb) == 0:
        return None
    s = np.sort((project_patches(Pa, W) @ project_patches(Pb, W).T).ravel())[::-1]
    return float(s[:3].mean())


def pair_features(a, b, fps, profiles, W):
    va, vb = fps[a], fps[b]
    la, lb = parse_lot(a), parse_lot(b)
    pfx = int(la[0] == lb[0])
    lot = int(pfx and la[1] >= 0 and lb[1] >= 0 and abs(la[1] - lb[1]) <= 150)
    d = compute_indirect_pair_features(va, vb, profiles[a], profiles[b], same_pfx=pfx, same_lot150=lot)
    o = _top3(va['obv_patches'], vb['obv_patches'], W)
    d['obv_w_top3'] = o if o is not None else d['obv_p_top3']
    r = _top3(va['rev_patches'], vb['rev_patches'], W)
    d['rev_w_top3'] = r if r is not None else d['obv_w_top3'] * 0.92
    return d


def matrix(dicts, cols):
    return np.array([[d[c] for c in cols] for d in dicts], dtype=np.float32)


# ------------------------------------------------------------------ model
def fit_models(X, y, cols):
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.4, max_iter=1000)).fit(X, y)
    hgb = HistGradientBoostingClassifier(
        max_iter=140, max_depth=3, learning_rate=0.04, min_samples_leaf=14, l2_regularization=2.5,
        monotonic_cst=[SIGN[c] for c in cols], random_state=42).fit(X, y)
    return lr, hgb


def predict(models, X):
    """Average of the two models: a ranking score on this benchmark's class balance, NOT a probability of a join."""
    return 0.5 * models[0].predict_proba(X)[:, 1] + 0.5 * models[1].predict_proba(X)[:, 1]


def score_pairs(pairs, db_map, ebl, profiles, mdl, limits):
    """Score sweep candidates with the same features, cache and model as the benchmark."""
    fps = fingerprints(sorted({x[k] for x in pairs for k in ('a', 'b')}), db_map, ebl)
    out = []
    for it in pairs:
        a, b = it['a'], it['b']
        if a not in fps or b not in fps:
            continue
        d = pair_features(a, b, fps, profiles, mdl['W_patch'])
        if any(d[k] > hi for k, hi in limits['max'].items()) or any(d[k] < lo for k, lo in limits.get('min', {}).items()):
            continue
        out.append(dict(it, score_v9=round(float(predict(mdl['models'], matrix([d], mdl['fnames']))[0]), 4), v9_feats=d,
                        ga=db_map[a]['genres'] or 'UNCLASSIFIED', gb=db_map[b]['genres'] or 'UNCLASSIFIED',
                        lines_a=db_map[a]['n_lines'], lines_b=db_map[b]['n_lines'], script=db_map[a]['script']))
    return sorted(out, key=lambda x: -x['score_v9'])


def evaluate(y, s, groups, mask, n_boot=1000, seed=0):
    """AUC / AP / P@20 on `mask`, with a 95% interval from resampling whole tablets."""
    y, s, groups = y[mask], s[mask], groups[mask]
    idx = {g: np.where(groups == g)[0] for g in np.unique(groups)}
    keys = list(idx)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = np.concatenate([idx[keys[k]] for k in rng.integers(0, len(keys), len(keys))])
        if 0 < y[i].sum() < len(i):
            boots.append(roc_auc_score(y[i], s[i]))
    top = np.argsort(-s)[:20]
    return {'auc': round(float(roc_auc_score(y, s)), 3),
            'auc_ci95': [round(float(v), 3) for v in np.percentile(boots, [2.5, 97.5])],
            'ap': round(float(average_precision_score(y, s)), 3),
            'p20': round(float(y[top].mean()), 2),
            'base_rate': round(float(y.mean()), 2)}


def main():
    bench = json.load(open(BENCH_JS))
    data = select_benchmark(bench)
    fids = sorted({f for p, _ in data for f in p})
    ebl, db = load_ebl_cache(), load_fragments(fids)
    fps = fingerprints(fids, db, ebl)
    profiles = {f: extract_atf_indirect_profile(db[f]['atf']) for f in fids}
    # A pair eBL lists inside one DIRECT group is not an indirect positive.
    direct = {p for p, y in data if y and any(p[0] in g and p[1] in g for g in (ebl.get(p[0]) or {}).get('joins', []))}
    valid = [(p, y) for p, y in data if p not in direct and p[0] in fps and p[1] in fps]
    y = np.array([v for _, v in valid])
    find = clusters([p for p, _ in valid])
    groups = np.array([find(p[0]) for p, _ in valid])
    hard = np.array([bool(v) or same_prefix(p) for p, v in valid])      # positives + same-prefix negatives
    hard_pos_too = np.array([same_prefix(p) for p, _ in valid])         # both classes same-prefix
    print(f'{len(data)} selected, {len(direct)} direct pairs dropped, {len(valid)} with photos: '
          f'{y.sum()} same-tablet vs {(1 - y).sum()} parallel copies, {len(set(groups))} independent groups')

    oof = {k: np.zeros(len(valid)) for k in ABLATIONS}
    for tr, te in GroupKFold(5).split(y, y, groups):
        W = fit_self_supervised_patch_metric([fps[f] for f in {f for i in tr for f in valid[i][0]}])
        Dtr = [pair_features(*valid[i][0], fps, profiles, W) for i in tr]
        Dte = [pair_features(*valid[i][0], fps, profiles, W) for i in te]
        for name, cols in ABLATIONS.items():
            oof[name][te] = predict(fit_models(matrix(Dtr, cols), y[tr], cols), matrix(Dte, cols))

    metrics = {}
    for name, s in oof.items():
        metrics[name] = {'same_prefix_only': evaluate(y, s, groups, hard_pos_too),
                         'same_prefix_negatives': evaluate(y, s, groups, hard),
                         'all_pairs': evaluate(y, s, groups, np.ones(len(y), bool))}
        m = metrics[name]
        print(f"  {name:32s} same-prefix AUC {m['same_prefix_only']['auc']:.3f} {m['same_prefix_only']['auc_ci95']}"
              f"   all AUC {m['all_pairs']['auc']:.3f} {m['all_pairs']['auc_ci95']}  P@20 {m['all_pairs']['p20']}")

    W = fit_self_supervised_patch_metric(list(fps.values()))
    D = [pair_features(*p, fps, profiles, W) for p, _ in valid]
    pickle.dump({'fnames': MODEL_FEATURES, 'W_patch': W, 'models': fit_models(matrix(D, MODEL_FEATURES), y, MODEL_FEATURES)},
                open(MODEL_PKL, 'wb'))
    json.dump({
        'n_pos': int(y.sum()), 'n_neg_parallel': int((1 - y).sum()), 'n_groups': len(set(groups)),
        'n_pos_same_prefix': int((hard_pos_too & (y == 1)).sum()), 'n_neg_same_prefix': int((hard_pos_too & (y == 0)).sum()),
        'max_positives_per_tablet': MAX_PER_CLUSTER, 'metrics': metrics,
        'oof_model_scores': {'same_tablet': sorted(round(float(v), 3) for v in oof['photo + text (the model)'][y == 1]),
                             'parallel_copy': sorted(round(float(v), 3) for v in oof['photo + text (the model)'][y == 0])},
    }, open(METRICS_JS, 'w'), indent=1)


if __name__ == '__main__':
    main()
