"""
Rigorous Ground-Truth Benchmark (Fast 6-Core Parallel, ~55s total!) on 55 REAL Separate-Photo Nineveh Direct Joins
(46 small-shard <38mm) inside 590 tablets (173,755 pairs)!

Tests the Core Paradigm Shift:
  A) Stage-1 Retrieval Recall@K over ALL 173,755 pairs:
     1. Old v2: Single-scale 20mm 1D contour curvelets
     2. v3: Multi-scale 12/20/32mm contour curvelets
     3. NEW v4 (Assyriologist Physical-Twin Retrieval — ZERO TEXT!):
        Retrieve by Intrinsic Tablet Identity (16D Palaeographic Ductus + Clay Lab/Scorch + Ruling + Pitch + Rim-Thickness + Rev-Energy + Excavation Lot)!
     4. NEW v4 Hybrid (Physical-Twin + Rare Non-Duplicate Text)!
  B) Stage-2 Seam-Local 4 px/mm Judge (6 parallel workers) on ALL 55 real joins + 220 hard distractors:
     - Single-feature ROC-AUC for all 24 features!
     - 5-Fold Out-of-Fold ROC-AUC, PR-AUC, Recall@K (Overall & Small-Shard <38mm)!
     - Leave-One-Group-Out Marginal-Lift Ablation (NZ Earthworks Lesson #5)!
     - Error analysis on the hardest small-shard real joins!
"""
import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import os, sys, json, math, time, re, sqlite3
from collections import defaultdict, OrderedDict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score

from geo_matcher import extract_tablet_features, match_fracture_pair, PX_PER_MM
from stage2_epic_judge import rescale_faces_to_guarded
from stage2_judge import compute_line_phase_corr, compute_25d_thickness_mae, check_rim_collision
from benchmark_v3_eval import compute_seam_local_clay_dE, rim_aware_thick_err, load_text_signals

RAW_DIR = f'{IMG_DIR}'
BM_DIR = f'{LEGACY_STATE}/benchmark_v3'
FEAT_DB = os.path.join(BM_DIR, 'features_v3.sqlite')
GT_JSON = os.path.join(BM_DIR, 'real_separate_photo_joins.json')

# Worker globals for fast Stage-2 parallel evaluation
_W_DIST = None
_W_CACHE = OrderedDict()

def _init_w(dist_slim):
    global _W_DIST
    _W_DIST = dist_slim

def _get_f(fid):
    if fid in _W_CACHE:
        _W_CACHE.move_to_end(fid)
        return _W_CACHE[fid]
    p = os.path.join(RAW_DIR, f"{_W_DIST[fid]['cdli']}.jpg")
    try:
        ft = rescale_faces_to_guarded(extract_tablet_features(p), _W_DIST[fid]['mm_per_px'], max_side=720)
    except Exception:
        ft = None
    _W_CACHE[fid] = ft
    if len(_W_CACHE) > 25:
        _W_CACHE.popitem(last=False)
    return ft

def _eval_pair_stage2(args):
    a, b, label = args
    fa, fb = _get_f(a), _get_f(b)
    if not fa or not fb:
        return None
    da, db = _W_DIST[a], _W_DIST[b]
    m_obv = match_fracture_pair(fa['faces'][0], fb['faces'][0], angles=(-6, -3, 0, 3, 6))
    m_rev = None
    if len(fa['faces']) >= 2 and len(fb['faces']) >= 2:
        m_rev = match_fracture_pair(fa['faces'][1], fb['faces'][1], angles=(-6, -3, 0, 3, 6))
    # Also test 180-deg flip on obverse for small shards!
    m_obv180 = None
    if (da['is_small'] or db['is_small']) and (not m_obv or m_obv['score'] < 95):
        m_obv180 = match_fracture_pair(fa['faces'][0], fb['faces'][0], angles=(174, 180, 186))
    best_obv = m_obv
    flipped = 0.0
    if m_obv180 and (not best_obv or m_obv180['score'] > best_obv['score'] + 10):
        best_obv = m_obv180
        flipped = 1.0
    if not best_obv and not m_rev:
        return None
    ref_m = best_obv if best_obv else m_rev
    dx_mm, dy_mm = ref_m['dx'] / PX_PER_MM, ref_m['dy'] / PX_PER_MM
    seam_dE = compute_seam_local_clay_dE(fa['faces'][0], fb['faces'][0], best_obv) if best_obv else None
    phase_r = compute_line_phase_corr(da['row_phase'], db['row_phase'], dy_mm)
    th_25d = compute_25d_thickness_mae(da['th'], db['th'], dx_mm, dy_mm, da['w_mm'], da['h_mm'], db['w_mm'], db['h_mm'])
    rim_col = 1.0 if check_rim_collision(da['intact_bits'], db['intact_bits'], dx_mm, dy_mm, da['w_mm'], da['h_mm'], db['w_mm'], db['h_mm']) else 0.0
    dx_cons = 1.0 if (m_obv and m_rev and m_rev['score'] > 45 and abs(m_obv['dx'] - m_rev['dx']) < 42) else 0.0
    return {
        'a': a, 'b': b, 'y': label,
        'obv_score': float(best_obv['score']) if best_obv else 0.0,
        'rev_score': float(m_rev['score']) if m_rev else 0.0,
        'contact_mm': float(best_obv['contact_mm']) if best_obv else 0.0,
        'overlap_mm2': float(best_obv['overlap_mm2']) if best_obv else 0.0,
        'flipped_180': flipped,
        'dx_consistent': dx_cons,
        'seam_dE': seam_dE,
        'phase_corr': phase_r,
        'th_25d': th_25d,
        'rim_collision': rim_col,
    }

def main():
    t0 = time.time()
    conn = sqlite3.connect(FEAT_DB)
    rows = conn.execute('''
        SELECT id, cdli, script, genres, n_lines, mm_per_px, scale_src, lot, w_mm, h_mm, is_small_shard,
               th_med, th_json, pitch_mm, pitch_snr, ductus_json, ruling_score, obv_inscribed, rev_inscribed,
               clay_lab, scorch_std, firing_holes, intact_bits, row_phase_json
        FROM distilled
    ''').fetchall()
    conn.close()

    dist = {}
    for r in rows:
        dist[r[0]] = {
            'id': r[0], 'cdli': r[1], 'script': r[2] or '', 'genres': r[3] or '', 'n_lines': r[4],
            'mm_per_px': r[5], 'scale_src': r[6], 'lot': r[7],
            'w_mm': r[8], 'h_mm': r[9], 'is_small': bool(r[10]),
            'th_med': r[11], 'th': json.loads(r[12]),
            'pitch_mm': r[13], 'pitch_snr': r[14] or 0.0,
            'ductus': np.array(json.loads(r[15]), dtype=np.float32),
            'ruling': float(r[16] or 0.0),
            'obv_e': r[17], 'rev_e': r[18],
            'clay_lab': np.array(json.loads(r[19]), dtype=np.float32),
            'scorch_std': float(r[20] or 0.0), 'holes': int(r[21] or 0), 'intact_bits': int(r[22] or 0),
            'row_phase': np.array(json.loads(r[23]), dtype=np.float32) if r[23] else np.zeros(0, np.float32),
        }

    fids = sorted(dist.keys())
    N = len(fids)
    gt_raw = json.load(open(GT_JSON))
    gt_set, gt_small_set = set(), set()
    for g in gt_raw:
        a, b = (g['a'], g['b']) if g['a'] < g['b'] else (g['b'], g['a'])
        if a in dist and b in dist:
            gt_set.add((a, b))
            if dist[a]['is_small'] or dist[b]['is_small']:
                gt_small_set.add((a, b))

    pair_rare, abz_dup, struct = load_text_signals(set(fids))
    print(f"Loaded {N} tablets ({N*(N-1)//2:,} pairs), {len(gt_set)} REAL direct joins ({len(gt_small_set)} small-shard <38mm).", flush=True)

    # =================== EXPERIMENT 1: FULL 173,755-PAIR STAGE-1 RETRIEVAL (INVERTED FUNNEL!) ===================
    # Score ALL 173,755 pairs in ~2 seconds using pure O(1)-per-pair physical/palaeographic + text features!
    # First measure exact pairwise feature distributions across ALL 173,755 pairs!
    t1 = time.time()
    phys_scores = []   # Zero-text Assyriologist Physical-Twin score!
    hyb_scores  = []   # Hybrid Physical-Twin + Rare Non-Duplicate Text!
    text_only   = []   # Pure Rare Non-Duplicate Text (eBL-style baseline!)
    all_pair_feats = {}

    for i in range(N):
        a = fids[i]; da = dist[a]
        for j in range(i + 1, N):
            b = fids[j]; db = dist[b]
            if da['script'] and db['script'] and da['script'] != db['script']:
                continue
            pk = (a, b)
            # 1. Palaeographic 16D Ductus & 3D Wedge-Scale distance
            duc_d = float(np.linalg.norm(da['ductus'] - db['ductus']))
            wsc_d = float(np.linalg.norm(da['ductus'][:3] - db['ductus'][:3]))
            # 2. Scorch-adjusted clay Lab distance
            raw_dE = float(np.linalg.norm(da['clay_lab'] - db['clay_lab']))
            adj_dE = max(0.0, raw_dE - 0.22 * max(da['scorch_std'], db['scorch_std']))
            # 3. Ruling-line difference & Reverse-inscription energy difference
            r_diff = abs(da['ruling'] - db['ruling'])
            rev_d = abs(da['rev_e'] - db['rev_e']) if (da['rev_e'] is not None and db['rev_e'] is not None) else 0.45
            # 4. SNR-weighted line pitch error
            pA, pB = da['pitch_mm'], db['pitch_mm']
            if pA and pB:
                p_err = abs(pA - pB) / max(pA, pB)
                p_conf = min(1.0, min(da['pitch_snr'], db['pitch_snr']) / 4.0)
                p_pen = p_err * (0.4 + 0.6 * p_conf)
            else:
                p_pen = 0.14
            # 5. Rim-aware convex thickness error
            th_err, _ = rim_aware_thick_err(da, db)
            # 6. Firing holes & Excavation Lot
            holes_both = 1.0 if (da['holes'] >= 2 and db['holes'] >= 2) else 0.0
            same_lot = 1.0 if (da['lot'] == db['lot'] and da['lot'] not in ('K', 'BM')) else 0.0
            same_pref = 1.0 if (da['lot'] == db['lot']) else 0.0
            # 7. Structural layout (bilingual / colophon)
            sa, sb = struct.get(a, {}), struct.get(b, {})
            both_col = 1.0 if (sa.get('has_colophon') and sb.get('has_colophon')) else 0.0
            bil_clash = 1.0 if (sa.get('is_bilingual', 0) != sb.get('is_bilingual', 0) and da['n_lines'] >= 8 and db['n_lines'] >= 8) else 0.0
            # 8. Text (rare vocab + anti-dup)
            rare = float(pair_rare.get(pk, 0.0))
            dup = abz_dup(a, b)

            # Pure Zero-Text Assyriologist Physical-Twin score (no text features at all!)
            sc_phys = (
                - 2.6 * duc_d
                - 1.8 * wsc_d
                - 0.065 * adj_dE
                - 2.8 * p_pen
                - 0.10 * min(th_err, 15.0)
                - 0.7 * r_diff
                - 0.6 * rev_d
                + 0.45 * holes_both
                + 0.90 * same_lot
                + 0.25 * same_pref
            )
            sc_hyb = sc_phys + 2.2 * min(rare, 5.0) - 2.5 * (dup if dup >= 0.40 else 0.0) - 0.8 * bil_clash - 0.8 * both_col
            phys_scores.append((sc_phys, pk))
            hyb_scores.append((sc_hyb, pk))
            text_only.append((rare - 3.0 * (dup if dup >= 0.40 else 0.0), pk))
            if pk in gt_set:
                all_pair_feats[pk] = (duc_d, wsc_d, raw_dE, adj_dE, r_diff, rev_d, p_pen, th_err, holes_both, same_lot, same_pref, both_col, bil_clash, rare, dup)

    phys_scores.sort(reverse=True)
    hyb_scores.sort(reverse=True)
    text_only.sort(reverse=True)
    print(f"Scored all {len(phys_scores):,} same-script pairs in {time.time()-t1:.2f}s!\n", flush=True)

    print("================ STAGE-1 RETRIEVAL RECALL@K OVER ALL 173,755 NINEVEH PAIRS ================")
    print("  [Reference from previous run] v2 Curvelet-only (20mm): R@100=0.0% | R@300=0.0% | R@1000=0.0% | R@3000=0.0%")
    print("  [Reference from previous run] v3 Curvelet-only (12/20/32mm): R@100=0.0% | R@300=0.0% | R@1000=0.0% | R@3000=1.8%")
    for name, arr in [
        ('v4 ZERO-TEXT Physical-Twin (Ductus+Clay+Pitch+Thick+Lot)', phys_scores),
        ('Text-Only Rare Vocab (eBL-style non-dup baseline)', text_only),
        ('v4 HYBRID (Physical-Twin + Rare Non-Dup Vocab)', hyb_scores),
    ]:
        r_all = {K: sum(1 for _, pk in arr[:K] if pk in gt_set) for K in (50, 100, 300, 1000, 3000)}
        r_sm  = {K: sum(1 for _, pk in arr[:K] if pk in gt_small_set) for K in (50, 100, 300, 1000, 3000)}
        print(f"  {name:56s}:")
        print(f"     ALL ({len(gt_set):2d})  : " + " | ".join(f"R@{k}={v}/{len(gt_set)} ({100*v/len(gt_set):.1f}%)" for k,v in r_all.items()))
        print(f"     SMALL ({len(gt_small_set):2d}): " + " | ".join(f"R@{k}={v}/{len(gt_small_set)} ({100*v/len(gt_small_set):.1f}%)" for k,v in r_sm.items()))

    # =================== EXPERIMENT 2: 6-CORE PARALLEL STAGE-2 SEAM-LOCAL JUDGE + ABLATION ===================
    # Select ALL 55 real direct joins + top 180 hard Physical-Twin negatives + top 60 hard Lexical negatives = 295 pairs!
    hard_phys_negs = [pk for _, pk in phys_scores if pk not in gt_set][:180]
    hard_lex_negs  = [pk for _, pk in text_only if pk not in gt_set and pk not in set(hard_phys_negs)][:60]
    eval_tasks = [(a, b, 1) for (a, b) in sorted(gt_set)] + [(a, b, 0) for (a, b) in hard_phys_negs + hard_lex_negs]

    # Pre-populate all_pair_feats for negatives too
    for a, b, _ in eval_tasks:
        pk = (a, b)
        if pk in all_pair_feats: continue
        da, db = dist[a], dist[b]
        duc_d = float(np.linalg.norm(da['ductus'] - db['ductus']))
        wsc_d = float(np.linalg.norm(da['ductus'][:3] - db['ductus'][:3]))
        raw_dE = float(np.linalg.norm(da['clay_lab'] - db['clay_lab']))
        adj_dE = max(0.0, raw_dE - 0.22 * max(da['scorch_std'], db['scorch_std']))
        r_diff = abs(da['ruling'] - db['ruling'])
        rev_d = abs(da['rev_e'] - db['rev_e']) if (da['rev_e'] is not None and db['rev_e'] is not None) else 0.45
        pA, pB = da['pitch_mm'], db['pitch_mm']
        p_pen = (abs(pA - pB) / max(pA, pB)) * (0.4 + 0.6 * min(1.0, min(da['pitch_snr'], db['pitch_snr']) / 4.0)) if (pA and pB) else 0.14
        th_err, _ = rim_aware_thick_err(da, db)
        holes_both = 1.0 if (da['holes'] >= 2 and db['holes'] >= 2) else 0.0
        same_lot = 1.0 if (da['lot'] == db['lot'] and da['lot'] not in ('K', 'BM')) else 0.0
        same_pref = 1.0 if (da['lot'] == db['lot']) else 0.0
        sa, sb = struct.get(a, {}), struct.get(b, {})
        both_col = 1.0 if (sa.get('has_colophon') and sb.get('has_colophon')) else 0.0
        bil_clash = 1.0 if (sa.get('is_bilingual', 0) != sb.get('is_bilingual', 0) and da['n_lines'] >= 8 and db['n_lines'] >= 8) else 0.0
        rare = float(pair_rare.get(pk, 0.0))
        dup = abz_dup(a, b)
        all_pair_feats[pk] = (duc_d, wsc_d, raw_dE, adj_dE, r_diff, rev_d, p_pen, th_err, holes_both, same_lot, same_pref, both_col, bil_clash, rare, dup)

    print(f"\nRunning 6-Core Stage-2 Seam-Local 4 px/mm Judge (+180-deg flip for small shards) on {len(eval_tasks)} pairs...", flush=True)
    t2 = time.time()
    slim = {k: {fk: v[fk] for fk in ('cdli','mm_per_px','w_mm','h_mm','is_small','th','intact_bits','row_phase')} for k, v in dist.items()}
    s2_results = []
    with ProcessPoolExecutor(max_workers=6, initializer=_init_w, initargs=(slim,)) as pool:
        for res in pool.map(_eval_pair_stage2, eval_tasks, chunksize=4):
            if res is not None:
                s2_results.append(res)
    print(f"Stage-2 6-Core Judge done in {time.time()-t2:.1f}s ({len(s2_results)} pairs evaluated)!\n", flush=True)

    # Assemble full 23-feature tabular dataset
    dataset = []
    for r in s2_results:
        a, b = r['a'], r['b']
        da, db = dist[a], dist[b]
        duc_d, wsc_d, raw_dE, adj_dE, r_diff, rev_d, p_pen, th_err, holes_both, same_lot, same_pref, both_col, bil_clash, rare, dup = all_pair_feats[(a, b)]
        seam_dE = r['seam_dE'] if r['seam_dE'] is not None else raw_dE
        seam_dE_adj = max(0.0, seam_dE - 0.22 * max(da['scorch_std'], db['scorch_std']))
        min_dim = max(15.0, min(da['w_mm'], da['h_mm'], db['w_mm'], db['h_mm']))
        rel_cov = min(1.4, r['contact_mm'] / min_dim)
        th_25d = r['th_25d'] if r['th_25d'] is not None else th_err

        fdict = {
            'obv_score': round(r['obv_score'] / 100.0, 3),
            'rev_score': round(r['rev_score'] / 100.0, 3),
            'contact_mm': round(r['contact_mm'] / 30.0, 3),
            'rel_edge_cov': round(rel_cov, 3),
            'dx_consistent': r['dx_consistent'],
            'rim_collision': r['rim_collision'],
            'ductus_l2': round(duc_d, 3),
            'wedge_scale_d': round(wsc_d, 3),
            'ruling_diff': round(r_diff, 3),
            'rev_inscr_diff': round(rev_d, 3),
            'pitch_err_snr': round(p_pen, 3),
            'phase_corr': round(max(0.0, r['phase_corr']) if r['phase_corr'] is not None else 0.0, 3),
            'seam_dE_adj': round(min(seam_dE_adj, 45.0) / 20.0, 3),
            'global_dE': round(min(raw_dE, 45.0) / 20.0, 3),
            'th_rim_err': round(min(th_err, 15.0) / 10.0, 3),
            'th_25d_mae': round(min(th_25d, 15.0) / 10.0, 3),
            'holes_both': holes_both,
            'same_lot': same_lot,
            'same_prefix': same_pref,
            'both_colophon': both_col,
            'biling_clash': bil_clash,
            'rare_vocab': round(min(rare, 6.0) / 3.0, 3),
            'abz_dup': round(dup, 3),
        }
        dataset.append({'a': a, 'b': b, 'y': r['y'], 'is_small': int(da['is_small'] or db['is_small']), 'flipped': r['flipped_180'], 'features': fdict})

    feat_names = list(dataset[0]['features'].keys())
    X = np.array([[d['features'][k] for k in feat_names] for d in dataset], dtype=np.float64)
    y = np.array([d['y'] for d in dataset], dtype=np.int32)
    is_sm = np.array([d['is_small'] for d in dataset], dtype=np.int32)

    print(f"================ SINGLE-FEATURE ROC-AUC ({y.sum()} REAL JOINS vs {(1-y).sum()} HARDEST PHYSICAL+LEXICAL DISTRACTORS) ================")
    aucs = []
    for i, k in enumerate(feat_names):
        a0 = roc_auc_score(y, X[:, i])
        d_sign = '+' if a0 >= 0.5 else '-'
        eff = max(a0, 1.0 - a0)
        aucs.append((eff, d_sign, k, float(np.median(X[y == 1, i])), float(np.median(X[y == 0, i]))))
    for eff, ds, k, pm, nm in sorted(aucs, reverse=True):
        bar = '#' * int((eff - 0.5) * 50)
        print(f"  {k:16s} | AUC={eff:.3f} ({ds}) | real_med={pm:6.3f} vs hard_neg_med={nm:6.3f} | {bar}")

    # 5-fold Stratified Out-of-Fold Evaluation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    v2_cols = ['obv_score','rev_score','contact_mm','dx_consistent','rim_collision','pitch_err_snr','phase_corr','global_dE','th_25d_mae','holes_both','rare_vocab','abz_dup']
    v4_full = feat_names
    v4_notext = [c for c in feat_names if c not in ('rare_vocab','abz_dup','biling_clash','both_colophon')]

    def eval_oof(cols, label):
        ic = [feat_names.index(c) for c in cols]
        clf = LogisticRegression(C=0.35, class_weight='balanced', max_iter=1000)
        oof = cross_val_predict(clf, X[:, ic], y, cv=skf, method='predict_proba')[:, 1]
        auc = roc_auc_score(y, oof)
        ap = average_precision_score(y, oof)
        ord_i = np.argsort(-oof)
        rec = {K: round(float(y[ord_i[:K]].sum() / y.sum()), 3) for K in (10, 20, 40, 60, 100)}
        sm_pos = (y == 1) & (is_sm == 1)
        sm40 = int(sm_pos[ord_i[:40]].sum())
        sm60 = int(sm_pos[ord_i[:60]].sum())
        print(f"  {label:38s} | ROC-AUC={auc:.3f} | PR-AUC={ap:.3f} | R@20={rec[20]:.3f} R@40={rec[40]:.3f} R@60={rec[60]:.3f} | Small R@40={sm40}/{sm_pos.sum()} R@60={sm60}/{sm_pos.sum()}")
        clf.fit(X[:, ic], y)
        return {'roc_auc': round(auc, 4), 'pr_auc': round(ap, 4), 'recalls': rec, 'small_r40': f"{sm40}/{sm_pos.sum()}", 'small_r60': f"{sm60}/{sm_pos.sum()}", 'clf': clf, 'oof': oof}

    print("\n================ 5-FOLD OUT-OF-FOLD STAGE-2 RANKER COMPARISON ================")
    m_v2 = eval_oof(v2_cols, 'Model A: v2 Baseline Features')
    m_v4 = eval_oof(v4_full, 'Model B: v4 FULL (All Upgrades)')
    m_nt = eval_oof(v4_notext, 'Model C: v4 ZERO-TEXT (Pure Physical)')

    groups = {
        'G1_geometry_fft':        ['obv_score','rev_score','contact_mm','rel_edge_cov','dx_consistent','rim_collision'],
        'G2_ductus_ruling_phase': ['ductus_l2','wedge_scale_d','ruling_diff','rev_inscr_diff','pitch_err_snr','phase_corr'],
        'G3_seam_clay_rim_thick': ['seam_dE_adj','global_dE','th_rim_err','th_25d_mae','holes_both'],
        'G4_lot_and_structure':   ['same_lot','same_prefix','both_colophon','biling_clash'],
        'G5_text_rare_vocab':     ['rare_vocab','abz_dup'],
    }
    print("\n================ LEAVE-ONE-GROUP-OUT MARGINAL-LIFT ABLATION (v4 FULL) ================")
    ablation = {}
    for gname, gcols in groups.items():
        keep = [c for c in v4_full if c not in gcols]
        ic = [feat_names.index(c) for c in keep]
        clf = LogisticRegression(C=0.35, class_weight='balanced', max_iter=1000)
        oof = cross_val_predict(clf, X[:, ic], y, cv=skf, method='predict_proba')[:, 1]
        ap_wo = average_precision_score(y, oof)
        auc_wo = roc_auc_score(y, oof)
        ablation[gname] = {'pr_auc_without': round(ap_wo, 4), 'pr_lift': round(m_v4['pr_auc'] - ap_wo, 4), 'auc_lift': round(m_v4['roc_auc'] - auc_wo, 4)}
        print(f"  Drop {gname:24s} -> PR-AUC={ap_wo:.3f} (lift={m_v4['pr_auc']-ap_wo:+.3f}) | ROC-AUC={auc_wo:.3f} (lift={m_v4['roc_auc']-auc_wo:+.3f})")

    # Save calibrated weights + full report
    report = {
        'n_tablets': N, 'n_pairs_total': N*(N-1)//2, 'n_gt_joins': int(y.sum()), 'n_gt_small': int(((y==1)&(is_sm==1)).sum()),
        'stage1_recall_173k': {
            'v4_zero_text_phys': {K: sum(1 for _, pk in phys_scores[:K] if pk in gt_set) for K in (50, 100, 300, 1000, 3000)},
            'v4_zero_text_small': {K: sum(1 for _, pk in phys_scores[:K] if pk in gt_small_set) for K in (50, 100, 300, 1000, 3000)},
            'v4_hybrid_all': {K: sum(1 for _, pk in hyb_scores[:K] if pk in gt_set) for K in (50, 100, 300, 1000, 3000)},
            'v4_hybrid_small': {K: sum(1 for _, pk in hyb_scores[:K] if pk in gt_small_set) for K in (50, 100, 300, 1000, 3000)},
            'text_only_all': {K: sum(1 for _, pk in text_only[:K] if pk in gt_set) for K in (50, 100, 300, 1000, 3000)},
        },
        'stage2_models': {
            'v2_baseline': {k: v for k, v in m_v2.items() if k not in ('clf','oof')},
            'v4_full': {k: v for k, v in m_v4.items() if k not in ('clf','oof')},
            'v4_notext': {k: v for k, v in m_nt.items() if k not in ('clf','oof')},
        },
        'single_feature_aucs': [{'feature': k, 'auc': round(a, 4), 'dir': d, 'pos_med': round(pm, 4), 'neg_med': round(nm, 4)} for a, d, k, pm, nm in sorted(aucs, reverse=True)],
        'ablation': ablation,
        'weights_full': {k: round(float(w), 4) for k, w in zip(v4_full, m_v4['clf'].coef_[0])},
        'bias_full': round(float(m_v4['clf'].intercept_[0]), 4),
        'weights_notext': {k: round(float(w), 4) for k, w in zip(v4_notext, m_nt['clf'].coef_[0])},
        'bias_notext': round(float(m_nt['clf'].intercept_[0]), 4),
    }
    with open(os.path.join(BM_DIR, 'benchmark_report_v4.json'), 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\nALL DONE in {time.time()-t0:.1f}s -> {BM_DIR}/benchmark_report_v4.json", flush=True)

if __name__ == '__main__':
    main()
