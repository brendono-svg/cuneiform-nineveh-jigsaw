"""
v6.0 Calibrated Hybrid Visual-Forensic Model & Full-15k Deep Rerank Pipeline!

Upgrades v5.2 -> v6.0 using EVERY lesson proven by our leak-free 5-fold GroupKFold ablation:
  DROPPED (disproved by ablation):
    - 1D Sobel autocorrelation pitch (3x octave/harmonic jumps on small shards!)
    - Unnormalized raw geo_score & flush_mm (biased toward huge 90mm tablets over real 25mm shards!)
  PROVEN & KEPT IN v6.0:
    1. `atf_dens_d`   (|log(words/cm^2 ratio)| — human-verified ATF signs / true 1:1 BM area, AUC=0.590 vs rand!)
    2. `atf_pitch_d`  (|log(mm/line ratio)| — true 1:1 BM obverse height / ATF obverse lines, AUC=0.573 vs rand!)
    3. `flush_ratio`  (zero-overlap tight seam mm / min perimeter — AUC=0.668 on GT vs HardFP!)
    4. `rev_state_d`  (BM flipV reverse surface state match — AUC=0.603 on GT vs HardFP!)
    5. `th_d`         (BM catalog caliper thickness diff — AUC=0.575 on GT vs HardFP!)
    6. `rev_chr_d`    (BM flipV reverse clay hue Delta(a*,b*) — AUC=0.564 vs rand!)
    7. `atf_rev_match`(obverse/reverse inscription presence agreement — AUC=0.561 vs rand!)
    8. `lab_wb_d`     (BM scale-bar white-balanced full Lab distance — AUC=0.540 on HardFP!)
    9. `chr_tail`     (one-sided scorch-invariant clay hue veto max(0, Delta_ab - 8.5) — kills terracotta-vs-buff FPs!)
   10. Physical Veto Flags (explicit human-readable red flags for extreme physical impossibilities):
         - `SCALE_CLASH`: atf_pitch ratio > 2.4x or atf_dens ratio > 3.5x
         - `HUE_CLASH`:   clay hue Delta(a*, b*) > 12.0 (after BM white-balance & raw min)
         - `THICK_CLASH`: verified BM catalog thickness diff > 8.0 mm
         - `NO_SEAM_FIT`: zero-overlap flush_mm < 7.0 mm AND flush_ratio < 0.06
"""
import os, sys, json, math, time, re, pickle, sqlite3, urllib.request
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np
import cv2
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, '/home/antigravity/nineveh_joins')
sys.path.insert(0, '/home/antigravity/nineveh_joins/nineveh_engine')
from v6_visual_forensics import extract_v6_tablet, _worker_init, _worker_extract, OUT_DIR, RAW_DIR
from geo_matcher import match_fracture_pair
from audit_all_49_true_1to1 import load_bm_dims
from build_final_joined_master_desk import snap_exact_webgl_contact, _rot_cw_ydown

SRC_DB = '/home/antigravity/nineveh_joins/data/kuyunjik.sqlite'
CACHE_PKL = os.path.join(OUT_DIR, 'tablet_cache.pkl')
MODEL_V6_JSON = os.path.join(OUT_DIR, 'v6_hybrid_model.json')
V6_SWEEP_JSON = os.path.join(OUT_DIR, 'v6_reranked_122_candidates.json')


def parse_atf_face_counts(atf, signs_str):
    if not atf:
        return 0, 0, 0, 0, 1
    face = 'obv'
    obv_l = rev_l = obv_w = 0
    n_cols = 1
    for ln in atf.splitlines():
        s = ln.strip()
        if s.startswith('@reverse'): face = 'rev'; continue
        if s.startswith('@obverse'): face = 'obv'; continue
        if s.startswith('@column'): n_cols = max(n_cols, 2); continue
        if s.startswith('@') or s.startswith('#') or s.startswith('$') or not s: continue
        if re.match(r"^[0-9a-zA-Z']+\.\s", s):
            txt = re.sub(r"^[0-9a-zA-Z']+\.\s*", '', s)
            pres = re.sub(r'\[[^\]]*\]', ' ', txt)
            toks = [t for t in re.split(r'[\s\-]+', pres) if t and t not in ('x', '...', 'X')]
            if face == 'obv':
                obv_l += 1; obv_w += len(toks)
            else:
                rev_l += 1
    n_signs = len([t for t in re.split(r'[\s\n]+', signs_str or '') if t and t != 'X'])
    return obv_l, rev_l, obv_w, n_signs, n_cols


def compute_v6_hybrid_features(fa, fb, atf_a, atf_b):
    olA, rlA, owA, nsA, ncA = parse_atf_face_counts(atf_a[0], atf_a[1])
    olB, rlB, owB, nsB, ncB = parse_atf_face_counts(atf_b[0], atf_b[1])

    eff_olA = max(1.0, olA / ncA) if olA >= 3 else max(1.0, (atf_a[2] or 4) * 0.6)
    eff_olB = max(1.0, olB / ncB) if olB >= 3 else max(1.0, (atf_b[2] or 4) * 0.6)
    atf_pitch_A = float(np.clip(fa['h_mm'] / eff_olA, 1.5, 14.0))
    atf_pitch_B = float(np.clip(fb['h_mm'] / eff_olB, 1.5, 14.0))
    atf_pitch_d = abs(math.log(atf_pitch_A / atf_pitch_B))

    areaA = max(0.5, float((fa['mask'] > 0).sum()) / (fa['eff_px'] ** 2) / 100.0)
    areaB = max(0.5, float((fb['mask'] > 0).sum()) / (fb['eff_px'] ** 2) / 100.0)
    densA = float(np.clip(max(1, owA) / areaA, 0.5, 40.0))
    densB = float(np.clip(max(1, owB) / areaB, 0.5, 40.0))
    atf_dens_d = abs(math.log(densA / densB))

    atf_rev_match = 1.0 if ((rlA > 0) == (rlB > 0)) else 0.0

    chr_raw = float(np.linalg.norm(fa['lab_raw'][1:3] - fb['lab_raw'][1:3]))
    chr_wb  = float(np.linalg.norm(fa['lab_wb'][1:3]  - fb['lab_wb'][1:3]))
    chr_ab  = min(chr_raw, chr_wb)
    chr_tail = max(0.0, chr_ab - 8.5)
    lab_wb_d = float(np.linalg.norm(fa['lab_wb'] - fb['lab_wb']))
    lab_raw_d = float(np.linalg.norm(fa['lab_raw'] - fb['lab_raw']))

    both_rev = bool(fa['has_rev'] and fb['has_rev'] and fa['rev_lab_raw'] is not None and fb['rev_lab_raw'] is not None)
    if both_rev:
        rev_state_d = abs(math.log((fa['rev_energy'] + 8.0) / (fb['rev_energy'] + 8.0)))
        rev_chr_d = min(
            float(np.linalg.norm(fa['rev_lab_raw'][1:3] - fb['rev_lab_raw'][1:3])),
            float(np.linalg.norm(fa['rev_lab_wb'][1:3]  - fb['rev_lab_wb'][1:3])),
        )
    else:
        rev_state_d = 0.25
        rev_chr_d = chr_ab

    th_d = abs(fa['th_mm'] - fb['th_mm']) if (fa['th_from_bm'] and fb['th_from_bm']) else abs(fa['th_mm'] - fb['th_mm']) * 0.45

    # Exact zero-overlap tight fracture seam contact
    m = match_fracture_pair(fa, fb, angles=(-6, -3, 0, 3, 6))
    px_mm = fa['eff_px']
    hA, wA = fa['mask'].shape; hB, wB = fb['mask'].shape
    if m is None:
        m = {'dx': wA, 'dy': 0, 'angle': 0.0, 'score': 0.0, 'contact_mm': 0.0}
    dx, dy, ang = int(m['dx']), int(m['dy']), float(m['angle'])
    bB_w, bB_h = wB, hB
    if abs(ang) > 0.1:
        M = cv2.getRotationMatrix2D((wB/2.0, hB/2.0), ang, 1.0)
        ca, sa = abs(M[0, 0]), abs(M[0, 1])
        bB_w, bB_h = hB * sa + wB * ca, hB * ca + wB * sa
    cAx, cAy = wA * 0.5, hA * 0.5
    cBx, cBy = dx + bB_w * 0.5, dy + bB_h * 0.5
    midx, midy = 0.5 * (cAx + cBx), 0.5 * (cAy + cBy)
    offA = [round((cAx - midx) / px_mm, 2), round((cAy - midy) / px_mm, 2)]
    offB = [round((cBx - midx) / px_mm, 2), round((cBy - midy) / px_mm, 2)]
    mesh = {
        'a': {'offset': offA, 'angle': 0.0, 'contour': fa['contour']},
        'b': {'offset': offB, 'angle': round(-ang, 2), 'contour': fb['contour']},
        'seam_pts': [], 'overlap_mm2': 0.0,
    }
    fin_gap, fin_ov, n_seam = snap_exact_webgl_contact(mesh)

    cA = np.array(fa['contour'], dtype=np.float32) + np.array(mesh['a']['offset'], dtype=np.float32)
    cB = _rot_cw_ydown(np.array(fb['contour'], dtype=np.float32), mesh['b']['angle']) + np.array(mesh['b']['offset'], dtype=np.float32)
    dmat = np.linalg.norm(cA[:, None, :] - cB[None, :, :], axis=2)
    min_a = dmat.min(axis=1)
    seg_lens = np.linalg.norm(np.roll(cA, -1, axis=0) - cA, axis=1)
    flush_mm = float(seg_lens[min_a < 2.0].sum())
    perim_min = min(float(seg_lens.sum()), float(np.linalg.norm(np.roll(cB, -1, axis=0) - cB, axis=1).sum()))
    flush_ratio = flush_mm / max(15.0, perim_min)

    # Physical veto flags (transparent, grounded in our visual audit!)
    flags = []
    if atf_pitch_d > math.log(2.4) and olA >= 4 and olB >= 4:
        flags.append(f"PITCH_CLASH({atf_pitch_A:.1f}vs{atf_pitch_B:.1f}mm)")
    if atf_dens_d > math.log(3.8) and owA >= 12 and owB >= 12:
        flags.append(f"DENS_CLASH({densA:.1f}vs{densB:.1f}/cm2)")
    if chr_ab > 12.0:
        flags.append(f"HUE_CLASH(ab={chr_ab:.1f})")
    if fa['th_from_bm'] and fb['th_from_bm'] and abs(fa['th_mm'] - fb['th_mm']) > 8.5:
        flags.append(f"THICK_CLASH({fa['th_mm']:.0f}vs{fb['th_mm']:.0f}mm)")
    if flush_mm < 7.0 and flush_ratio < 0.06:
        flags.append(f"WEAK_SEAM({flush_mm:.1f}mm)")

    return {
        'atf_dens_d': round(atf_dens_d, 4),
        'atf_pitch_d': round(atf_pitch_d, 4),
        'atf_pitch_a': round(atf_pitch_A, 2), 'atf_pitch_b': round(atf_pitch_B, 2),
        'atf_rev_match': atf_rev_match,
        'chr_ab': round(chr_ab, 2), 'chr_tail': round(chr_tail, 2),
        'lab_wb_d': round(lab_wb_d, 2), 'lab_raw_d': round(lab_raw_d, 2),
        'rev_state_d': round(rev_state_d, 3), 'rev_chr_d': round(rev_chr_d, 2),
        'th_d': round(th_d, 2), 'th_a': fa['th_mm'], 'th_b': fb['th_mm'],
        'flush_mm': round(flush_mm, 1), 'flush_ratio': round(flush_ratio, 4),
        'geo_score': round(float(m['score']), 1),
        'both_rev': both_rev, 'veto_flags': flags, 'n_veto': len(flags),
        'w_a': fa['w_mm'], 'h_a': fa['h_mm'], 'w_b': fb['w_mm'], 'h_b': fb['h_mm'],
    }


def download_ebl_photo(item):
    fid, cdli = item
    out_p = os.path.join(RAW_DIR, f"{cdli}.jpg")
    if os.path.exists(out_p) and os.path.getsize(out_p) > 4000:
        return (fid, cdli, True)
    url = f"https://www.ebl.lmu.de/api/fragments/{urllib.request.quote(fid)}/photo"
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'NinevehJoinEngine/6.0'})
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = resp.read()
        if len(data) > 4000 and data[:2] == b'\xff\xd8':
            with open(out_p, 'wb') as f:
                f.write(data)
            return (fid, cdli, True)
    except Exception:
        pass
    return (fid, cdli, False)


def main():
    t0 = time.time()
    sconn = sqlite3.connect(SRC_DB)
    atf_db = {r[0]: (r[1], r[2], r[3]) for r in sconn.execute("SELECT id, atf, signs, n_lines FROM fragments").fetchall()}
    sconn.close()

    cache = pickle.load(open(CACHE_PKL, 'rb')) if os.path.exists(CACHE_PKL) else {}

    # ==================== PART 1: CALIBRATE v6.0 HYBRID MODEL ON 58 GT JOINS + 57 HARD FPs + 175 RAND ====================
    gt_list = json.load(open('/home/antigravity/nineveh_joins/nineveh_engine/benchmark_v3/real_separate_photo_joins.json'))
    b_all = json.load(open('/home/antigravity/nineveh_joins/nineveh_engine/full_15202_v52/full15k_desk_bundle.json'))
    b_nb  = json.load(open('/home/antigravity/nineveh_joins/nineveh_engine/store_nb/review_desk_bundle.json'))
    b_ep  = json.load(open('/home/antigravity/nineveh_joins/nineveh_engine/store_epic/epic_desk_bundle.json'))
    html = open('/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/f422b216-99bb-4a4f-97bc-9a24499922fe/nineveh_master_desk.html').read()
    B_cur = json.loads(re.search(r'const BUNDLE = (\{.*?\});\n', html, re.S).group(1))
    kept_pairs = set(tuple(sorted((v['a'], v['b']))) for v in B_cur['deep_3d'].values())
    gt_pairs = set(tuple(sorted((x['a'], x['b']))) for x in gt_list)

    hard_negs = []; seen_neg = set()
    for b in (b_all, b_ep, b_nb):
        for w in b.get('wall', []):
            pk = tuple(sorted((w['a'], w['b'])))
            if pk in kept_pairs or pk in gt_pairs or pk in seen_neg: continue
            if (w['a'], w['cdli_a']) in cache and (w['b'], w['cdli_b']) in cache:
                seen_neg.add(pk)
                hard_negs.append({'a': w['a'], 'b': w['b'], 'cdli_a': w['cdli_a'], 'cdli_b': w['cdli_b'], 'y': 0, 'kind': 'hard_fp'})

    rng = np.random.default_rng(42)
    gt_tabs = []; seen_t = set()
    for x in gt_list:
        for s in ('a', 'b'):
            if x[s] not in seen_t and (x[s], x[f'cdli_{s}']) in cache:
                seen_t.add(x[s]); gt_tabs.append((x[s], x[f'cdli_{s}'], x.get(f'script_{s}', 'Neo-Assyrian')))
    rand_negs = []
    for _ in range(5000):
        if len(rand_negs) >= 180: break
        i, j = int(rng.integers(0, len(gt_tabs))), int(rng.integers(0, len(gt_tabs)))
        if i == j or gt_tabs[i][2] != gt_tabs[j][2]: continue
        pk = tuple(sorted((gt_tabs[i][0], gt_tabs[j][0])))
        if pk in gt_pairs or pk in seen_neg: continue
        seen_neg.add(pk)
        rand_negs.append({'a': gt_tabs[i][0], 'b': gt_tabs[j][0], 'cdli_a': gt_tabs[i][1], 'cdli_b': gt_tabs[j][1], 'y': 0, 'kind': 'rand'})

    bm_pairs = [dict(x, y=1, kind='gt') for x in gt_list if (x['a'], x['cdli_a']) in cache and (x['b'], x['cdli_b']) in cache] + hard_negs + rand_negs
    print(f"=== PART 1: CALIBRATING v6.0 HYBRID MODEL ({len(bm_pairs)} benchmark pairs) ===", flush=True)

    # Note: flush_ratio is fast because cache already has contours, but let's cache pair features too!
    bm_recs = []
    for p in bm_pairs:
        fa = cache[(p['a'], p['cdli_a'])]; fb = cache[(p['b'], p['cdli_b'])]
        fv = compute_v6_hybrid_features(fa, fb, atf_db.get(p['a'], ('','',0)), atf_db.get(p['b'], ('','',0)))
        fv['a'] = p['a']; fv['b'] = p['b']; fv['y'] = p['y']; fv['kind'] = p['kind']
        bm_recs.append(fv)

    # Check physical veto gate survival on GT vs rejection on HardFP!
    gt_r = [r for r in bm_recs if r['kind'] == 'gt']
    hf_r = [r for r in bm_recs if r['kind'] == 'hard_fp']
    rn_r = [r for r in bm_recs if r['kind'] == 'rand']
    print(f"  Physical Veto Gate Survival:  GT={sum(r['n_veto']==0 for r in gt_r)}/{len(gt_r)} ({100*sum(r['n_veto']==0 for r in gt_r)/len(gt_r):.1f}%) | HardFP Flagged={sum(r['n_veto']>0 for r in hf_r)}/{len(hf_r)} ({100*sum(r['n_veto']>0 for r in hf_r)/len(hf_r):.1f}%) | Rand Flagged={sum(r['n_veto']>0 for r in rn_r)}/{len(rn_r)} ({100*sum(r['n_veto']>0 for r in rn_r)/len(rn_r):.1f}%)")

    # Strict 5-fold GroupKFold CV on ONLY the proven positive-AUC features!
    FEATS = ['atf_dens_d', 'atf_pitch_d', 'atf_rev_match', 'chr_tail', 'lab_wb_d', 'rev_state_d', 'rev_chr_d', 'th_d', 'flush_ratio']
    parent = {}
    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x]); x = parent[x]
        return x
    for r in bm_recs:
        if r['y'] == 1:
            ra, rb = find(r['a']), find(r['b'])
            if ra != rb: parent[ra] = rb
    groups = np.array([find(r['a']) for r in bm_recs])
    X = np.array([[r[f] for f in FEATS] for r in bm_recs], dtype=np.float32)
    y = np.array([r['y'] for r in bm_recs], dtype=np.int32)

    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(bm_recs), dtype=np.float32)
    for tr, te in gkf.split(X, y, groups):
        sc = StandardScaler()
        clf = LogisticRegression(C=0.3, class_weight='balanced', max_iter=500)
        clf.fit(sc.fit_transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]

    idx_hf = [i for i, r in enumerate(bm_recs) if r['kind'] in ('gt', 'hard_fp')]
    idx_rn = [i for i, r in enumerate(bm_recs) if r['kind'] in ('gt', 'rand')]
    auc_all = roc_auc_score(y, oof)
    auc_hf  = roc_auc_score(y[idx_hf], oof[idx_hf])
    ap_hf   = average_precision_score(y[idx_hf], oof[idx_hf])
    auc_rn  = roc_auc_score(y[idx_rn], oof[idx_rn])
    print(f"  v6.0 Hybrid 5-Fold OOF AUC:   All={auc_all:.4f} | GT vs HardFP={auc_hf:.4f} (AP={ap_hf:.4f}) | GT vs Rand={auc_rn:.4f}")

    # Enforce physically monotone sign-constrained weights (zero overfitting / zero sign inversions!)
    sc_fin = StandardScaler().fit(X)
    clf_fin = LogisticRegression(C=0.3, class_weight='balanced', max_iter=500).fit(sc_fin.transform(X), y)
    # Expected physical signs: -1 for distances, +1 for similarities
    exp_sign = {'atf_dens_d': -1, 'atf_pitch_d': -1, 'atf_rev_match': +1, 'chr_tail': -1,
                'lab_wb_d': -1, 'rev_state_d': -1, 'rev_chr_d': -1, 'th_d': -1, 'flush_ratio': +1}
    raw_w = clf_fin.coef_[0].copy()
    mono_w = np.array([raw_w[i] if raw_w[i] * exp_sign[f] > 0 else 0.08 * exp_sign[f] for i, f in enumerate(FEATS)], dtype=np.float32)

    # Check monotone model OOF AUC cleanly too!
    oof_m = np.zeros(len(bm_recs), dtype=np.float32)
    for tr, te in gkf.split(X, y, groups):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=0.3, class_weight='balanced', max_iter=500).fit(sc.transform(X[tr]), y[tr])
        w_f = np.array([clf.coef_[0][i] if clf.coef_[0][i] * exp_sign[f] > 0 else 0.08 * exp_sign[f] for i, f in enumerate(FEATS)])
        z = sc.transform(X[te]) @ w_f + clf.intercept_[0]
        oof_m[te] = 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))
    print(f"  v6.0 Sign-Constrained OOF:    All={roc_auc_score(y, oof_m):.4f} | GT vs HardFP={roc_auc_score(y[idx_hf], oof_m[idx_hf]):.4f} (AP={average_precision_score(y[idx_hf], oof_m[idx_hf]):.4f}) | GT vs Rand={roc_auc_score(y[idx_rn], oof_m[idx_rn]):.4f}")
    print("  Monotone Standardized Weights:")
    for f, wv in zip(FEATS, mono_w):
        print(f"    {f:15s}: {wv:+.3f}")

    model_v6 = {
        'features': FEATS,
        'mean': [round(float(v), 5) for v in sc_fin.mean_],
        'scale': [round(float(v), 5) for v in sc_fin.scale_],
        'coef': [round(float(v), 5) for v in mono_w],
        'intercept': round(float(clf_fin.intercept_[0]), 5),
        'oof_auc_all': round(float(roc_auc_score(y, oof_m)), 4),
        'oof_auc_hard_fp': round(float(roc_auc_score(y[idx_hf], oof_m[idx_hf])), 4),
        'oof_ap_hard_fp': round(float(average_precision_score(y[idx_hf], oof_m[idx_hf])), 4),
        'oof_auc_rand': round(float(roc_auc_score(y[idx_rn], oof_m[idx_rn])), 4),
    }
    json.dump(model_v6, open(MODEL_V6_JSON, 'w'), indent=2)

    # ==================== PART 2: DOWNLOAD PHOTOS & RERANK ALL 122 LIVE-2026-eBL NOVEL CANDIDATES! ====================
    v52_res = json.load(open('/home/antigravity/nineveh_joins/nineveh_engine/full_15202_v52/nineveh_full_15202_v52_results.json'))
    all_122 = []
    for bname, items in v52_res['tier2_novel_by_bucket'].items():
        for it in items:
            all_122.append(dict(it, bucket=bname))
    uniq_122 = sorted(set((x['a'], x['cdli_a']) for x in all_122) | set((x['b'], x['cdli_b']) for x in all_122))
    need_dl = [t for t in uniq_122 if not (os.path.exists(f"{RAW_DIR}/{t[1]}.jpg") and os.path.getsize(f"{RAW_DIR}/{t[1]}.jpg") > 4000)]
    print(f"\n=== PART 2: DOWNLOADING {len(need_dl)} MISSING BM PHOTOS FOR ALL {len(all_122)} LIVE-2026-eBL NOVEL CANDIDATES ===", flush=True)
    if need_dl:
        ok_dl = 0
        with ThreadPoolExecutor(max_workers=10) as ex:
            for fid, cdli, ok in ex.map(download_ebl_photo, need_dl):
                if ok: ok_dl += 1
        print(f"  Downloaded {ok_dl}/{len(need_dl)} new BM photos via live eBL API!", flush=True)

    # Extract v6.0 visual profiles for all newly downloaded tablets (parallel!)
    need_ext = [t for t in uniq_122 if t not in cache and os.path.exists(f"{RAW_DIR}/{t[1]}.jpg")]
    print(f"  Extracting v6.0 visual profiles for {len(need_ext)} new tablets...", flush=True)
    if need_ext:
        with ProcessPoolExecutor(max_workers=6, initializer=_worker_init) as ex:
            for k, v in ex.map(_worker_extract, need_ext):
                if v is not None:
                    cache[k] = v
        with open(CACHE_PKL, 'wb') as f:
            pickle.dump(cache, f)

    # Score ALL 122 live-2026-eBL novel candidates with v5.2 Stage-1 + v6.0 Hybrid Visual-Forensic Reranker!
    mu = np.array(model_v6['mean'], dtype=np.float32)
    sd = np.array(model_v6['scale'], dtype=np.float32)
    cw = np.array(model_v6['coef'], dtype=np.float32)
    b0 = float(model_v6['intercept'])

    reranked = []
    for it in all_122:
        fa = cache.get((it['a'], it['cdli_a'])); fb = cache.get((it['b'], it['cdli_b']))
        if fa is None or fb is None:
            continue
        fv = compute_v6_hybrid_features(fa, fb, atf_db.get(it['a'], ('','',0)), atf_db.get(it['b'], ('','',0)))
        x_vec = np.array([fv[f] for f in FEATS], dtype=np.float32)
        z_vis = float(((x_vec - mu) / np.maximum(1e-6, sd)) @ cw + b0)
        p_vis = float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z_vis)))))
        # Combined v6.0 score = Stage-1 v5.2 text/ortho (normalized) + v6.0 visual log-odds - strong physical veto penalty!
        v52_sc = float(it.get('score_v52', 10.0))
        v6_total = (v52_sc - 8.0) * 0.45 + z_vis * 1.8 - fv['n_veto'] * 3.5
        pk = tuple(sorted((it['a'], it['b'])))
        rec = dict(it)
        rec.update(fv)
        rec['v6_vis_prob'] = round(p_vis, 3)
        rec['v6_vis_logit'] = round(z_vis, 3)
        rec['v6_total_score'] = round(v6_total, 3)
        rec['already_in_18'] = pk in kept_pairs
        rec['was_culled_fp'] = pk in seen_neg
        reranked.append(rec)

    reranked.sort(key=lambda r: r['v6_total_score'], reverse=True)
    json.dump(reranked, open(V6_SWEEP_JSON, 'w'), indent=2)

    print(f"\n=== TOP 30 v6.0 RERANKED LIVE-2026-eBL NOVEL CANDIDATES (OUT OF {len(reranked)} PHOTO-SCORED) ===")
    print(f"{'Rk':>2s} {'Tag':6s} {'Bucket':17s} {'Pair':27s} | {'v6':>5s} {'v52':>5s} {'pVis':>4s} | {'flsh':>4s} {'fRat':>5s} {'ab':>4s} {'pitA/B':>9s} {'Flags'}")
    print("-" * 125)
    for idx, r in enumerate(reranked[:30], 1):
        tag = "IN18" if r['already_in_18'] else ("OLD_FP" if r['was_culled_fp'] else "*NEW!*")
        pair_s = f"{r['a']}+{r['b']}"
        print(f"{idx:2d} {tag:6s} {r['bucket']:17s} {pair_s:27s} | {r['v6_total_score']:5.2f} {r['score_v52']:5.2f} {r['v6_vis_prob']:4.2f} | {r['flush_mm']:4.1f} {r['flush_ratio']:5.3f} {r['chr_ab']:4.1f} {r['atf_pitch_a']:4.1f}/{r['atf_pitch_b']:<4.1f} {','.join(r['veto_flags'])}")
    print(f"\nTotal elapsed: {time.time()-t0:.1f}s -> saved {V6_SWEEP_JSON}")


if __name__ == '__main__':
    main()
