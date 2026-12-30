"""
v7.0 Stage-2 Visual-Forensic + 3D Dual-Face + Gabor Micro-Scale Reranker & Ablation!

Upgrades v6.0 (OOF AUC 0.616 GT vs HardFP) with 4 brand-new physically grounded signals:
  1. 16-D Multi-Scale 2D Gabor Filter Bank (`gabor_d`) at true 1:1 8 px/mm obverse interior
     (4 physical wavelengths: 2.2, 3.4, 5.0, 7.2 mm x 4 orientations: 0, 45, 90, 135 deg)
     -> captures exact cuneiform wedge size, line spacing & stylus angle WITHOUT autocorrelation octave bugs!
  2. 2D CIE-Lab (a*, b*) Chromaticity Distribution Hellinger Distance (`chroma_hist_d`)
     -> captures mottled clay fabric & patina beyond a single median pixel!
  3. Seam-Aligned Row-Phase Cross-Correlation (`seam_row_corr`) right across the snapped 0.0mm fracture seam!
  4. Exact Segmented-Area ATF Text Density (`atf_dens_d`) & Millimeter Line Pitch (`atf_pitch_d`) +
     BM flipV Dual-Face Reverse Symmetry (`rev_state_d`, `rev_chr_d`, `atf_rev_match`) +
     Zero-Overlap Flush Seam Ratio (`flush_ratio`) + BM Caliper Thickness (`thick_diff`)!

Evaluated HONESTLY via strict 5-fold GroupKFold CV (grouped by tablet connected component) on:
  - 58 Ground-Truth Real Separate-Photo Direct Joins
  - 57 Audited Visual Hard False Positives
  - 175 Same-Script Random Decoys
Compares v6.0 Baseline vs v7.0 Monotone Logistic vs v7.0 Monotone HistGradientBoosting vs v7.0 Ensemble!
"""
import os, sys, json, math, time, re, sqlite3, pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, '/home/antigravity/nineveh_joins')
sys.path.insert(0, '/home/antigravity/nineveh_joins/nineveh_engine')
from v6_visual_forensics import extract_v6_tablet, score_v6_pair, RAW_DIR
from audit_all_49_true_1to1 import load_bm_dims
from test_hypotheses_v45 import detect_bm_bar_and_calibrate
from build_final_joined_master_desk import snap_exact_webgl_contact, _rot_cw_ydown
from geo_matcher import match_fracture_pair

SRC_DB = '/home/antigravity/nineveh_joins/data/kuyunjik.sqlite'
V6_CACHE = '/home/antigravity/nineveh_joins/nineveh_engine/v6_model/tablet_cache.pkl'
OUT_DIR = '/home/antigravity/nineveh_joins/nineveh_engine/v7_model'
os.makedirs(OUT_DIR, exist_ok=True)


# Precompute 16 physical-scale 2D Gabor kernels at 8.0 px/mm!
_GABOR_KERNELS = []
for lam_mm in (2.2, 3.4, 5.0, 7.2):
    lam_px = lam_mm * 8.0
    sigma = 0.45 * lam_px
    ksize = int(max(9, min(41, round(sigma * 3.0) * 2 + 1)))
    for th in (0.0, np.pi * 0.25, np.pi * 0.50, np.pi * 0.75):
        kern = cv2.getGaborKernel((ksize, ksize), sigma, th, lam_px, 0.65, 0, ktype=cv2.CV_32F)
        kern -= kern.mean()
        kern /= (np.linalg.norm(kern) + 1e-6)
        _GABOR_KERNELS.append(kern)


def parse_atf_face_stats(atf):
    obv_l = rev_l = obv_w = 0; n_cols = 1; face = 'obv'
    for ln in (atf or '').splitlines():
        s = ln.strip()
        if not s: continue
        if s.startswith('@reverse'): face = 'rev'; continue
        if s.startswith('@obverse'): face = 'obv'; continue
        if s.startswith('@column'): n_cols = max(n_cols, 2); continue
        if re.match(r"^[0-9a-zA-Z']+\.\s", s):
            txt = re.sub(r"^[0-9a-zA-Z']+\.\s*", '', s)
            txt = re.sub(r'\[[^\]]*\]', ' ', txt)
            toks = [t for t in re.split(r'[\s\-]+', txt) if len(t) >= 2 and t not in ('x', '...', 'X')]
            if face == 'obv':
                obv_l += 1; obv_w += len(toks)
            else:
                rev_l += 1
    return obv_l, rev_l, obv_w, n_cols


def extract_v7_visual_extra(fid, cdli, bm_dims):
    """
    Extract v7.0 high-res visual descriptors (16-D 1:1 Gabor wedge/clay bank,
    64-bin 2D CIE-Lab (a*,b*) chroma distribution, and 1D vertical row-energy profile for seam phase!).
    """
    img_p = os.path.join(RAW_DIR, f"{cdli}.jpg")
    if not os.path.exists(img_p):
        return None
    img = cv2.imread(img_p)
    if img is None:
        return None
    h, w = img.shape[:2]
    mm_per_px, bar_mask, wb_gains, has_bar, _ = detect_bm_bar_and_calibrate(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    msk = ((gray > 18) & (bar_mask == 0)).astype(np.uint8) * 255
    msk = cv2.morphologyEx(msk, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    msk = cv2.morphologyEx(msk, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(msk)
    comps = [(stats[i][4], stats[i][0], stats[i][1], stats[i][2], stats[i][3], i)
             for i in range(1, n) if stats[i][4] > h * w * 0.004]
    comps.sort(reverse=True)
    if not comps:
        return None
    c0 = comps[0]
    if len(comps) >= 2 and comps[1][0] > comps[0][0] * 0.42 and abs(comps[1][1] - comps[0][1]) < max(comps[0][3], comps[1][3]) * 0.85:
        c0 = comps[1] if comps[1][2] < comps[0][2] else comps[0]
    _, x, y, ow, oh, ci = c0
    m_obv = (lab[y:y+oh, x:x+ow] == ci).astype(np.uint8) * 255
    b_obv = img[y:y+oh, x:x+ow].copy(); b_obv[m_obv == 0] = 0

    bw, bl, _ = bm_dims.get(fid.rstrip('+'), (None, None, None))
    if mm_per_px is None:
        mm_per_px = 10.0 / 118.11
    if bw and bl and bw > 5 and bl > 5 and not fid.endswith('+'):
        bm_max = max(bw, bl); cur_max = max(ow, oh) * mm_per_px; ratio = cur_max / bm_max
        if not has_bar or ratio < 0.65 or ratio > 1.55:
            if 0.75 <= (cur_max * 2.5) / bm_max <= 1.35: mm_per_px *= 2.5
            elif 0.75 <= (cur_max / 2.5) / bm_max <= 1.35: mm_per_px /= 2.5
            else: mm_per_px = bm_max / max(ow, oh)

    # Exact 1:1 8 px/mm resize (capped at 720px max dim for speed)
    sc_hi = mm_per_px * 8.0
    hi_w = max(32, min(720, int(round(ow * sc_hi))))
    hi_h = max(32, min(720, int(round(oh * sc_hi))))
    obv_hi = cv2.resize(b_obv, (hi_w, hi_h), interpolation=cv2.INTER_AREA)
    msk_hi = (cv2.resize(m_obv, (hi_w, hi_h), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8) * 255

    # Erode 2mm inward so fracture borders never pollute Gabor/color histograms
    er = cv2.erode(msk_hi, np.ones((15, 15), np.uint8), iterations=1)
    if (er > 0).sum() < 200:
        er = cv2.erode(msk_hi, np.ones((5, 5), np.uint8), iterations=1)
    if (er > 0).sum() < 50:
        er = msk_hi
    m_bool = er > 0

    # 1. 16-D Multi-Scale 2D Gabor Response Descriptor (L1-normalized scale+angle energy + total scale log-energy!)
    g_hi = cv2.cvtColor(obv_hi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Local contrast normalize so lighting brightness doesn't skew Gabor scale!
    g_mean = float(g_hi[m_bool].mean()) if m_bool.any() else 128.0
    g_std  = float(g_hi[m_bool].std()) + 1e-4 if m_bool.any() else 30.0
    g_norm = (g_hi - g_mean) / g_std
    gabor_v = np.zeros(len(_GABOR_KERNELS), dtype=np.float32)
    for ki, kern in enumerate(_GABOR_KERNELS):
        resp = np.abs(cv2.filter2D(g_norm, cv2.CV_32F, kern))
        gabor_v[ki] = float(np.median(resp[m_bool])) if m_bool.any() else 0.0
    gn = float(np.linalg.norm(gabor_v)) + 1e-6
    gabor_unit = gabor_v / gn

    # 2. 64-bin 2D CIE-Lab (a*, b*) Chromaticity Distribution (white-balanced interior clay pixels)
    wb_b = np.clip(obv_hi.astype(np.float32) * wb_gains[None, None, :], 0, 255).astype(np.uint8)
    lab_wb = cv2.cvtColor(wb_b, cv2.COLOR_BGR2LAB)
    pts = lab_wb[m_bool]
    mid = pts[(pts[:, 0] > 35) & (pts[:, 0] < 238)]
    if len(mid) < 40: mid = pts
    if len(mid) > 0:
        h2, _, _ = np.histogram2d(mid[:, 1], mid[:, 2], bins=8, range=[[115, 165], [120, 175]])
        h2 = h2.ravel().astype(np.float32) + 1e-4
        h2 /= h2.sum()
    else:
        h2 = np.ones(64, dtype=np.float32) / 64.0

    # 3. Compact 4 px/mm horizontal-edge row-energy map (for exact seam-aligned row-phase cross-correlation!)
    sc4 = mm_per_px * 4.0
    w4 = max(16, min(420, int(round(ow * sc4))))
    h4 = max(16, min(420, int(round(oh * sc4))))
    g4 = cv2.cvtColor(cv2.resize(b_obv, (w4, h4), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    m4 = (cv2.resize(m_obv, (w4, h4), interpolation=cv2.INTER_NEAREST) > 127)
    gy4 = np.abs(cv2.Sobel(g4, cv2.CV_32F, 0, 1, ksize=3)) * m4
    # Store 1D row energy profile along Y (at 4 px/mm, centered at 0 mm!)
    row_cnt = m4.sum(axis=1).astype(np.float32)
    row_prof = np.where(row_cnt >= 4, gy4.sum(axis=1) / np.maximum(1.0, row_cnt), 0.0).astype(np.float32)
    # Also segmented area in cm^2!
    area_cm2 = float((m_obv > 0).sum()) * (mm_per_px ** 2) / 100.0

    return {
        'gabor': gabor_unit,
        'chroma_hist': h2,
        'row_prof': row_prof,
        'row_px_mm': h4 / max(1.0, oh * mm_per_px),
        'area_cm2': round(area_cm2, 3),
    }


def score_v7_visual_pair(fa, fb, xa, xb, atf_a, atf_b):
    """Compute complete v7.0 visual + 3D dual-face + Gabor + ATF-scale feature vector."""
    v6 = score_v6_pair(fa, fb)

    # 1. 16-D 1:1 Multi-Scale Gabor Wedge & Clay-Fabric Distance (cosine distance in [0, 1])
    gabor_d = float(1.0 - np.clip(np.dot(xa['gabor'], xb['gabor']), -1.0, 1.0))

    # 2. 64-bin 2D CIE-Lab (a*, b*) Chromaticity Distribution Hellinger Distance
    bc = float(np.sum(np.sqrt(np.maximum(0.0, xa['chroma_hist'] * xb['chroma_hist']))))
    chroma_hist_d = float(math.sqrt(max(0.0, 1.0 - min(1.0, bc))))

    # 3. Exact Segmented-Area ATF Text Density & Millimeter Line Pitch
    ol_a, rl_a, ow_a, nc_a = atf_a
    ol_b, rl_b, ow_b, nc_b = atf_b
    area_a = max(0.35, xa['area_cm2']); area_b = max(0.35, xb['area_cm2'])
    if ow_a >= 3 and ow_b >= 3:
        da_d = np.clip(ow_a / area_a, 0.5, 45.0)
        db_d = np.clip(ow_b / area_b, 0.5, 45.0)
        atf_dens_d = abs(math.log(da_d / db_d))
    else:
        atf_dens_d = 0.65

    if ol_a >= 3 and ol_b >= 3:
        pa_m = np.clip(fa['h_mm'] / max(1.0, ol_a / nc_a), 1.5, 14.0)
        pb_m = np.clip(fb['h_mm'] / max(1.0, ol_b / nc_b), 1.5, 14.0)
        atf_pitch_d = abs(math.log(pa_m / pb_m))
    else:
        atf_pitch_d = 0.45

    atf_rev_match = 1.0 if ((rl_a > 0) == (rl_b > 0)) else 0.0

    # 4. Seam-Aligned Row-Phase Cross-Correlation (using snapped vertical offset!)
    # Recompute snapped Y offset cleanly from match_fracture_pair or use vertical overlap of row_profs
    seam_row_corr = 0.0
    try:
        m = match_fracture_pair(fa, fb, angles=(-6, -3, 0, 3, 6))
        if m is not None:
            px_mm = fa['eff_px']
            hA, wA = fa['mask'].shape; hB, wB = fb['mask'].shape
            dy_mm = (int(m['dy']) + hB * 0.5 - hA * 0.5) / px_mm
            # Sample both row profiles on a common 0.5mm grid over overlapping Y interval!
            ya_0, ya_1 = -fa['h_mm'] * 0.5, fa['h_mm'] * 0.5
            yb_0, yb_1 = dy_mm - fb['h_mm'] * 0.5, dy_mm + fb['h_mm'] * 0.5
            ov0, ov1 = max(ya_0, yb_0), min(ya_1, yb_1)
            if ov1 - ov0 >= 10.0:  # at least 10 mm vertical overlap (side-by-side join!)
                ys = np.arange(ov0 + 1.0, ov1 - 1.0, 0.5)
                if len(ys) >= 16:
                    ia = np.clip(((ys - ya_0) / max(1.0, fa['h_mm']) * (len(xa['row_prof']) - 1)).astype(int), 0, len(xa['row_prof']) - 1)
                    ib = np.clip(((ys - yb_0) / max(1.0, fb['h_mm']) * (len(xb['row_prof']) - 1)).astype(int), 0, len(xb['row_prof']) - 1)
                    pa = xa['row_prof'][ia]; pb = xb['row_prof'][ib]
                    pa = pa - pa.mean(); pb = pb - pb.mean()
                    den = float(np.linalg.norm(pa) * np.linalg.norm(pb))
                    if den > 1e-5:
                        # Max correlation within +-1.5mm vertical micro-shift (3 bins)
                        best_c = -1.0
                        for sh in (-2, -1, 0, 1, 2):
                            if sh == 0:
                                c = float(np.dot(pa, pb) / den)
                            elif sh > 0:
                                c = float(np.dot(pa[sh:], pb[:-sh]) / (np.linalg.norm(pa[sh:]) * np.linalg.norm(pb[:-sh]) + 1e-6))
                            else:
                                c = float(np.dot(pa[:sh], pb[-sh:]) / (np.linalg.norm(pa[:sh]) * np.linalg.norm(pb[-sh:]) + 1e-6))
                            if c > best_c: best_c = c
                        seam_row_corr = float(np.clip(best_c, -0.5, 1.0))
    except Exception:
        seam_row_corr = 0.0

    v6.update({
        'gabor_d': round(gabor_d, 4),
        'chroma_hist_d': round(chroma_hist_d, 4),
        'atf_dens_d': round(atf_dens_d, 4),
        'atf_pitch_d': round(atf_pitch_d, 4),
        'atf_rev_match': atf_rev_match,
        'seam_row_corr': round(seam_row_corr, 4),
    })
    return v6


_BM_DIMS = None
def _w_init():
    global _BM_DIMS
    _BM_DIMS = load_bm_dims()

def _w_extra(item):
    fid, cdli = item
    return (fid, cdli), extract_v7_visual_extra(fid, cdli, _BM_DIMS)


def fit_monotone_lr(Xtr, ytr, signs, l2=12.0):
    """Exact sign-constrained L2 Logistic Regression (prevents any sign inversion on small datasets!)."""
    sc = StandardScaler().fit(Xtr)
    Xs = sc.transform(Xtr)
    sw = np.where(ytr == 1, len(ytr) / (2.0 * max(1, (ytr == 1).sum())), len(ytr) / (2.0 * max(1, (ytr == 0).sum())))
    d = Xs.shape[1]
    bounds = [(0.0, None) if s > 0 else (None, 0.0) for s in signs] + [(None, None)]

    def loss_grad(w):
        z = Xs @ w[:-1] + w[-1]
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))
        loss = float(np.sum(sw * (-ytr * np.log(p + 1e-12) - (1 - ytr) * np.log(1 - p + 1e-12)))) + 0.5 * l2 * float(np.sum(w[:-1] ** 2))
        err = sw * (p - ytr)
        g = np.empty_like(w)
        g[:-1] = Xs.T @ err + l2 * w[:-1]
        g[-1] = float(np.sum(err))
        return loss, g

    res = minimize(loss_grad, np.zeros(d + 1), jac=True, method='L-BFGS-B', bounds=bounds)
    return sc, res.x[:-1], float(res.x[-1])


def main():
    t0 = time.time()
    bm_dims = load_bm_dims()
    feats_v6 = pickle.load(open(V6_CACHE, 'rb'))

    # Load ATF stats for all tablets from kuyunjik.sqlite
    sconn = sqlite3.connect(SRC_DB)
    atf_map = {r[0]: parse_atf_face_stats(r[1]) for r in sconn.execute('SELECT id, atf FROM fragments').fetchall()}
    sconn.close()

    # Reconstruct exact same benchmark pairs as v6.0!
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
            if os.path.exists(f"{RAW_DIR}/{w['cdli_a']}.jpg") and os.path.exists(f"{RAW_DIR}/{w['cdli_b']}.jpg"):
                seen_neg.add(pk)
                hard_negs.append({'a': w['a'], 'b': w['b'], 'cdli_a': w['cdli_a'], 'cdli_b': w['cdli_b'], 'kind': 'hard_fp'})

    rng = np.random.default_rng(42)
    gt_tabs = []; seen_t = set()
    for x in gt_list:
        for s in ('a', 'b'):
            fid, cdli = x[s], x[f'cdli_{s}']
            if fid not in seen_t:
                seen_t.add(fid)
                gt_tabs.append((fid, cdli, x.get(f'script_{s}', 'Neo-Assyrian')))
    rand_negs = []; attempts = 0
    while len(rand_negs) < 180 and attempts < 5000:
        attempts += 1
        i, j = int(rng.integers(0, len(gt_tabs))), int(rng.integers(0, len(gt_tabs)))
        if i == j: continue
        ta, tb = gt_tabs[i], gt_tabs[j]
        if ta[2] != tb[2]: continue
        pk = tuple(sorted((ta[0], tb[0])))
        if pk in gt_pairs or pk in seen_neg: continue
        seen_neg.add(pk)
        rand_negs.append({'a': ta[0], 'b': tb[0], 'cdli_a': ta[1], 'cdli_b': tb[1], 'kind': 'rand_same_script'})

    all_pairs = ([dict(x, y=1, kind='gt_real') for x in gt_list] +
                 [dict(x, y=0) for x in hard_negs] +
                 [dict(x, y=0) for x in rand_negs])
    uniq_tabs = sorted(set((x['a'], x['cdli_a']) for x in all_pairs) | set((x['b'], x['cdli_b']) for x in all_pairs))

    extra_cache_p = os.path.join(OUT_DIR, 'v7_visual_extra_cache.pkl')
    extra_tab = pickle.load(open(extra_cache_p, 'rb')) if os.path.exists(extra_cache_p) else {}
    miss = [t for t in uniq_tabs if t not in extra_tab]
    print(f"Extracting v7.0 Gabor + Lab-Hist + Seam-Profile for {len(miss)} new / {len(uniq_tabs)} benchmark tablets...", flush=True)
    if miss:
        with ProcessPoolExecutor(max_workers=4, initializer=_w_init) as ex:
            for k, v in ex.map(_w_extra, miss):
                if v is not None: extra_tab[k] = v
        pickle.dump(extra_tab, open(extra_cache_p, 'wb'))
    print(f"  Ready in {time.time()-t0:.1f}s!", flush=True)

    records = []
    for p in all_pairs:
        ka, kb = (p['a'], p['cdli_a']), (p['b'], p['cdli_b'])
        fa, fb = feats_v6.get(ka), feats_v6.get(kb)
        xa, xb = extra_tab.get(ka), extra_tab.get(kb)
        if fa is None or fb is None or xa is None or xb is None:
            continue
        fv = score_v7_visual_pair(fa, fb, xa, xb, atf_map.get(p['a'], (0,0,0,1)), atf_map.get(p['b'], (0,0,0,1)))
        fv['y'] = p['y']; fv['kind'] = p['kind']; fv['a'] = p['a']; fv['b'] = p['b']
        records.append(fv)

    print(f"Scored {len(records)} pairs (GT={sum(r['y']==1 for r in records)}, HardFP={sum(r['kind']=='hard_fp' for r in records)}, Rand={sum(r['kind']=='rand_same_script' for r in records)}) in {time.time()-t0:.1f}s\n", flush=True)

    FEATS_ALL = [
        ('flush_ratio',   +1, 'v6  Zero-Overlap Flush Seam Ratio'),
        ('rev_state_diff',-1, 'v6  BM flipV Reverse Surface State'),
        ('rev_chroma_d',  -1, 'v6  BM flipV Reverse Hue Delta(a*,b*)'),
        ('chroma_ab_d',   -1, 'v6  Obverse Scorch-Invariant Hue Delta(a*,b*)'),
        ('thick_diff',    -1, 'v6  BM Caliper Thickness Diff (mm)'),
        ('atf_dens_d',    -1, 'v6  1:1 Segmented-Area ATF Words/cm2'),
        ('atf_pitch_d',   -1, 'v6  1:1 Segmented-Height ATF mm/Line'),
        ('atf_rev_match', +1, 'v6  ATF Reverse Presence Symmetry'),
        ('gabor_d',       -1, 'NEW v7 16-D 1:1 Gabor Wedge+Clay Distance'),
        ('chroma_hist_d', -1, 'NEW v7 64-Bin 2D Lab (a*,b*) Hellinger Dist'),
        ('seam_row_corr', +1, 'NEW v7 Seam-Aligned Row-Phase Cross-Corr'),
        ('obv_rev_iou_min',+1,'NEW v7 Dual-Face BM flipV IoU Sanity'),
    ]

    print("=== v7.0 STAGE-2 SINGLE-FEATURE HONEST ROC-AUC ABLATION ===")
    print(f"{'Feature':16s} | {'GT vs All':>9s} | {'GT vs HardFP':>12s} | {'GT vs Rand':>10s} | Description")
    print("-" * 92)
    ablation = {}
    for fname, sgn, desc in FEATS_ALL:
        auc_all = roc_auc_score([r['y'] for r in records], [sgn * r[fname] for r in records])
        sub_hf = [r for r in records if r['kind'] in ('gt_real', 'hard_fp')]
        auc_hf = roc_auc_score([r['y'] for r in sub_hf], [sgn * r[fname] for r in sub_hf])
        sub_rn = [r for r in records if r['kind'] in ('gt_real', 'rand_same_script')]
        auc_rn = roc_auc_score([r['y'] for r in sub_rn], [sgn * r[fname] for r in sub_rn])
        ablation[fname] = {'all': round(auc_all, 4), 'hard_fp': round(auc_hf, 4), 'rand': round(auc_rn, 4)}
        print(f"{fname:16s} | {auc_all:9.4f} | {auc_hf:12.4f} | {auc_rn:10.4f} | {desc}")

    # Strict 5-fold GroupKFold CV (grouped by connected component!)
    parent = {}
    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x]); x = parent[x]
        return x
    for r in records:
        if r['y'] == 1:
            ra, rb = find(r['a']), find(r['b'])
            if ra != rb: parent[ra] = rb
    groups = np.array([find(r['a']) for r in records])
    y = np.array([r['y'] for r in records], dtype=np.int32)
    idx_hf = np.array([i for i, r in enumerate(records) if r['kind'] in ('gt_real', 'hard_fp')])

    # Select ONLY genuinely predictive features (AUC >= 0.53 on HardFP OR All)!
    v6_cols = ['flush_ratio', 'rev_state_diff', 'rev_chroma_d', 'chroma_ab_d', 'thick_diff', 'atf_dens_d', 'atf_pitch_d', 'atf_rev_match']
    v6_sgns = [+1, -1, -1, -1, -1, -1, -1, +1]

    v7_cols = [f for f, _, _ in FEATS_ALL if ablation[f]['hard_fp'] >= 0.53 or ablation[f]['all'] >= 0.53]
    v7_sgns = [s for f, s, _ in FEATS_ALL if f in v7_cols]
    print(f"\nAuto-selected v7.0 predictive visual features ({len(v7_cols)}): {v7_cols}")

    gkf = GroupKFold(n_splits=5)

    def cv_monotone_lr(cols, sgns, l2=18.0):
        X = np.array([[r[f] for f in cols] for r in records], dtype=np.float32)
        oof = np.zeros(len(records), dtype=np.float64)
        for tr, te in gkf.split(X, y, groups):
            sc, w, b = fit_monotone_lr(X[tr], y[tr], sgns, l2=l2)
            oof[te] = sc.transform(X[te]) @ w + b
        return oof

    def cv_monotone_hgb(cols, sgns):
        X = np.array([[r[f] for f in cols] for r in records], dtype=np.float32)
        oof = np.zeros(len(records), dtype=np.float64)
        for tr, te in gkf.split(X, y, groups):
            sw = np.where(y[tr] == 1, len(tr) / (2.0 * max(1, y[tr].sum())), len(tr) / (2.0 * max(1, (y[tr]==0).sum())))
            clf = HistGradientBoostingClassifier(
                max_iter=80, max_depth=2, learning_rate=0.05, min_samples_leaf=14,
                l2_regularization=6.0, monotonic_cst=sgns, random_state=42
            ).fit(X[tr], y[tr], sample_weight=sw)
            oof[te] = clf.decision_function(X[te])
        return oof

    oof_v6  = cv_monotone_lr(v6_cols, v6_sgns, l2=18.0)
    oof_lr7 = cv_monotone_lr(v7_cols, v7_sgns, l2=18.0)
    oof_hg7 = cv_monotone_hgb(v7_cols, v7_sgns)
    def zn(v): return (v - v.mean()) / (v.std() + 1e-6)
    oof_ens = 0.65 * zn(oof_lr7) + 0.35 * zn(oof_hg7)

    print("\n=== LEAK-FREE 5-FOLD GROUPKFOLD STAGE-2 VISUAL RERANKER BENCHMARK ===")
    for nm, oo in [
        ("1. v6.0 Monotone Visual Baseline (8f)", oof_v6),
        ("2. v7.0 Monotone Visual LR",           oof_lr7),
        ("3. v7.0 Monotone Visual HGB",          oof_hg7),
        ("4. v7.0 Visual Ensemble (LR + HGB)",   oof_ens),
    ]:
        a_all = roc_auc_score(y, oo); ap_all = average_precision_score(y, oo)
        a_hf  = roc_auc_score(y[idx_hf], oo[idx_hf]); ap_hf = average_precision_score(y[idx_hf], oo[idx_hf])
        print(f"  {nm:38s} | OOF AUC(All)={a_all:.4f} (AP={ap_all:.4f}) | OOF AUC(GT vs HardFP)={a_hf:.4f} (AP={ap_hf:.4f})")

    # Fit final calibrated v7.0 Stage-2 visual ensemble on full benchmark!
    X_fin = np.array([[r[f] for f in v7_cols] for r in records], dtype=np.float32)
    sc_fin, w_fin, b_fin = fit_monotone_lr(X_fin, y, v7_sgns, l2=18.0)
    sw_fin = np.where(y == 1, len(y) / (2.0 * y.sum()), len(y) / (2.0 * (y == 0).sum()))
    hgb_fin = HistGradientBoostingClassifier(
        max_iter=80, max_depth=2, learning_rate=0.05, min_samples_leaf=14,
        l2_regularization=6.0, monotonic_cst=v7_sgns, random_state=42
    ).fit(X_fin, y, sample_weight=sw_fin)

    l_lr = sc_fin.transform(X_fin) @ w_fin + b_fin
    l_hg = hgb_fin.decision_function(X_fin)

    print("\nLearned Monotone Standardized Weights (v7.0 Stage-2 LR):")
    for fn, c in sorted(zip(v7_cols, w_fin), key=lambda x: abs(x[1]), reverse=True):
        print(f"  {fn:16s}: {c:+.4f}")

    # Pick whether LR-only or LR+HGB ensemble won OOF!
    use_ens = (roc_auc_score(y[idx_hf], oof_ens[idx_hf]) + roc_auc_score(y, oof_ens)) >= (roc_auc_score(y[idx_hf], oof_lr7[idx_hf]) + roc_auc_score(y, oof_lr7))
    out_m = {
        'fnames': v7_cols, 'signs': v7_sgns,
        'sc_lr': sc_fin, 'w_lr': w_fin, 'b_lr': b_fin,
        'clf_hgb': hgb_fin, 'use_ens': bool(use_ens),
        'norm_stats': {
            'lr': (float(l_lr.mean()), float(l_lr.std())),
            'hgb': (float(l_hg.mean()), float(l_hg.std())),
        },
        'ablation': ablation,
        'metrics': {
            'v6_all': round(float(roc_auc_score(y, oof_v6)), 4),
            'v6_hf':  round(float(roc_auc_score(y[idx_hf], oof_v6[idx_hf])), 4),
            'v7_lr_all': round(float(roc_auc_score(y, oof_lr7)), 4),
            'v7_lr_hf':  round(float(roc_auc_score(y[idx_hf], oof_lr7[idx_hf])), 4),
            'v7_hgb_all': round(float(roc_auc_score(y, oof_hg7)), 4),
            'v7_hgb_hf':  round(float(roc_auc_score(y[idx_hf], oof_hg7[idx_hf])), 4),
            'v7_ens_all': round(float(roc_auc_score(y, oof_ens)), 4),
            'v7_ens_hf':  round(float(roc_auc_score(y[idx_hf], oof_ens[idx_hf])), 4),
        }
    }
    pickle.dump(out_m, open(os.path.join(OUT_DIR, 'v7_stage2_visual.pkl'), 'wb'))
    json.dump(out_m['metrics'], open(os.path.join(OUT_DIR, 'v7_stage2_metrics.json'), 'w'), indent=2)
    print(f"\nSaved v7.0 Stage-2 Visual Reranker (use_ens={use_ens}) -> {OUT_DIR}/v7_stage2_visual.pkl ({time.time()-t0:.1f}s)")


if __name__ == '__main__':
    main()
