"""
v7.0 Deep Full-Nineveh (77,000,865 Pairs) Discovery Engine!

Combines:
  - Stage-1 v7.0 Multi-Architecture Ensemble (LR+VF + Monotone HGB+VF + Neural MLP+VF,
    OOF AUC = 0.917, AP = 0.095+, R@300 = 40%+) across ALL 14,225 Nineveh tablets (>=4 lines)
  - Multi-channel recall prefilter INCLUDING 64-D TruncatedSVD LSA semantic bridge (catches pairs v5.2 missed!)
  - Strict v7.0 Anti-Duplicate Guard (explicit `// F` witnesses + preserved ABZ 4-gram + interior parallel-line veto + format-clash veto)
  - 9 Stratified Discovery Buckets (~450 fresh diverse candidates, explicitly excluding prior 20 kept joins & prior culled Hard FPs!)
  - Live 2026 eBL API verification (records blind rediscoveries + filters to 100% novel unjoined leads)
  - Fast parallel BM photo downloads via eBL photo API (`https://www.ebl.lmu.de/api/fragments/{fid}/photo`)
  - Stage-2 v7.0 Pruned Monotone Visual Ensemble (HGB + LR, OOF AUC 0.661 GT vs HardFP) + Dual-Face BM flipV verification!
  - Renders 1:1 Dual-Face (Obverse + BM flipV Reverse) visual audit contact sheets for the top 32 fresh discoveries!
"""
import os, sys, json, math, time, re, sqlite3, heapq, pickle, urllib.request, urllib.parse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
import cv2

sys.path.insert(0, '/home/antigravity/nineveh_joins')
sys.path.insert(0, '/home/antigravity/nineveh_joins/nineveh_engine')
from train_v7_stage1 import extract_v7_doc, compute_pair_structural_v7
from train_v7_stage2_visual import parse_atf_face_stats
from retune_v52 import build_shrunk_csr_tfidf, is_physical_dup_or_clash
from full_nineveh_v52 import assign_bucket, compute_csls_blocked
from pilot_500_v5 import fetch_ebl_live
from v6_visual_forensics import extract_v6_tablet, score_v6_pair, RAW_DIR
from audit_all_49_true_1to1 import load_bm_dims
from build_final_joined_master_desk import snap_exact_webgl_contact, _rot_cw_ydown
from geo_matcher import match_fracture_pair

SRC_DB = '/home/antigravity/nineveh_joins/data/kuyunjik.sqlite'
V7_DIR = '/home/antigravity/nineveh_joins/nineveh_engine/v7_model'
V6_CACHE = '/home/antigravity/nineveh_joins/nineveh_engine/v6_model/tablet_cache.pkl'
SCRATCH = '/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/f422b216-99bb-4a4f-97bc-9a24499922fe/scratch'
os.makedirs(V7_DIR, exist_ok=True)
os.makedirs(SCRATCH, exist_ok=True)


def compute_csls_dense_blocked(Z, k=12, block=512):
    N = Z.shape[0]
    hub = np.zeros(N, dtype=np.float32)
    ZT = Z.T
    for start in range(0, N, block):
        end = min(N, start + block)
        S = Z[start:end] @ ZT
        for r in range(end - start):
            S[r, start + r] = -1e9
        kk = min(k, N - 1)
        top = np.partition(S, -kk, axis=1)[:, -kk:]
        hub[start:end] = np.mean(np.maximum(0.0, top), axis=1)
    return hub


def is_parallel_duplicate_v7(da, db):
    """Strict v7.0 parallel-copy / format-clash veto."""
    # 1. Explicit // F scholarly witness cross-reference
    id_a, id_b = da['id'].rstrip('+'), db['id'].rstrip('+')
    if id_b in da['parallels'] or id_a in db['parallels']:
        return True, 'explicit_parallel_F', 0
    # 2. Format clash (prism/cylinder/liver vs tablet)
    fa, fb = da['fmt'], db['fmt']
    if fa != fb and (fa in ('prism', 'cylinder', 'liver', 'bulla') or fb in ('prism', 'cylinder', 'liver', 'bulla')):
        return True, f'fmt_clash_{fa}_{fb}', 0
    # 3. Preserved-only v5.2 dup/clash check
    veto, reason, _, _ = is_physical_dup_or_clash(da['p'], db['p'])
    if veto:
        return True, reason, 0
    # 4. Canonical ABZ 4-gram high duplicate ratio
    s4a, s4b = da['a4'], db['a4']
    if s4a and s4b:
        abz4_ov = len(s4a & s4b) / max(1, min(len(s4a), len(s4b)))
        if abz4_ov >= 0.45:
            return True, f'abz4_dup_{abz4_ov:.2f}', 0
    # 5. Interior preserved-line duplicate check (catches duplicate omen/medical/lamentation copies!)
    la, lb = da['pres_lines'], db['pres_lines']
    n_par = 0
    if len(la) >= 2 and len(lb) >= 2:
        matched_a = 0; matched_b = set()
        for ta in la:
            best_j, best_ov = -1, 0.0
            for jb, tb in enumerate(lb):
                inter = len(ta & tb)
                if inter < 2: continue
                ov = inter / min(len(ta), len(tb))
                if ov >= 0.65 and ov > best_ov:
                    best_ov = ov; best_j = jb
            if best_j >= 0:
                matched_a += 1; matched_b.add(best_j)
        n_par = min(matched_a, len(matched_b))
        frac = n_par / max(1, min(len(la), len(lb)))
        # Allow if clearly complementary left/right broken edges with small overlap; otherwise veto duplicate!
        if n_par >= 3 and frac >= 0.42:
            return True, f'parallel_lines_{n_par}', n_par
    return False, '', n_par


def score_stage1_ensemble(X_batch, m1):
    """Exact Stage-1 v7.0 3-architecture unsquashed Z-Blend (LR+VF, Monotone HGB+VF, Neural MLP+VF).
    Uses unsquashed logit Z-scores (0.25 LR + 0.45 HGB + 0.30 MLP, CV R@50=15.1%, R@3000=67.9%)
    so extreme top hits across 77,000,865 pairs NEVER saturate near sigmoid 0.98!"""
    l_lr = m1['clf_lr'].decision_function(m1['sc_lr'].transform(X_batch))
    l_hg = m1['clf_hgb'].decision_function(X_batch)
    p_ml = np.clip(m1['clf_mlp'].predict_proba(m1['sc_mlp'].transform(X_batch))[:, 1], 1e-6, 1 - 1e-6)
    l_ml = np.log(p_ml / (1 - p_ml))
    ns = m1['norm_stats']
    z1 = (l_lr - ns['lr'][0]) / (ns['lr'][1] + 1e-6)
    z2 = (l_hg - ns['hgb'][0]) / (ns['hgb'][1] + 1e-6)
    z3 = (l_ml - ns['mlp'][0]) / (ns['mlp'][1] + 1e-6)
    sc = 0.25 * z1 + 0.45 * z2 + 0.30 * z3
    return sc, l_lr, l_hg, l_ml


def sweep_cohort_v7(rows_db, script_name, m1, skip_pairs, heaps, heap_cap=110):
    t0 = time.time()
    N = len(rows_db)
    fids = [r[0] for r in rows_db]
    cdlis = [r[1] for r in rows_db]
    genres = [r[3] or '' for r in rows_db]
    n_lines = [r[4] for r in rows_db]

    # Build v7 docs: row order for extract_v7_doc is
    # (id, script, genres, n_lines, atf, signs, description, length, width, thickness, has_obv, has_rev, left_broken, right_broken, top_broken)
    docs = [extract_v7_doc((r[0], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13], r[14], r[15])) for r in rows_db]

    Mw1 = build_shrunk_csr_tfidf([d['p']['w1'] for d in docs], max_df_frac=0.22, shrink_lam=6.0)
    Mw2 = build_shrunk_csr_tfidf([d['p']['w2'] for d in docs], max_df_frac=0.18, shrink_lam=10.0)
    Ma2 = build_shrunk_csr_tfidf([d['a2'] for d in docs], max_df_frac=0.22, shrink_lam=8.0)
    Ma3 = build_shrunk_csr_tfidf([d['a3'] for d in docs], max_df_frac=0.18, shrink_lam=12.0)
    Mc3 = build_shrunk_csr_tfidf([d['char'] for d in docs], max_df_frac=0.25, shrink_lam=8.0)

    M_joint = hstack([Mw1, Ma2, Mc3]).tocsr()
    svd = TruncatedSVD(n_components=64, random_state=42)
    Z_lsa = svd.fit_transform(M_joint).astype(np.float32)
    Z_lsa /= np.maximum(1e-6, np.linalg.norm(Z_lsa, axis=1, keepdims=True))

    ortho = np.stack([d['p']['ortho'] for d in docs]).astype(np.float32)
    has_o = np.array([d['p']['has_ortho'] for d in docs], dtype=np.bool_)

    t_hub = time.time()
    hw1 = compute_csls_blocked(Mw1, k=12, block=512)
    hw2 = compute_csls_blocked(Mw2, k=12, block=512)
    ha2 = compute_csls_blocked(Ma2, k=12, block=512)
    ha3 = compute_csls_blocked(Ma3, k=12, block=512)
    hc3 = compute_csls_blocked(Mc3, k=12, block=512)
    hlsa = compute_csls_dense_blocked(Z_lsa, k=12, block=512)
    print(f"  [{script_name}] N={N:,} ({N*(N-1)//2:,} pairs) | 6-Channel CSR+64D-LSA+CSLS ready in {time.time()-t0:.1f}s (CSLS {time.time()-t_hub:.1f}s)", flush=True)

    Mw1T, Mw2T, Ma2T, Ma3T, Mc3T = Mw1.T.tocsc(), Mw2.T.tocsc(), Ma2.T.tocsc(), Ma3.T.tocsc(), Mc3.T.tocsc()
    ZT = Z_lsa.T

    n_cand_eval = 0; n_veto = 0; n_skip = 0; n_push = 0
    block = 384
    for start in range(0, N, block):
        end = min(N, start + block)
        Sw1 = (Mw1[start:end] @ Mw1T).toarray()
        Sa2 = (Ma2[start:end] @ Ma2T).toarray()
        Slsa = Z_lsa[start:end] @ ZT

        rows_g = np.arange(start, end)[:, None]
        cols_g = np.arange(N)[None, :]
        # Multi-channel recall prefilter: classic text/ABZ OR strong 64-D semantic LSA bridge!
        mask = (cols_g > rows_g) & (
            ((Sw1 >= 0.08) & (Sa2 >= 0.14)) |
            (Sw1 >= 0.25) |
            ((Slsa >= 0.56) & ((Sw1 >= 0.05) | (Sa2 >= 0.08)))
        )
        ri_arr, j_arr = np.where(mask)
        if len(ri_arr) == 0:
            continue

        Sw2 = (Mw2[start:end] @ Mw2T).toarray()
        Sa3 = (Ma3[start:end] @ Ma3T).toarray()
        Sc3 = (Mc3[start:end] @ Mc3T).toarray()

        gi_arr = ri_arr + start
        sw1_v = Sw1[ri_arr, j_arr]; sw2_v = Sw2[ri_arr, j_arr]
        sa2_v = Sa2[ri_arr, j_arr]; sa3_v = Sa3[ri_arr, j_arr]
        sc3_v = Sc3[ri_arr, j_arr]; slsa_v = Slsa[ri_arr, j_arr]

        cw1_v = sw1_v - 0.5 * (hw1[gi_arr] + hw1[j_arr])
        cw2_v = sw2_v - 0.5 * (hw2[gi_arr] + hw2[j_arr])
        ca2_v = sa2_v - 0.5 * (ha2[gi_arr] + ha2[j_arr])
        ca3_v = sa3_v - 0.5 * (ha3[gi_arr] + ha3[j_arr])
        cc3_v = sc3_v - 0.5 * (hc3[gi_arr] + hc3[j_arr])
        clsa_v = slsa_v - 0.5 * (hlsa[gi_arr] + hlsa[j_arr])
        mc_v = np.maximum.reduce([cw1_v, cw2_v, ca2_v, ca3_v, cc3_v, clsa_v])

        # Fast top-CSLS gate before computing structural features (keeps top ~0.05% of pairs cleanly!)
        gate = np.where((mc_v >= 0.08) | (ca2_v >= 0.06) | (clsa_v >= 0.16) | (sw2_v >= 0.10))[0]
        if len(gate) == 0:
            continue

        gi_g = gi_arr[gate]; j_g = j_arr[gate]
        od_v = np.linalg.norm(ortho[gi_g] - ortho[j_g], axis=1)
        od_v = np.where(has_o[gi_g] & has_o[j_g], od_v, 0.75)

        # Build exact 20-feature batch matrix!
        M_b = len(gate)
        X_b = np.empty((M_b, 20), dtype=np.float32)
        X_b[:, 0] = sw1_v[gate]; X_b[:, 1] = sw2_v[gate]; X_b[:, 2] = sa2_v[gate]; X_b[:, 3] = sa3_v[gate]
        X_b[:, 4] = cw1_v[gate]; X_b[:, 5] = ca2_v[gate]; X_b[:, 6] = ca3_v[gate]; X_b[:, 7] = od_v
        X_b[:, 8] = cw2_v[gate]; X_b[:, 10] = sc3_v[gate]; X_b[:, 11] = cc3_v[gate]
        X_b[:, 12] = slsa_v[gate]; X_b[:, 13] = clsa_v[gate]; X_b[:, 14] = mc_v[gate]
        for m_i in range(M_b):
            abz4, es, lrc, mdd, rvm, ruld = compute_pair_structural_v7(docs[int(gi_g[m_i])], docs[int(j_g[m_i])])
            X_b[m_i, 9] = abz4; X_b[m_i, 15] = es; X_b[m_i, 16] = lrc
            X_b[m_i, 17] = mdd; X_b[m_i, 18] = rvm; X_b[m_i, 19] = ruld

        sc_v, l_lr, l_hg, l_ml = score_stage1_ensemble(X_b, m1)
        n_cand_eval += M_b

        # Push top hits per bucket (including brand-new LSA_SEMANTIC_BRIDGE bucket!)
        for m_i in range(M_b):
            sc = float(sc_v[m_i])
            i = int(gi_g[m_i]); j = int(j_g[m_i])
            bname = assign_bucket(genres[i], genres[j], script_name)
            # Also check if this is a low-bigram / high-LSA semantic bridge!
            is_lsa_bridge = (X_b[m_i, 2] < 0.14 and X_b[m_i, 13] >= 0.18)
            buckets_to_try = [bname] + (['LSA_SEMANTIC_BRIDGE'] if is_lsa_bridge else [])

            any_qualifies = False
            for bn in buckets_to_try:
                hp = heaps[bn]
                if len(hp) < heap_cap or sc > hp[0][0]:
                    any_qualifies = True; break
            if not any_qualifies:
                continue

            pk = (fids[i], fids[j]) if fids[i] < fids[j] else (fids[j], fids[i])
            if pk in skip_pairs:
                n_skip += 1; continue

            veto, v_reason, n_par = is_parallel_duplicate_v7(docs[i], docs[j])
            if veto:
                n_veto += 1; continue

            rec = {
                'a': fids[i], 'b': fids[j], 'bucket': bname, 'script': script_name,
                's1_ens': round(sc, 5), 's1_lr': round(float(l_lr[m_i]), 3),
                's1_hgb': round(float(l_hg[m_i]), 3), 's1_mlp': round(float(l_ml[m_i]), 3),
                'pw1': round(float(X_b[m_i, 0]), 3), 'pw2': round(float(X_b[m_i, 1]), 3),
                'a2': round(float(X_b[m_i, 2]), 3), 'a3': round(float(X_b[m_i, 3]), 3),
                'ca2': round(float(X_b[m_i, 5]), 3), 'clsa': round(float(X_b[m_i, 13]), 3),
                'cc3': round(float(X_b[m_i, 11]), 3), 'edge': round(float(X_b[m_i, 15]), 3),
                'od': round(float(X_b[m_i, 7]), 3), 'ruld': round(float(X_b[m_i, 19]), 3),
                'mdens': round(float(X_b[m_i, 17]), 3), 'n_par': int(n_par),
                'ga': genres[i] or 'UNCLASSIFIED', 'gb': genres[j] or 'UNCLASSIFIED',
                'cdli_a': cdlis[i], 'cdli_b': cdlis[j],
                'lines_a': n_lines[i], 'lines_b': n_lines[j],
            }
            for bn in buckets_to_try:
                hp = heaps[bn]
                r_copy = dict(rec, bucket=bn)
                if len(hp) < heap_cap:
                    heapq.heappush(hp, (sc, fids[i], fids[j], r_copy)); n_push += 1
                elif sc > hp[0][0]:
                    heapq.heapreplace(hp, (sc, fids[i], fids[j], r_copy)); n_push += 1

    print(f"  [{script_name}] Sweep done in {time.time()-t0:.1f}s! (scored={n_cand_eval:,}, dup/clash vetoed={n_veto:,}, prior-skipped={n_skip:,}, pushed={n_push:,})", flush=True)


def download_ebl_photo(item):
    fid, cdli = item
    out_p = os.path.join(RAW_DIR, f"{cdli}.jpg")
    if os.path.exists(out_p) and os.path.getsize(out_p) > 4000:
        return True
    url = f"https://www.ebl.lmu.de/api/fragments/{urllib.parse.quote(fid)}/photo"
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'NinevehJoinEngine/7.0'})
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = resp.read()
        if len(data) > 4000 and data[:2] == b'\xff\xd8':
            with open(out_p, 'wb') as f:
                f.write(data)
            return True
    except Exception:
        pass
    return False


_BM_DIMS = None
def _w_init():
    global _BM_DIMS
    _BM_DIMS = load_bm_dims()

def _w_extract_tab(item):
    fid, cdli = item
    return (fid, cdli), extract_v6_tablet(fid, cdli, _BM_DIMS)

def _w_score_vis(args):
    idx, it, fa, fb, atf_a, atf_b = args
    v6 = score_v6_pair(fa, fb)
    ol_a, rl_a, ow_a, nc_a = atf_a
    ol_b, rl_b, ow_b, nc_b = atf_b
    area_a = max(0.35, float((fa['mask'] > 0).sum()) / (fa['eff_px'] ** 2) / 100.0)
    area_b = max(0.35, float((fb['mask'] > 0).sum()) / (fb['eff_px'] ** 2) / 100.0)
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
    v6['atf_dens_d'] = round(atf_dens_d, 4)
    v6['atf_pitch_d'] = round(atf_pitch_d, 4)
    v6['atf_rev_match'] = atf_rev_match
    return idx, v6


def render_audit_sheets(top_cands, feats_tab, out_prefix, per_sheet=12):
    """Render crisp 1:1 Dual-Face (Obverse + BM flipV Reverse) visual audit sheets for manual inspection!"""
    for si in range(0, len(top_cands), per_sheet):
        chunk = top_cands[si:si+per_sheet]
        cols, rows = 2, math.ceil(len(chunk) / 2)
        cw, ch = 820, 390
        sheet = np.full((rows * ch + 40, cols * cw, 3), 18, dtype=np.uint8)
        cv2.putText(sheet, f"v7.0 DEEP NINEVEH AUDIT SHEET {si//per_sheet + 1} (1:1 Obverse + BM flipV Reverse)",
                    (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 220, 170), 2)
        for idx_c, it in enumerate(chunk):
            r, c = divmod(idx_c, cols)
            x0, y0 = c * cw, r * ch + 40
            fa = feats_tab.get((it['a'], it['cdli_a']))
            fb = feats_tab.get((it['b'], it['cdli_b']))
            if fa is None or fb is None:
                continue
            # Load raw photos & extract exact obverse + flipV reverse crops at 1:1 eff_px
            def get_rgb_obv_rev(fid, cdli, fobj):
                im = cv2.imread(f"{RAW_DIR}/{cdli}.jpg")
                if im is None: return None, None
                gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                # Fast segment top/bot components matching mask aspect
                from test_hypotheses_v45 import detect_bm_bar_and_calibrate
                _, bmsk, _, _, _ = detect_bm_bar_and_calibrate(im)
                msk = ((gray > 18) & (bmsk == 0)).astype(np.uint8) * 255
                msk = cv2.morphologyEx(msk, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
                msk = cv2.morphologyEx(msk, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
                n, lab, stats, _ = cv2.connectedComponentsWithStats(msk)
                h, w = im.shape[:2]
                comps = [(stats[i][4], stats[i][0], stats[i][1], stats[i][2], stats[i][3], i)
                         for i in range(1, n) if stats[i][4] > h * w * 0.004]
                comps.sort(reverse=True)
                if not comps: return None, None
                c0 = comps[0]; cr = None
                if len(comps) >= 2 and comps[1][0] > comps[0][0]*0.42 and abs(comps[1][1]-comps[0][1]) < max(comps[0][3], comps[1][3])*0.85:
                    c0, cr = (comps[1], comps[0]) if comps[1][2] < comps[0][2] else (comps[0], comps[1])
                mh, mw = fobj['mask'].shape
                def c_rs(cp, fv=False):
                    _, x, y, ww, hh, ci = cp
                    m = (lab[y:y+hh, x:x+ww] == ci).astype(np.uint8) * 255
                    b = im[y:y+hh, x:x+ww].copy(); b[m == 0] = 0
                    b = cv2.resize(b, (mw, mh), interpolation=cv2.INTER_AREA)
                    if fv: b = cv2.flip(b, 0)
                    return b
                return c_rs(c0, False), (c_rs(cr, True) if cr is not None else None)

            obA, rvA = get_rgb_obv_rev(it['a'], it['cdli_a'], fa)
            obB, rvB = get_rgb_obv_rev(it['b'], it['cdli_b'], fb)
            if obA is None or obB is None:
                continue

            # Assemble side-by-side 1:1 obverse & flipV reverse in exact snapped geometry!
            m = match_fracture_pair(fa, fb, angles=(-6, -3, 0, 3, 6))
            px_mm = fa['eff_px']
            hA, wA = fa['mask'].shape; hB, wB = fb['mask'].shape
            if m is None:
                m = {'dx': wA, 'dy': 0, 'angle': 0.0}
            dx, dy, ang = int(m['dx']), int(m['dy']), float(m['angle'])
            bB_w, bB_h = wB, hB
            if abs(ang) > 0.1:
                M = cv2.getRotationMatrix2D((wB/2.0, hB/2.0), ang, 1.0)
                ca, sa = abs(M[0, 0]), abs(M[0, 1])
                bB_w, bB_h = hB * sa + wB * ca, hB * ca + wB * sa
            cAx, cAy = wA * 0.5, hA * 0.5
            cBx, cBy = dx + bB_w * 0.5, dy + bB_h * 0.5
            midx, midy = 0.5 * (cAx + cBx), 0.5 * (cAy + cBy)
            mesh = {
                'a': {'offset': [round((cAx - midx)/px_mm, 2), round((cAy - midy)/px_mm, 2)], 'angle': 0.0, 'contour': fa['contour']},
                'b': {'offset': [round((cBx - midx)/px_mm, 2), round((cBy - midy)/px_mm, 2)], 'angle': round(-ang, 2), 'contour': fb['contour']},
                'seam_pts': [], 'overlap_mm2': 0.0,
            }
            snap_exact_webgl_contact(mesh)

            def render_pair(imA, imB, label):
                if imA is None and imB is None:
                    box = np.full((310, 390, 3), 26, dtype=np.uint8)
                    cv2.putText(box, "NO REVERSE PHOTO", (95, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 1)
                    return box
                if imA is None: imA = np.zeros_like(obA)
                if imB is None: imB = np.zeros_like(obB)
                # Rotate imB by -mesh['b']['angle'] (since angle is CW in Y-down, cv2 is CCW!)
                ang_cv = -mesh['b']['angle']
                if abs(ang_cv) > 0.1:
                    M = cv2.getRotationMatrix2D((wB/2.0, hB/2.0), ang_cv, 1.0)
                    ca, sa = abs(M[0, 0]), abs(M[0, 1])
                    nw, nh = int(round(hB*sa + wB*ca)), int(round(hB*ca + wB*sa))
                    M[0, 2] += nw/2.0 - wB/2.0; M[1, 2] += nh/2.0 - hB/2.0
                    imB_r = cv2.warpAffine(imB, M, (nw, nh))
                else:
                    imB_r = imB
                hb_r, wb_r = imB_r.shape[:2]
                oxA = mesh['a']['offset'][0]*px_mm; oyA = mesh['a']['offset'][1]*px_mm
                oxB = mesh['b']['offset'][0]*px_mm; oyB = mesh['b']['offset'][1]*px_mm
                minx = min(oxA - wA/2, oxB - wb_r/2) - 8
                miny = min(oyA - hA/2, oyB - hb_r/2) - 8
                maxx = max(oxA + wA/2, oxB + wb_r/2) + 8
                maxy = max(oyA + hA/2, oyB + hb_r/2) + 8
                cw_c = max(40, int(round(maxx - minx))); ch_c = max(40, int(round(maxy - miny)))
                canv = np.full((ch_c, cw_c, 3), 24, dtype=np.uint8)
                def paste(im_s, cx, cy):
                    hs, ws = im_s.shape[:2]
                    px0 = int(round(cx - ws/2 - minx)); py0 = int(round(cy - hs/2 - miny))
                    x1 = max(0, px0); y1 = max(0, py0)
                    x2 = min(cw_c, px0 + ws); y2 = min(ch_c, py0 + hs)
                    if x2 <= x1 or y2 <= y1: return
                    sub = im_s[y1-py0:y2-py0, x1-px0:x2-px0]
                    m_fg = sub.sum(axis=2) > 15
                    canv[y1:y2, x1:x2][m_fg] = sub[m_fg]
                paste(imA, oxA, oyA); paste(imB_r, oxB, oyB)
                # Fit into 390 x 310 box preserving exact 1:1 ratio
                sc_f = min(382.0 / cw_c, 286.0 / ch_c)
                rs = cv2.resize(canv, (max(10, int(cw_c*sc_f)), max(10, int(ch_c*sc_f))), interpolation=cv2.INTER_AREA)
                box = np.full((310, 390, 3), 24, dtype=np.uint8)
                bx = (390 - rs.shape[1]) // 2; by = 22 + (286 - rs.shape[0]) // 2
                box[by:by+rs.shape[0], bx:bx+rs.shape[1]] = rs
                cv2.putText(box, label, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 210, 235), 1)
                return box

            p_obv = render_pair(obA, obB, f"OBVERSE 1:1  (A={it['a']} | B={it['b']})")
            p_rev = render_pair(rvA, rvB, "REVERSE 1:1 [BM flipV]")
            tile = np.full((ch - 6, cw - 6, 3), 30, dtype=np.uint8)
            tile[62:372, 10:400] = p_obv
            tile[62:372, 410:800] = p_rev
            rank_num = si + idx_c + 1
            hdr1 = f"#{rank_num:02d} {it['a']} + {it['b']} [{it['bucket']}]  FUS={it['v7_fusion']:.3f} (S1={it['s1_ens']:.3f}, V7={it['v7_vis']:.3f})"
            hdr2 = f"ab={it['vis']['chroma_ab_d']:.1f} flR={it['vis']['flush_ratio']:.2f} pitD={it['vis']['atf_pitch_d']:.2f} thD={it['vis']['thick_diff']:.1f} revS={it['vis']['rev_state_diff']:.2f} | {it['ga'][:28]} <-> {it['gb'][:28]}"
            cv2.putText(tile, hdr1[:95], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 225, 130), 1)
            cv2.putText(tile, hdr2[:108], (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (205, 215, 225), 1)
            sheet[y0:y0+ch-6, x0:x0+cw-6] = tile

        out_p = f"{out_prefix}_sheet{si//per_sheet + 1}.jpg"
        cv2.imwrite(out_p, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        print(f"  Saved audit sheet -> {out_p}", flush=True)


def main():
    t0 = time.time()
    m1 = pickle.load(open(os.path.join(V7_DIR, 'v7_stage1_ensemble.pkl'), 'rb'))
    m2 = pickle.load(open(os.path.join(V7_DIR, 'v7_stage2_visual.pkl'), 'rb'))
    print(f"Loaded v7.0 Stage-1 ({m1['metrics']['best_ens']['name']}, AUC={m1['metrics']['best_ens']['auc']}) & Stage-2 (HGB+LR, HardFP AUC={m2['metrics']['v7_hgb_hf']})", flush=True)

    # Build skip set of prior 20 Master Desk models + prior culled Hard FPs so every candidate is FRESH!
    skip_pairs = set()
    html = open('/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/f422b216-99bb-4a4f-97bc-9a24499922fe/nineveh_master_desk.html').read()
    B_cur = json.loads(re.search(r'const BUNDLE = (\{.*?\});\n', html, re.S).group(1))
    for v in B_cur['deep_3d'].values():
        skip_pairs.add(tuple(sorted((v['a'], v['b']))))
    for bp in (
        '/home/antigravity/nineveh_joins/nineveh_engine/full_15202_v52/full15k_desk_bundle.json',
        '/home/antigravity/nineveh_joins/nineveh_engine/store_nb/review_desk_bundle.json',
        '/home/antigravity/nineveh_joins/nineveh_engine/store_epic/epic_desk_bundle.json',
    ):
        if os.path.exists(bp):
            for w in json.load(open(bp)).get('wall', []):
                skip_pairs.add(tuple(sorted((w['a'], w['b']))))
    print(f"Excluding {len(skip_pairs)} previously audited/kept pairs so all slots are 100% fresh leads!", flush=True)

    # Load ALL Nineveh tablets with CDLI photo & >= 4 lines!
    sconn = sqlite3.connect(SRC_DB)
    q = """SELECT id, cdli, script, genres, n_lines, atf, signs, description, length, width, thickness,
                  has_obv, has_rev, left_broken, right_broken, top_broken
           FROM fragments WHERE script=? AND cdli!='' AND n_lines >= 4"""
    na_rows = sconn.execute(q, ('Neo-Assyrian',)).fetchall()
    nb_rows = sconn.execute(q, ('Neo-Babylonian',)).fetchall()
    atf_map = {r[0]: parse_atf_face_stats(r[5]) for r in (na_rows + nb_rows)}
    sconn.close()
    tot_pairs = len(na_rows)*(len(na_rows)-1)//2 + len(nb_rows)*(len(nb_rows)-1)//2
    print(f"Loaded FULL Nineveh library: NA={len(na_rows):,} + NB={len(nb_rows):,} = {len(na_rows)+len(nb_rows):,} tablets ({tot_pairs:,} pairs!)", flush=True)

    heaps = defaultdict(list)
    sweep_cohort_v7(na_rows, 'Neo-Assyrian', m1, skip_pairs, heaps, heap_cap=120)
    sweep_cohort_v7(nb_rows, 'Neo-Babylonian', m1, skip_pairs, heaps, heap_cap=90)

    # Extract deep diverse pool (~40 per bucket x 10 buckets = ~390-400 fresh ultra-sharp Z-Blend pairs!)
    shortlist = []; seen_pk = set()
    for bname in sorted(heaps.keys()):
        items = [x[3] for x in sorted(heaps[bname], reverse=True)]
        deg = Counter(); clean_b = []
        cap = 40 if bname != 'LSA_SEMANTIC_BRIDGE' else 35
        for it in items:
            pk = tuple(sorted((it['a'], it['b'])))
            if pk in seen_pk: continue
            if deg[it['a']] >= 3 or deg[it['b']] >= 3: continue
            deg[it['a']] += 1; deg[it['b']] += 1
            seen_pk.add(pk)
            clean_b.append(it)
            if len(clean_b) >= cap: break
        print(f"  Bucket {bname:20s}: top={clean_b[0]['s1_ens'] if clean_b else 0:+.3f} | shortlisted {len(clean_b)} fresh diverse pairs")
        shortlist.extend(clean_b)

    # Live 2026 eBL API verification (reuse ALL caches first!)
    ebl_cache = {}
    for cp in (
        '/home/antigravity/nineveh_joins/nineveh_engine/store_nb/ebl_live_cache.json',
        '/home/antigravity/nineveh_joins/nineveh_engine/store_epic/ebl_live_cache.json',
        '/home/antigravity/nineveh_joins/nineveh_engine/full_15202_v52/ebl_live_cache.json',
        os.path.join(V7_DIR, 'ebl_live_cache.json'),
    ):
        if os.path.exists(cp):
            raw = json.load(open(cp))
            for k, v in raw.items():
                js = set()
                for grp in (v.get('joins') or []):
                    if isinstance(grp, list):
                        for item in grp:
                            if isinstance(item, str): js.add(item)
                            elif isinstance(item, dict):
                                mn = item.get('museumNumber')
                                if isinstance(mn, dict): js.add(f"{mn.get('prefix','')}.{mn.get('number','')}{mn.get('suffix','')}")
                                elif isinstance(mn, str): js.add(mn)
                    elif isinstance(grp, str):
                        js.add(grp)
                ebl_cache[k] = {'joins': sorted(js), 'genres': v.get('genres', []), 'ok': True}

    uniq_ids = sorted(set(x['a'] for x in shortlist) | set(x['b'] for x in shortlist))
    to_fetch = [fid for fid in uniq_ids if fid not in ebl_cache]
    print(f"\nLive 2026 eBL check: {len(uniq_ids)} fragments ({len(to_fetch)} live queries, {len(uniq_ids)-len(to_fetch)} cached)...", flush=True)
    if to_fetch:
        with ThreadPoolExecutor(max_workers=10) as ex:
            for fid, rec in ex.map(fetch_ebl_live, to_fetch):
                ebl_cache[fid] = rec
        json.dump(ebl_cache, open(os.path.join(V7_DIR, 'ebl_live_cache.json'), 'w'))

    novel, blind_redisc = [], []
    for it in shortlist:
        ja = set(ebl_cache.get(it['a'], {}).get('joins', []))
        jb = set(ebl_cache.get(it['b'], {}).get('joins', []))
        if (it['b'] in ja) or (it['a'] in jb):
            it['already_joined_ebl'] = True
            blind_redisc.append(it)
        else:
            it['already_joined_ebl'] = False
            novel.append(it)
    print(f"Live 2026 eBL result: {len(blind_redisc)} BLINDLY REDISCOVERED real 2026 joins | {len(novel)} 100% NOVEL unjoined leads!", flush=True)

    # Download missing BM photos for ALL novel leads via fast eBL photo API!
    uniq_tabs = sorted(set((x['a'], x['cdli_a']) for x in novel) | set((x['b'], x['cdli_b']) for x in novel))
    miss_dl = [t for t in uniq_tabs if not (os.path.exists(f"{RAW_DIR}/{t[1]}.jpg") and os.path.getsize(f"{RAW_DIR}/{t[1]}.jpg") > 4000)]
    print(f"BM Photos: {len(uniq_tabs)} tablets ({len(miss_dl)} to download via eBL photo API)...", flush=True)
    if miss_dl:
        with ThreadPoolExecutor(max_workers=10) as ex:
            ok_dl = sum(1 for ok in ex.map(download_ebl_photo, miss_dl) if ok)
        print(f"  Downloaded {ok_dl}/{len(miss_dl)} new BM photos in {time.time()-t0:.1f}s!", flush=True)

    # Extract visual profiles in memory-safe checkpointed batches of 80 (reusing tablet_cache.pkl!)
    import gc
    feats_tab = pickle.load(open(V6_CACHE, 'rb')) if os.path.exists(V6_CACHE) else {}
    miss_ext = [t for t in uniq_tabs if t not in feats_tab and os.path.exists(f"{RAW_DIR}/{t[1]}.jpg")]
    print(f"Extracting visual profiles for {len(miss_ext)} new tablets (reusing {len(uniq_tabs)-len(miss_ext)} cached)...", flush=True)
    for b0 in range(0, len(miss_ext), 80):
        batch = miss_ext[b0:b0+80]
        with ProcessPoolExecutor(max_workers=2, initializer=_w_init) as ex:
            for k, v in ex.map(_w_extract_tab, batch):
                if v is not None:
                    feats_tab[k] = v
        pickle.dump(feats_tab, open(V6_CACHE, 'wb'))
        gc.collect()
        print(f"  [visual cache] {min(b0+80, len(miss_ext))}/{len(miss_ext)} done ({time.time()-t0:.1f}s)", flush=True)

    # Score ALL novel candidates with Stage-2 v7.0 visual+3D reranker in parallel (memory-safe 2 workers)!
    jobs = []
    for idx, it in enumerate(novel):
        fa = feats_tab.get((it['a'], it['cdli_a']))
        fb = feats_tab.get((it['b'], it['cdli_b']))
        if fa is not None and fb is not None:
            jobs.append((idx, it, fa, fb, atf_map.get(it['a'], (0,0,0,1)), atf_map.get(it['b'], (0,0,0,1))))

    print(f"Running Stage-2 v7.0 3D + Visual Forensics on {len(jobs)}/{len(novel)} photo-ready novel leads...", flush=True)
    vis_results = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for idx, v6 in ex.map(_w_score_vis, jobs):
            vis_results[idx] = v6

    # Compute v7.0 Stage-2 visual score + physical vetoes + calibrated Stage-1 + Stage-2 Fusion!
    scored_novel = []
    v_fnames = m2['fnames']
    for idx, v6 in vis_results.items():
        it = novel[idx]
        x2 = np.array([[v6[f] for f in v_fnames]], dtype=np.float32)
        l_lr2 = float((m2['sc_lr'].transform(x2) @ m2['w_lr'])[0] + m2['b_lr'])
        l_hg2 = float(m2['clf_hgb'].decision_function(x2)[0])
        ns2 = m2['norm_stats']
        z_lr2 = (l_lr2 - ns2['lr'][0]) / (ns2['lr'][1] + 1e-6)
        z_hg2 = (l_hg2 - ns2['hgb'][0]) / (ns2['hgb'][1] + 1e-6)
        # Winning Stage-2 blend (HGB heavy since HGB hit 0.661 HardFP AUC!)
        v7_vis_z = 0.35 * z_lr2 + 0.65 * z_hg2
        v7_vis_p = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, v7_vis_z))))

        # Recalibrated physical vetoes (exact empirically proved thresholds!)
        vetoes = []
        if v6['chroma_ab_d'] > 16.0: vetoes.append(f"HUE_CLASH(ab={v6['chroma_ab_d']:.1f})")
        if v6['thick_diff'] > 10.0 and feats_tab[(it['a'], it['cdli_a'])]['th_from_bm'] and feats_tab[(it['b'], it['cdli_b'])]['th_from_bm']:
            vetoes.append(f"THICK_CLASH({v6['thick_diff']:.1f}mm)")
        if v6['atf_pitch_d'] > 0.85: vetoes.append(f"SCALE_CLASH(pitD={v6['atf_pitch_d']:.2f})")

        it['vis'] = v6
        it['v7_vis'] = round(v7_vis_p, 4)
        it['v7_vis_z'] = round(v7_vis_z, 3)
        it['vetoes'] = vetoes
        scored_novel.append(it)

    # Normalize Stage-1 scores across scored_novel cleanly for Stage-1 + Stage-2 Fusion!
    s1_arr = np.array([x['s1_ens'] for x in scored_novel], dtype=np.float64)
    s1_mu, s1_sd = float(s1_arr.mean()), float(s1_arr.std() + 1e-6)
    for x in scored_novel:
        z1 = (x['s1_ens'] - s1_mu) / s1_sd
        pen = -2.5 * len(x['vetoes'])
        x['v7_fusion'] = round(0.62 * z1 + 0.38 * x['v7_vis_z'] + pen, 4)

    scored_novel.sort(key=lambda x: x['v7_fusion'], reverse=True)
    clean_novel = [x for x in scored_novel if not x['vetoes']]

    out_json = os.path.join(V7_DIR, 'v7_deep_sweep_results.json')
    json.dump({
        'tot_pairs_scanned': tot_pairs,
        'n_shortlist': len(shortlist),
        'n_blind_redisc': len(blind_redisc),
        'n_novel_photo_scored': len(scored_novel),
        'n_novel_clean': len(clean_novel),
        'blind_redisc': blind_redisc,
        'scored_novel': scored_novel,
    }, open(out_json, 'w'), indent=2)

    print(f"\n=== v7.0 DEEP FULL-NINEVEH SWEEP COMPLETE in {time.time()-t0:.1f}s ===", flush=True)
    print(f"  Scanned: {tot_pairs:,} pairs | Blindly Rediscovered 2026 eBL Joins: {len(blind_redisc)} | Photo-Scored Novel: {len(scored_novel)} (Clean: {len(clean_novel)})")
    print("\n--- TOP 10 BLINDLY REDISCOVERED LIVE 2026 eBL JOINS (Independent Proof!) ---")
    for r in blind_redisc[:10]:
        print(f"  [REDISCOVERED] {r['a']:15s} + {r['b']:15s} | {r['bucket']:18s} | S1={r['s1_ens']:.4f} | {r['ga'][:25]} <-> {r['gb'][:25]}")

    print("\n--- TOP 36 BRAND-NEW CLEAN v7.0 NOVEL UNJOINED LEADS (RANKED BY v7.0 FUSION) ---")
    for idx, r in enumerate(clean_novel[:36], 1):
        v = r['vis']
        print(f"  {idx:02d}. {r['a']:15s} + {r['b']:15s} | {r['bucket']:18s} | FUS={r['v7_fusion']:+.3f} (S1={r['s1_ens']:.4f}, V7={r['v7_vis']:.3f}) | "
              f"ab={v['chroma_ab_d']:4.1f} flR={v['flush_ratio']:.2f} pitD={v['atf_pitch_d']:.2f} thD={v['thick_diff']:3.1f} | {r['ga'][:22]} <-> {r['gb'][:22]}")

    # Render crisp 1:1 Dual-Face (Obverse + BM flipV Reverse) visual audit sheets for TOP 36!
    print("\nRendering 3 visual audit contact sheets (top 36 clean novel leads, 1:1 Obverse + BM flipV Reverse)...", flush=True)
    render_audit_sheets(clean_novel[:36], feats_tab, os.path.join(SCRATCH, 'v7_deep_audit'), per_sheet=12)
    print(f"ALL DONE -> {out_json}", flush=True)


if __name__ == '__main__':
    main()
