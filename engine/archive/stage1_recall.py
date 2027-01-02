import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import os, sys, json, math, time, re, sqlite3
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
import cv2

STORE_DIR = f'{LEGACY_STATE}/store_nb'
SRC_DB = f'{DATA_DIR}/kuyunjik.sqlite'
FEAT_DB = os.path.join(STORE_DIR, 'features.sqlite')
CURV_NPZ = os.path.join(STORE_DIR, 'curvelets.npz')

def procrustes_2d(ptsA, ptsB):
    """
    Closed-form 2D rigid alignment mapping ptsB -> ptsA (min ||R*ptsB + t - ptsA||^2).
    ptsA, ptsB: (K, 2) float32 in mm (paired in matching order: ptsB already reversed!).
    Returns (angle_deg, tx, ty, rms_mm).
    """
    cA = ptsA.mean(axis=0)
    cB = ptsB.mean(axis=0)
    A0 = ptsA - cA
    B0 = ptsB - cB
    H = B0.T @ A0
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    angle_deg = float(math.degrees(math.atan2(R[1, 0], R[0, 0])))
    # Apply R and compute translation
    B_rot = (R @ ptsB.T).T
    t = cA - B_rot.mean(axis=0)
    rms = float(np.sqrt(np.mean(np.sum((B_rot + t - ptsA) ** 2, axis=1))))
    return angle_deg, float(t[0]), float(t[1]), rms

def fast_poly_overlap_check(cntA, cntB, angle_deg, tx, ty):
    """
    Rasterize two distilled 2mm contours onto a tiny 1 px/mm canvas to verify near-zero interior overlap
    and measure total seam contact length in ~0.3 ms!
    """
    if len(cntA) < 6 or len(cntB) < 6:
        return 999.0, 0.0
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    R = np.array([[c, -s], [s, c]], dtype=np.float32)
    pA = np.array(cntA, dtype=np.float32)
    pB = (np.array(cntB, dtype=np.float32) @ R.T) + np.array([tx, ty], dtype=np.float32)
    all_p = np.vstack([pA, pB])
    mn = np.floor(all_p.min(axis=0)).astype(int) - 4
    mx = np.ceil(all_p.max(axis=0)).astype(int) + 4
    W, H = int(mx[0] - mn[0]), int(mx[1] - mn[1])
    if W <= 0 or H <= 0 or W > 500 or H > 500:
        return 999.0, 0.0
    mA = np.zeros((H, W), dtype=np.uint8)
    mB = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(mA, [np.round(pA - mn).astype(np.int32)], 1)
    cv2.fillPoly(mB, [np.round(pB - mn).astype(np.int32)], 1)
    # Eroded interior overlap (allows 1mm chipped rim tolerance)
    k3 = np.ones((3, 3), np.uint8)
    inA = cv2.erode(mA, k3, iterations=1)
    inB = cv2.erode(mB, k3, iterations=1)
    ov_mm2 = float(((inA > 0) & (inB > 0)).sum())
    # Contact length = boundary of B within 2mm of boundary of A
    dA = cv2.dilate(mA, np.ones((5, 5), np.uint8), iterations=1) - inA
    eB = mB - inB
    contact_mm = float(((dA > 0) & (eB > 0)).sum()) * 0.75
    return ov_mm2, contact_mm

def run_stage1():
    t0 = time.time()
    conn_f = sqlite3.connect(FEAT_DB)
    f_rows = conn_f.execute('''
        SELECT id, cdli, genres, n_lines, w_mm, h_mm, th_med, th_json, pitch_mm,
               clay_lab, scorch_std, firing_holes, intact_bits, contour_json, rev_contour_json, row_phase_json
        FROM distilled
    ''').fetchall()
    conn_f.close()

    dist = {}
    for r in f_rows:
        dist[r[0]] = {
            'id': r[0], 'cdli': r[1], 'genres': r[2], 'n_lines': r[3],
            'w_mm': r[4], 'h_mm': r[5], 'th_med': r[6], 'th': json.loads(r[7]),
            'pitch_mm': r[8], 'clay_lab': np.array(json.loads(r[9]), dtype=np.float32),
            'scorch_std': r[10], 'firing_holes': r[11], 'intact_bits': r[12],
            'contour': json.loads(r[13]), 'rev_contour': json.loads(r[14]),
            'row_phase': np.array(json.loads(r[15]), dtype=np.float32) if r[15] else np.zeros(0, np.float32),
        }
    print(f"Loaded {len(dist)} distilled Neo-Babylonian tablets ({len(dist)*(len(dist)-1)//2:,} possible pairs).")

    # Load text & ABZ signs for anti-duplication + Channel B rare-word recall
    conn_s = sqlite3.connect(SRC_DB)
    txt_rows = conn_s.execute("SELECT id, atf, signs FROM fragments WHERE script='Neo-Babylonian' AND cdli!=''").fetchall()
    conn_s.close()

    STOP = {
        'šum-ma','a-na','i-na','ša₂','u₂-ul','la-a','il-lak','i-šak-kan','i-mat','i-bal-luṭ',
        'ta-sak₃','ta-ra-bak','tuš-bat','1-niš','ma-la','šum-šu₂','a-me-lu','LUGAL','DINGIR',
        'KUR-šu₂','E₂-šu₂','ŠU-šu₂','IGI-šu₂','SAG.DU-su','ka-la','gim-ri','ul-tu','it-ti',
        'muh-hi','pa-ni','ar-ki','ki-ma','e-li','a-di','iš-tu','šu-a-tu',
    }
    abz3 = {}
    word_inv = defaultdict(list)
    for fid, atf, signs in txt_rows:
        if fid not in dist:
            continue
        lines_3g = []
        for ln in (signs or '').splitlines():
            toks = [t for t in ln.split() if t.startswith('ABZ')]
            if len(toks) >= 3:
                lines_3g.append(set((toks[i], toks[i+1], toks[i+2]) for i in range(len(toks)-2)))
        abz3[fid] = lines_3g
        wset = set()
        for ln in (atf or '').splitlines():
            s = ln.strip()
            if not re.match(r"^\d+'?\.", s):
                continue
            body = re.sub(r"^\d+'?\.\s*", "", s)
            body = re.sub(r"\(\$.*?\$\)", " ", body)
            body = re.sub(r"[\[\]#\?\!\<\>\(\)]", "", body)
            for tok in body.split():
                t = tok.strip(".,;:")
                if len(t) >= 5 and t not in STOP and ('-' in t or '{' in t or '.' in t) and not re.fullmatch(r"[xX\.\-\d]+", t):
                    wset.add(t)
        for w in wset:
            word_inv[w].append(fid)

    def abz_dup(a, b):
        la, lb = abz3.get(a, []), abz3.get(b, [])
        if not la or not lb:
            return 0.0
        all_b = set().union(*lb)
        all_a = set().union(*la)
        return round(max(sum(1 for s in la if s & all_b)/len(la), sum(1 for s in lb if s & all_a)/len(lb)), 2)

    # =================== CHANNEL A: O(N log N) 1D COMPLEMENTARY CURVELET ANN ===================
    t_ann = time.time()
    npz = np.load(CURV_NPZ, allow_pickle=True)
    frag_ids = npz['frag_ids']
    feats = npz['feats']   # (M, 24)
    pts = npz['pts']       # (M, 24, 2)
    meta = npz['meta']     # (M, 3): frag_idx, chord_ang, jagged
    M = len(feats)
    print(f"Building cKDTree on {M:,} broken-only 24D fracture curvelets...")

    # Augment 24D curvature with 2D unit chord direction (weighted 0.45 so opposite directions cluster!)
    ang = meta[:, 1]
    X_index = np.hstack([feats, (0.45 * np.cos(ang))[:, None], (0.45 * np.sin(ang))[:, None]]).astype(np.float32)
    # Exact complementary query: negated reversed curvature + opposite chord direction (+pi -> -cos, -sin)!
    X_query = np.hstack([-feats[:, ::-1], (-0.45 * np.cos(ang))[:, None], (-0.45 * np.sin(ang))[:, None]]).astype(np.float32)

    tree = cKDTree(X_index)
    dists, nbrs = tree.query(X_query, k=14, workers=-1)
    print(f"cKDTree ANN query over {M:,} curvelets completed in {time.time()-t_ann:.2f}s!")

    # Map each unique CDLI photo to a canonical representative fragment (most lines, shortest ID)
    # so already-joined fragments sharing a single CDLI photo don't spam the candidate queue!
    cdli_reps = {}
    for fid, d in dist.items():
        p = d['cdli']
        prev = cdli_reps.get(p)
        if prev is None or (d['n_lines'], -len(fid), fid) > (dist[prev]['n_lines'], -len(prev), prev):
            cdli_reps[p] = fid
    print(f"Unique CDLI photographs among {len(dist)} Neo-Babylonian rows: {len(cdli_reps)}")

    # Aggregate best complementary curvelet hits per unique CDLI photo pair
    best_geo_pair = {}
    f_idx_arr = meta[:, 0].astype(np.int32)
    jag_arr = meta[:, 2]

    for i in range(M):
        fa_idx = f_idx_arr[i]
        a_raw = str(frag_ids[fa_idx])
        da = dist.get(a_raw)
        if not da:
            continue
        pa = da['cdli']
        if cdli_reps[pa] != a_raw:
            continue
        for rank_k in range(14):
            j = int(nbrs[i, rank_k])
            d_val = float(dists[i, rank_k])
            if d_val > 0.52:  # Tight curvature match threshold
                break
            fb_idx = f_idx_arr[j]
            if fa_idx == fb_idx:
                continue
            b_raw = str(frag_ids[fb_idx])
            db = dist.get(b_raw)
            if not db:
                continue
            pb = db['cdli']
            if pa == pb or cdli_reps[pb] != b_raw:
                continue
            a, b = (a_raw, b_raw) if a_raw < b_raw else (b_raw, a_raw)
            pair_key = (a, b)
            # Fast metric blocking: line pitch & thickness compatibility!
            pA, pB = da['pitch_mm'], db['pitch_mm']
            if pA and pB and abs(pA - pB) / max(pA, pB) > 0.16:
                continue
            tA, tB = da['th_med'], db['th_med']
            if tA and tB and abs(tA - tB) > 9.0:
                continue
            # Soft score favors jagged matching teeth & small curvature L2 distance!
            jag_min = min(float(jag_arr[i]), float(jag_arr[j]))
            curv_sc = (0.55 - d_val) * (1.0 + 6.0 * jag_min)
            prev = best_geo_pair.get(pair_key)
            if prev is None or curv_sc > prev[0]:
                best_geo_pair[pair_key] = (curv_sc, d_val, i, j)

    print(f"Channel A raw curvelet pairs passing pitch/thickness block: {len(best_geo_pair):,}. Running 0.3ms Procrustes+overlap check on top 4,500...")
    top_curv = sorted(best_geo_pair.items(), key=lambda kv: kv[1][0], reverse=True)[:4500]
    chanA = {}
    for (a, b), (curv_sc, d_val, ci, cj) in top_curv:
        # Ensure ci belongs to a, cj belongs to b
        if str(frag_ids[f_idx_arr[ci]]) != a:
            ci, cj = cj, ci
        ang_deg, tx, ty, rms = procrustes_2d(pts[ci], pts[cj][::-1])
        # Cuneiform orientation lock: must align within +/- 10 deg (or ~180 deg if one photographed upside down!)
        if not (abs(ang_deg) <= 10.5 or abs(abs(ang_deg) - 180.0) <= 10.5):
            continue
        if rms > 1.65:
            continue
        ov_mm2, contact_mm = fast_poly_overlap_check(dist[a]['contour'], dist[b]['contour'], ang_deg, tx, ty)
        if ov_mm2 > 14.0 or contact_mm < 14.0:
            continue
        dup = abz_dup(a, b)
        if dup >= 0.45:
            continue
        dE = float(np.linalg.norm(dist[a]['clay_lab'] - dist[b]['clay_lab']))
        # Soft clay-scorch adjustment (NZ Earthworks Lesson #4: soft penalty, never hard delete!)
        scorch_allow = max(dist[a]['scorch_std'], dist[b]['scorch_std'])
        clay_pen = max(0.0, (dE - (18.0 + 0.25 * scorch_allow)) * 0.12)
        stage1_sc = round(curv_sc * 40.0 + contact_mm * 1.4 - rms * 14.0 - ov_mm2 * 1.2 - clay_pen, 2)
        chanA[(a, b)] = {
            'a': a, 'b': b, 'channel': 'curvelet_ann',
            'stage1_geo': stage1_sc, 'curv_dist': round(d_val, 3), 'rms_mm': round(rms, 2),
            'init_ang': round(ang_deg, 1), 'init_tx': round(tx, 1), 'init_ty': round(ty, 1),
            'fast_contact_mm': round(contact_mm, 1), 'fast_ov_mm2': round(ov_mm2, 1),
            'dE': round(dE, 1), 'abz_dup': dup,
        }
    print(f"Channel A survivors (clean Procrustes + non-overlap + orientation lock): {len(chanA)}")

    # =================== CHANNEL B: ULTRA-RARE VOCABULARY NON-DUPLICATE RECALL ===================
    # Pool rare words onto the canonical CDLI representative so composite tablets don't self-match
    word_inv_rep = defaultdict(set)
    for w, fids in word_inv.items():
        for fid in fids:
            word_inv_rep[w].add(cdli_reps[dist[fid]['cdli']])

    pair_rare = defaultdict(float)
    pair_words = defaultdict(list)
    for w, rep_set in word_inv_rep.items():
        fids = sorted(rep_set)
        df = len(fids)
        if 2 <= df <= 8:
            idf = 1.0 / math.log2(df + 0.5)
            for i in range(df):
                for j in range(i + 1, df):
                    a, b = fids[i], fids[j]
                    pair_rare[(a, b)] += idf
                    if len(pair_words[(a, b)]) < 6:
                        pair_words[(a, b)].append(f"{w}(df={df})")

    chanB = {}
    for (a, b), rsc in sorted(pair_rare.items(), key=lambda kv: kv[1], reverse=True)[:1200]:
        if len(pair_words[(a, b)]) < 2 or rsc < 1.30:
            continue
        dup = abz_dup(a, b)
        if dup >= 0.30:
            continue
        pA, pB = dist[a]['pitch_mm'], dist[b]['pitch_mm']
        if pA and pB and abs(pA - pB) / max(pA, pB) > 0.22:
            continue
        dE = float(np.linalg.norm(dist[a]['clay_lab'] - dist[b]['clay_lab']))
        chanB[(a, b)] = {
            'a': a, 'b': b, 'channel': 'rare_vocab',
            'rare_sc': round(rsc, 2), 'rare_words': pair_words[(a, b)],
            'dE': round(dE, 1), 'abz_dup': dup,
        }
    print(f"Channel B survivors (ultra-rare NB vocab, non-dup): {len(chanB)}")

    # =================== CHANNEL C: FIRING-HOLE WORKSHOP TWINS ===================
    hole_frags = sorted({cdli_reps[d['cdli']] for d in dist.values() if d['firing_holes'] >= 2})
    print(f"Unique CDLI tablets with >=2 detected firing holes: {len(hole_frags)}")
    chanC = {}
    for i in range(len(hole_frags)):
        for j in range(i + 1, len(hole_frags)):
            a, b = hole_frags[i], hole_frags[j]
            da, db = dist[a], dist[b]
            dE = float(np.linalg.norm(da['clay_lab'] - db['clay_lab']))
            if dE > 14.0:
                continue
            pA, pB = da['pitch_mm'], db['pitch_mm']
            if pA and pB and abs(pA - pB) / max(pA, pB) > 0.12:
                continue
            tA, tB = da['th_med'], db['th_med']
            if tA and tB and abs(tA - tB) > 4.5:
                continue
            # Require at least 1 shared rare word OR high geometric curvelet proximity
            rsc = pair_rare.get((a, b), 0.0)
            gsc = chanA[(a, b)]['stage1_geo'] if (a, b) in chanA else 0.0
            if rsc >= 0.65 or gsc > 0.0:
                dup = abz_dup(a, b)
                if dup < 0.35:
                    chanC[(a, b)] = {
                        'a': a, 'b': b, 'channel': 'firing_holes',
                        'dE': round(dE, 1), 'abz_dup': dup,
                        'hole_rank': round(rsc * 25.0 + gsc + (15.0 - dE), 2),
                    }
    print(f"Channel C survivors (firing-hole twins with text/geo link): {len(chanC)}")

    # Merge top candidates into permanent ledger (assign permanent IDs NJ-NB-0001...)
    topA = sorted(chanA.values(), key=lambda x: x['stage1_geo'], reverse=True)[:170]
    topB = sorted(chanB.values(), key=lambda x: x['rare_sc'], reverse=True)[:90]
    topC = sorted(chanC.values(), key=lambda x: x['hole_rank'], reverse=True)[:40]

    merged = {}
    for item in topA + topB + topC:
        k = (item['a'], item['b'])
        if k not in merged:
            merged[k] = {
                'a': item['a'], 'b': item['b'],
                'cdli_a': dist[item['a']]['cdli'], 'cdli_b': dist[item['b']]['cdli'],
                'channels': [],
                'stage1_geo': 0.0, 'rare_sc': 0.0, 'rare_words': [],
                'dE': item['dE'], 'abz_dup': item['abz_dup'],
                'pitch_a': dist[item['a']]['pitch_mm'], 'pitch_b': dist[item['b']]['pitch_mm'],
                'th_a': dist[item['a']]['th_med'], 'th_b': dist[item['b']]['th_med'],
                'holes_a': dist[item['a']]['firing_holes'], 'holes_b': dist[item['b']]['firing_holes'],
                'genre_a': dist[item['a']]['genres'], 'genre_b': dist[item['b']]['genres'],
            }
        m = merged[k]
        if item['channel'] not in m['channels']:
            m['channels'].append(item['channel'])
        for fld in ('stage1_geo', 'curv_dist', 'rms_mm', 'init_ang', 'init_tx', 'init_ty', 'fast_contact_mm', 'fast_ov_mm2', 'rare_sc', 'rare_words'):
            if fld in item and item[fld]:
                m[fld] = item[fld]

    # Also attach rare_words to Channel A/C hits if any exist!
    for k, m in merged.items():
        if not m['rare_words'] and k in pair_words:
            m['rare_words'] = pair_words[k]
            m['rare_sc'] = round(pair_rare[k], 2)

    ledger = list(merged.values())
    ledger.sort(key=lambda x: (len(x['channels']) > 1, x['stage1_geo'] + x['rare_sc'] * 18.0), reverse=True)
    for idx, rec in enumerate(ledger, 1):
        rec['nj_id'] = f"NJ-NB-{idx:04d}"

    out_path = os.path.join(STORE_DIR, 'stage1_candidates.json')
    with open(out_path, 'w') as f:
        json.dump(ledger, f, indent=2)
    print(f"\nStage 1 complete in {time.time()-t0:.1f}s -> {len(ledger)} unique candidates saved to {out_path}")
    print(f"Multi-channel consensus hits (geo + text/holes!): {sum(1 for x in ledger if len(x['channels']) > 1)}")
    for r in ledger[:15]:
        print(f"  {r['nj_id']} {r['a']:14s} + {r['b']:14s} | ch={','.join(r['channels']):20s} | geo1={r['stage1_geo']:5.1f} rare={r['rare_sc']:4.2f} | dE={r['dE']:4.1f} | p={r['pitch_a']}/{r['pitch_b']} | th={r['th_a']}/{r['th_b']} | dup={r['abz_dup']}")

if __name__ == '__main__':
    run_stage1()
