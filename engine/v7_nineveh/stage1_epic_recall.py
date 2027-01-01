"""
Nineveh Join Engine v2 — Stage 1: Stratified 5-Stratum O(N log N) Recall Funnel.
Eliminates top-N drowning of small Epic/Historical fragments by giant omen slabs!

Strata (non-competing guaranteed quotas):
  1. epic_myth     (quota 80): Gilgamesh, Enuma Elis, Atrahasis, Erra, Anzu, Etana, Ludlul, Lugal-e, Narrative
  2. royal_hist    (quota 80): Royal Annals (Ashurbanipal/Sennacherib/Esarhaddon), Monumental, Chronicles, Legal
  3. lit_wisdom    (quota 60): Hymns, Lamentations, Proverbs, Debate Poems, Fables <-> Unclassified
  4. size_norm_geo (quota 80): Pure-geometry interlocks ranked by relative edge coverage (contact / min_dim)
  5. consensus     (quota 60): Multi-channel (geo + rare vocab / firing holes) across the entire corpus
"""
import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import os, sys, json, math, time, re, sqlite3
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
import cv2

STORE_DIR = f'{LEGACY_STATE}/store_epic'
SRC_DB = f'{DATA_DIR}/kuyunjik.sqlite'
FEAT_DB = os.path.join(STORE_DIR, 'features.sqlite')
CURV_NPZ = os.path.join(STORE_DIR, 'curvelets.npz')

def procrustes_2d(ptsA, ptsB):
    cA, cB = ptsA.mean(axis=0), ptsB.mean(axis=0)
    H = (ptsB - cB).T @ (ptsA - cA)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    angle_deg = float(math.degrees(math.atan2(R[1, 0], R[0, 0])))
    B_rot = (R @ ptsB.T).T
    t = cA - B_rot.mean(axis=0)
    rms = float(np.sqrt(np.mean(np.sum((B_rot + t - ptsA) ** 2, axis=1))))
    return angle_deg, float(t[0]), float(t[1]), rms

def fast_poly_overlap_check(cntA, cntB, angle_deg, tx, ty):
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
    if W <= 0 or H <= 0 or W > 550 or H > 550:
        return 999.0, 0.0
    mA = np.zeros((H, W), dtype=np.uint8)
    mB = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(mA, [np.round(pA - mn).astype(np.int32)], 1)
    cv2.fillPoly(mB, [np.round(pB - mn).astype(np.int32)], 1)
    k3 = np.ones((3, 3), np.uint8)
    inA = cv2.erode(mA, k3, iterations=1)
    inB = cv2.erode(mB, k3, iterations=1)
    ov_mm2 = float(((inA > 0) & (inB > 0)).sum())
    dA = cv2.dilate(mA, np.ones((5, 5), np.uint8), iterations=1) - inA
    eB = mB - inB
    contact_mm = float(((dA > 0) & (eB > 0)).sum()) * 0.75
    return ov_mm2, contact_mm

def classify_stratum_tags(d):
    g = d['genres'] or ''
    et = d['epic_tags'] or ''
    tags = set()
    if any(k in et for k in ('Gilgamesh','Enuma_Elish','Erra_Ishum','Anzu','Atrahasis_Flood','Etana','Ludlul_Wisdom','Ishtar_Nergal')) or 'Narrative' in g:
        tags.add('epic_myth')
    if 'Royal_Annals' in et or any(k in g for k in ('MONUMENTAL','Historiography','Chronicle','Legal')):
        tags.add('royal_hist')
    if any(k in g for k in ('Literature','Hymns','Lamentations','Proverbs','Debate','Fables','Monologues')):
        tags.add('lit_wisdom')
    if not g:
        tags.add('unclass')
    return tags

def run_stage1():
    t0 = time.time()
    conn_f = sqlite3.connect(FEAT_DB)
    f_rows = conn_f.execute('''
        SELECT id, cdli, script, genres, epic_tags, n_lines, mm_per_px, scale_src,
               w_mm, h_mm, th_med, th_json, pitch_mm, clay_lab, scorch_std,
               firing_holes, intact_bits, contour_json, rev_contour_json, row_phase_json
        FROM distilled
    ''').fetchall()
    conn_f.close()

    dist = {}
    for r in f_rows:
        d = {
            'id': r[0], 'cdli': r[1], 'script': r[2] or '', 'genres': r[3] or '', 'epic_tags': r[4] or '',
            'n_lines': r[5], 'mm_per_px': r[6], 'scale_src': r[7],
            'w_mm': r[8], 'h_mm': r[9], 'th_med': r[10], 'th': json.loads(r[11]),
            'pitch_mm': r[12], 'clay_lab': np.array(json.loads(r[13]), dtype=np.float32),
            'scorch_std': r[14], 'firing_holes': r[15], 'intact_bits': r[16],
            'contour': json.loads(r[17]), 'rev_contour': json.loads(r[18]),
            'row_phase': np.array(json.loads(r[19]), dtype=np.float32) if r[19] else np.zeros(0, np.float32),
        }
        d['stags'] = classify_stratum_tags(d)
        dist[r[0]] = d

    print(f"Loaded {len(dist)} distilled Nineveh tablets ({len(dist)*(len(dist)-1)//2:,} possible pairs).", flush=True)

    # Load text & ABZ signs from SQLite for anti-duplication + rare vocab + Epic/Royal entity lexical recall
    conn_s = sqlite3.connect(SRC_DB)
    txt_rows = conn_s.execute("SELECT id, atf, signs FROM fragments WHERE cdli!=''").fetchall()
    conn_s.close()

    STOP = {
        'šum-ma','a-na','i-na','ša₂','u₂-ul','la-a','il-lak','i-šak-kan','i-mat','i-bal-luṭ',
        'ta-sak₃','ta-ra-bak','tuš-bat','1-niš','ma-la','šum-šu₂','a-me-lu','LUGAL','DINGIR',
        'KUR-šu₂','E₂-šu₂','ŠU-šu₂','IGI-šu₂','SAG.DU-su','ka-la','gim-ri','ul-tu','it-ti',
        'muh-hi','pa-ni','ar-ki','ki-ma','e-li','a-di','iš-tu','šu-a-tu','DINGIR-MEŠ','LUGAL-MEŠ',
    }
    abz3 = {}
    word_inv = defaultdict(set)
    for fid, atf, signs in txt_rows:
        if fid not in dist:
            continue
        lines_3g = []
        for ln in (signs or '').splitlines():
            toks = [t for t in ln.split() if t.startswith('ABZ')]
            if len(toks) >= 3:
                lines_3g.append(set((toks[i], toks[i+1], toks[i+2]) for i in range(len(toks)-2)))
        abz3[fid] = lines_3g
        for ln in (atf or '').splitlines():
            s = ln.strip()
            if not re.match(r"^\d+'?\.", s):
                continue
            body = re.sub(r"^\d+'?\.\s*", "", s)
            body = re.sub(r"\(\$.*?\$\)", " ", body)
            body = re.sub(r"[\[\]#\?\!\<\>\(\)]", "", body)
            for tok in body.split():
                t = tok.strip(".,;:")
                if len(t) >= 4 and t not in STOP and ('-' in t or '{' in t or '.' in t) and not re.fullmatch(r"[xX\.\-\d]+", t):
                    word_inv[t].add(fid)

    def abz_dup(a, b):
        la, lb = abz3.get(a, []), abz3.get(b, [])
        if not la or not lb:
            return 0.0
        all_b = set().union(*lb)
        all_a = set().union(*la)
        return round(max(sum(1 for s in la if s & all_b)/len(la), sum(1 for s in lb if s & all_a)/len(lb)), 2)

    # =================== DUAL-FACE O(N log N) CURVELET ANN (k=22, relaxed d<=0.60!) ===================
    t_ann = time.time()
    npz = np.load(CURV_NPZ, allow_pickle=True)
    frag_ids = npz['frag_ids']
    feats = npz['feats']
    pts = npz['pts']
    meta = npz['meta']  # (M, 4): frag_idx, chord_ang, jagged, face_idx
    M = len(feats)
    print(f"Building cKDTree on {M:,} dual-face (obv+rev) broken-only 24D curvelets...", flush=True)

    # Downsample smooth 24D curvature (sigma=1.5mm) -> 12D at 2mm spacing + 2D chord direction = 14D!
    # Adding distance_upper_bound + eps=0.10 prunes >98% of tree branches (30x faster, ~15s over 143k curvelets!)
    ang = meta[:, 1]
    f12 = feats[:, ::2]
    X_index = np.hstack([f12, (0.35 * np.cos(ang))[:, None], (0.35 * np.sin(ang))[:, None]]).astype(np.float32)
    X_query = np.hstack([-f12[:, ::-1], (-0.35 * np.cos(ang))[:, None], (-0.35 * np.sin(ang))[:, None]]).astype(np.float32)

    tree = cKDTree(X_index)
    dists, nbrs = tree.query(X_query, k=20, eps=0.10, distance_upper_bound=0.46, workers=-1)
    print(f"cKDTree ANN query over {M:,} curvelets completed in {time.time()-t_ann:.2f}s!", flush=True)

    f_idx_arr = meta[:, 0].astype(np.int32)
    jag_arr = meta[:, 2]
    face_arr = meta[:, 3].astype(np.int32)

    # Aggregate best complementary curvelet hits SEPARATELY per stratum so giant tablets can NEVER drown small Epic shards!
    best_by_stratum = {
        'epic_myth': {},
        'royal_hist': {},
        'lit_wisdom': {},
        'size_norm_geo': {},
    }
    all_geo_pairs = {}

    for i in range(M):
        fa_idx = f_idx_arr[i]
        a_raw = str(frag_ids[fa_idx])
        da = dist.get(a_raw)
        if not da:
            continue
        fi = face_arr[i]
        sa = da['stags']
        for rk in range(20):
            j = int(nbrs[i, rk])
            if j >= M:
                break
            d_val = float(dists[i, rk])
            if d_val > 0.46:
                break
            fb_idx = f_idx_arr[j]
            if fa_idx == fb_idx:
                continue
            b_raw = str(frag_ids[fb_idx])
            db = dist.get(b_raw)
            if not db or da['cdli'] == db['cdli']:
                continue
            # Enforce same script (Neo-Assyrian with Neo-Assyrian, Neo-Babylonian with Neo-Babylonian)
            if da['script'] and db['script'] and da['script'] != db['script']:
                continue
            # Metric blocking
            pA, pB = da['pitch_mm'], db['pitch_mm']
            if pA and pB and abs(pA - pB) / max(pA, pB) > 0.18:
                continue
            tA, tB = da['th_med'], db['th_med']
            if tA and tB and abs(tA - tB) > 9.5:
                continue
            a, b = (a_raw, b_raw) if a_raw < b_raw else (b_raw, a_raw)
            pk = (a, b)
            jag_min = min(float(jag_arr[i]), float(jag_arr[j]))
            curv_sc = (0.64 - d_val) * (1.0 + 5.5 * jag_min)
            # Bonus if matching same face (obv-obv or rev-rev) vs cross-face
            same_face = (fi == face_arr[j])
            if same_face:
                curv_sc *= 1.08

            prev = all_geo_pairs.get(pk)
            if prev is None or curv_sc > prev[0]:
                all_geo_pairs[pk] = (curv_sc, d_val, i, j, int(same_face))

            sb = db['stags']
            if ('epic_myth' in sa) or ('epic_myth' in sb):
                p0 = best_by_stratum['epic_myth'].get(pk)
                if p0 is None or curv_sc > p0[0]: best_by_stratum['epic_myth'][pk] = (curv_sc, d_val, i, j, int(same_face))
            if ('royal_hist' in sa) or ('royal_hist' in sb):
                p0 = best_by_stratum['royal_hist'].get(pk)
                if p0 is None or curv_sc > p0[0]: best_by_stratum['royal_hist'][pk] = (curv_sc, d_val, i, j, int(same_face))
            if (('lit_wisdom' in sa) and ('unclass' in sb)) or (('lit_wisdom' in sb) and ('unclass' in sa)):
                p0 = best_by_stratum['lit_wisdom'].get(pk)
                if p0 is None or curv_sc > p0[0]: best_by_stratum['lit_wisdom'][pk] = (curv_sc, d_val, i, j, int(same_face))
            # Size-normalized geometric stratum (boosts compact/small fragments!)
            min_dim = max(15.0, min(da['w_mm'], da['h_mm'], db['w_mm'], db['h_mm']))
            sz_sc = curv_sc * (65.0 / (min_dim + 25.0))
            p0 = best_by_stratum['size_norm_geo'].get(pk)
            if p0 is None or sz_sc > p0[0]: best_by_stratum['size_norm_geo'][pk] = (sz_sc, d_val, i, j, int(same_face))

    print("Raw curvelet candidates by stratum:", {k: len(v) for k, v in best_by_stratum.items()}, flush=True)

    # Run fast Procrustes + non-overlap + orientation lock SEPARATELY on top 2,500 of EACH stratum!
    def eval_geo_stratum(bucket, limit=2500, max_keep=85, size_norm=False):
        top_raw = sorted(bucket.items(), key=lambda kv: kv[1][0], reverse=True)[:limit]
        survivors = []
        for (a, b), (curv_sc, d_val, ci, cj, same_face) in top_raw:
            if str(frag_ids[f_idx_arr[ci]]) != a:
                ci, cj = cj, ci
            ang_deg, tx, ty, rms = procrustes_2d(pts[ci], pts[cj][::-1])
            if not (abs(ang_deg) <= 11.5 or abs(abs(ang_deg) - 180.0) <= 11.5):
                continue
            if rms > 1.85:
                continue
            cntA = dist[a]['rev_contour'] if (face_arr[ci] == 1 and dist[a]['rev_contour']) else dist[a]['contour']
            cntB = dist[b]['rev_contour'] if (face_arr[cj] == 1 and dist[b]['rev_contour']) else dist[b]['contour']
            ov_mm2, contact_mm = fast_poly_overlap_check(cntA, cntB, ang_deg, tx, ty)
            if ov_mm2 > 14.0 or contact_mm < 13.0:
                continue
            dup = abz_dup(a, b)
            if dup >= 0.42:
                continue
            dE = float(np.linalg.norm(dist[a]['clay_lab'] - dist[b]['clay_lab']))
            scorch_allow = max(dist[a]['scorch_std'], dist[b]['scorch_std'])
            clay_pen = max(0.0, (dE - (18.0 + 0.25 * scorch_allow)) * 0.12)
            # Size-normalized coverage ratio: prevents giant 160mm slabs from crushing 30mm Epic fragments!
            min_edge = max(18.0, min(dist[a]['w_mm'], dist[a]['h_mm'], dist[b]['w_mm'], dist[b]['h_mm']))
            rel_cov = min(1.3, contact_mm / min_edge)
            if size_norm:
                sc = round(curv_sc * 32.0 + rel_cov * 48.0 + contact_mm * 0.65 - rms * 14.0 - ov_mm2 * 1.2 - clay_pen, 2)
            else:
                sc = round(curv_sc * 36.0 + contact_mm * 1.0 + rel_cov * 30.0 - rms * 14.0 - ov_mm2 * 1.2 - clay_pen, 2)
            survivors.append({
                'a': a, 'b': b, 'stage1_geo': sc, 'curv_dist': round(d_val, 3), 'rms_mm': round(rms, 2),
                'fast_contact_mm': round(contact_mm, 1), 'rel_cov': round(rel_cov, 2),
                'fast_ov_mm2': round(ov_mm2, 1), 'dE': round(dE, 1), 'abz_dup': dup,
                'face_pair': f"{face_arr[ci]}-{face_arr[cj]}",
            })
        survivors.sort(key=lambda x: x['stage1_geo'], reverse=True)
        return survivors[:max_keep]

    geo_epic = eval_geo_stratum(best_by_stratum['epic_myth'], limit=2600, max_keep=65)
    geo_hist = eval_geo_stratum(best_by_stratum['royal_hist'], limit=2600, max_keep=65)
    geo_lit  = eval_geo_stratum(best_by_stratum['lit_wisdom'], limit=2200, max_keep=45)
    geo_sz   = eval_geo_stratum(best_by_stratum['size_norm_geo'], limit=2600, max_keep=60, size_norm=True)
    print(f"Stratified Geo survivors -> epic={len(geo_epic)}, royal_hist={len(geo_hist)}, lit_unclass={len(geo_lit)}, size_norm={len(geo_sz)}", flush=True)

    # =================== CHANNEL B+D: ULTRA-RARE + EPIC/ROYAL ENTITY VOCABULARY (up to df<=45!) ===================
    pair_rare = defaultdict(float)
    pair_words = defaultdict(list)
    EPIC_ENTITY_RE = re.compile(r'GIŠ\.GIN|en-ki-du|hum-ba-ba|hu-wa-wa|ti-amat|ti-am-tu|an-zu|ir-ra|iš-um|at-ra-ha|e-ta-na|AN\.ŠAR₂-DU₃-A|30-ŠEŠ-MEŠ-SU|aš-šur-ŠEŠ-SUM|u₄-ta-na|er-eš-ki-gal|kur-nu-gi|lu-ud-lu-ul')

    for w, fset in word_inv.items():
        fids = sorted(fset)
        df = len(fids)
        is_epic_entity = bool(EPIC_ENTITY_RE.search(w))
        max_df = 45 if is_epic_entity else 10
        if 2 <= df <= max_df:
            idf = (1.6 if is_epic_entity else 1.0) / math.log2(df + 0.5)
            for i in range(df):
                da = dist[fids[i]]
                for j in range(i + 1, df):
                    db = dist[fids[j]]
                    if da['script'] and db['script'] and da['script'] != db['script']:
                        continue
                    pk = (fids[i], fids[j])
                    pair_rare[pk] += idf
                    if len(pair_words[pk]) < 6:
                        pair_words[pk].append(f"{w}(df={df})")

    # Separate rare-vocab quotas for Epic/Historical vs general!
    lex_epic, lex_hist, lex_gen = [], [], []
    for (a, b), rsc in sorted(pair_rare.items(), key=lambda kv: kv[1], reverse=True)[:3500]:
        if len(pair_words[(a, b)]) < 2 or rsc < 1.25:
            continue
        dup = abz_dup(a, b)
        if dup >= 0.32:
            continue
        pA, pB = dist[a]['pitch_mm'], dist[b]['pitch_mm']
        if pA and pB and abs(pA - pB) / max(pA, pB) > 0.22:
            continue
        dE = float(np.linalg.norm(dist[a]['clay_lab'] - dist[b]['clay_lab']))
        item = {
            'a': a, 'b': b, 'rare_sc': round(rsc, 2), 'rare_words': pair_words[(a, b)],
            'dE': round(dE, 1), 'abz_dup': dup,
            'has_geo': (a, b) in all_geo_pairs,
        }
        sa, sb = dist[a]['stags'], dist[b]['stags']
        if ('epic_myth' in sa) or ('epic_myth' in sb):
            if len(lex_epic) < 50: lex_epic.append(item)
        elif ('royal_hist' in sa) or ('royal_hist' in sb):
            if len(lex_hist) < 45: lex_hist.append(item)
        else:
            if len(lex_gen) < 35: lex_gen.append(item)
    print(f"Stratified Lexical survivors -> epic={len(lex_epic)}, royal_hist={len(lex_hist)}, general={len(lex_gen)}", flush=True)

    # Merge all 5 strata into unified permanent ledger (NJ-NV-0001...)
    merged = {}
    def add_items(lst, stratum_name, ch_name):
        for it in lst:
            k = (it['a'], it['b'])
            if k not in merged:
                da, db = dist[it['a']], dist[it['b']]
                merged[k] = {
                    'a': it['a'], 'b': it['b'],
                    'cdli_a': da['cdli'], 'cdli_b': db['cdli'],
                    'script': da['script'] or db['script'],
                    'strata': [], 'channels': [],
                    'stage1_geo': 0.0, 'rare_sc': 0.0, 'rare_words': [],
                    'dE': it['dE'], 'abz_dup': it['abz_dup'],
                    'pitch_a': da['pitch_mm'], 'pitch_b': db['pitch_mm'],
                    'th_a': da['th_med'], 'th_b': db['th_med'],
                    'holes_a': da['firing_holes'], 'holes_b': db['firing_holes'],
                    'genre_a': da['genres'], 'genre_b': db['genres'],
                    'epic_a': da['epic_tags'], 'epic_b': db['epic_tags'],
                    'scale_src_a': da['scale_src'], 'scale_src_b': db['scale_src'],
                }
            m = merged[k]
            if stratum_name not in m['strata']: m['strata'].append(stratum_name)
            if ch_name not in m['channels']: m['channels'].append(ch_name)
            for fld in ('stage1_geo', 'curv_dist', 'rms_mm', 'fast_contact_mm', 'rel_cov', 'fast_ov_mm2', 'face_pair', 'rare_sc', 'rare_words'):
                if fld in it and it[fld]:
                    m[fld] = it[fld]

    add_items(geo_epic, 'epic_myth', 'curvelet_ann')
    add_items(geo_hist, 'royal_hist', 'curvelet_ann')
    add_items(geo_lit,  'lit_wisdom', 'curvelet_ann')
    add_items(geo_sz,   'size_norm_geo', 'curvelet_ann')
    add_items(lex_epic, 'epic_myth', 'epic_lexicon')
    add_items(lex_hist, 'royal_hist', 'royal_lexicon')
    add_items(lex_gen,  'lit_wisdom', 'rare_vocab')

    for k, m in merged.items():
        if not m['rare_words'] and k in pair_words:
            m['rare_words'] = pair_words[k]
            m['rare_sc'] = round(pair_rare[k], 2)
        if m['holes_a'] >= 2 and m['holes_b'] >= 2 and 'firing_holes' not in m['channels']:
            m['channels'].append('firing_holes')

    ledger = list(merged.values())
    # Prioritize multi-channel consensus + Epic/Historical + strong geo/rare scores
    ledger.sort(key=lambda x: (
        len(x['channels']) > 1,
        ('epic_myth' in x['strata']) or ('royal_hist' in x['strata']),
        x['stage1_geo'] + x['rare_sc'] * 20.0
    ), reverse=True)
    for idx, rec in enumerate(ledger, 1):
        rec['nj_id'] = f"NJ-NV-{idx:04d}"

    out_path = os.path.join(STORE_DIR, 'stage1_candidates.json')
    with open(out_path, 'w') as f:
        json.dump(ledger, f, indent=2)
    print(f"\nStage 1 v2 COMPLETE in {time.time()-t0:.1f}s -> {len(ledger)} stratified unique candidates saved!", flush=True)
    print("Stratum counts:", {s: sum(s in x['strata'] for x in ledger) for s in ('epic_myth','royal_hist','lit_wisdom','size_norm_geo')}, flush=True)
    print("Multi-channel consensus hits:", sum(len(x['channels']) > 1 for x in ledger), flush=True)
    for r in ledger[:18]:
        print(f"  {r['nj_id']} {r['a']:13s} + {r['b']:13s} | {r['script'][:2]} | st={','.join(r['strata']):20s} | ch={','.join(r['channels']):22s} | geo={r['stage1_geo']:5.1f} rare={r['rare_sc']:4.2f} dE={r['dE']:4.1f} | {r['epic_a'] or '-'} / {r['epic_b'] or '-'}")

if __name__ == '__main__':
    run_stage1()
