"""
Phase 1: 500-Tablet Stratified Production Pilot (v5.0) — 100% Out-of-Sample from Benchmark!

Samples 500 unseen Neo-Assyrian Nineveh fragments (124,750 pairs):
  - 220 Unclassified
  - 100 Literature (Epics, Hymns, Lamentations, Prayers)
  - 40 Monumental (Royal Inscriptions, Prisms, Annals)
  - 50 Letters (Royal Correspondence)
  - 45 Technical (Medicine, Astronomy, Recipes)
  - 45 Magic / Lexicography / Divination

Runs fast sparse scipy v5.0 scoring (ABZ 1/2/3/4-gram + Word 1/2-gram + 10D Scribal Orthography Fingerprint),
checks Top 80 pairs LIVE against 2026 eBL API (separating Blind Rediscovered Real Joins vs Novel Unjoined Leads!),
downloads CDLI images for the Top 50 pairs, computes Exposure-Invariant Clay Chromaticity + BM White-Balance +
Auto-Deskewed Tier-2 Seam Fit, and saves full audit JSON + visual contact sheets for Phase-2 retuning!
"""
import os, sys, json, math, time, re, sqlite3, urllib.request, urllib.parse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np
from scipy.sparse import csr_matrix
import cv2
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, '/home/antigravity/nineveh_joins')
sys.path.insert(0, '/home/antigravity/nineveh_joins/nineveh_engine')
from benchmark_v45_honest import clean_atf_tokens, parse_abz_signs, _eval_s2_deskewed, _init_w
from test_hypotheses_v45 import extract_v45_visual

SRC_DB = '/home/antigravity/nineveh_joins/data/kuyunjik.sqlite'
EBL_JSON = '/home/antigravity/nineveh_joins/data/ebl_fragments.json'
BM_DB = '/home/antigravity/nineveh_joins/nineveh_engine/benchmark_v3/features_v3.sqlite'
BM_GT = '/home/antigravity/nineveh_joins/nineveh_engine/benchmark_v3/real_separate_photo_joins.json'
RAW_DIR = '/home/antigravity/nineveh_joins/images'
OUT_DIR = '/home/antigravity/nineveh_joins/nineveh_engine/pilot_500'
os.makedirs(OUT_DIR, exist_ok=True)

def build_sparse_tfidf_matrix(fids, doc_counters, max_df_frac=0.25):
    """Build L2-normalized scipy CSR TF-IDF matrix (N x V) for blazing-fast exact M @ M.T cosine similarity!"""
    N = len(fids)
    df = Counter()
    for fid in fids:
        for t in doc_counters[fid]:
            df[t] += 1
    max_df = max(40, int(N * max_df_frac))
    vocab = {t: i for i, t in enumerate(t for t, c in df.items() if 2 <= c <= max_df)}
    rows, cols, data = [], [], []
    for r_i, fid in enumerate(fids):
        c = doc_counters[fid]
        vs = []
        norm2 = 0.0
        for t, tf in c.items():
            ci = vocab.get(t)
            if ci is None: continue
            w = (1.0 + math.log(tf)) * math.log((N + 1.0) / (df[t] + 0.5))
            vs.append((ci, w))
            norm2 += w * w
        if norm2 > 0:
            inv = 1.0 / math.sqrt(norm2)
            for ci, w in vs:
                rows.append(r_i); cols.append(ci); data.append(w * inv)
    return csr_matrix((data, (rows, cols)), shape=(N, len(vocab)), dtype=np.float32)

def extract_features_for_corpus(rows_db):
    """Extract clean ATF word/bigram counters, ABZ 1/2/3/4-gram counters/sets, 10D ortho vectors, and text previews."""
    fids = [r[0] for r in rows_db]
    w1, w2, a1, a2, a3, a4_sets = {}, {}, {}, {}, {}, {}
    ortho = np.zeros((len(fids), 10), dtype=np.float32)
    has_ortho = np.zeros(len(fids), dtype=np.bool_)
    line_sets = {}
    for idx, r in enumerate(rows_db):
        fid, atf, signs = r[0], r[6], r[7]
        words, dets, ovec, ho = clean_atf_tokens(atf)
        w1[fid] = Counter(words)
        w2[fid] = Counter(zip(words, words[1:]))
        ortho[idx] = ovec
        has_ortho[idx] = ho
        alines = parse_abz_signs(signs)
        c1, c2, c3, s4 = Counter(), Counter(), Counter(), set()
        lset = set()
        for ln in alines:
            c1.update(ln)
            if len(ln) >= 4:
                lset.add(' '.join(ln))
            for k in range(len(ln) - 1): c2[(ln[k], ln[k+1])] += 1
            for k in range(len(ln) - 2): c3[(ln[k], ln[k+1], ln[k+2])] += 1
            for k in range(len(ln) - 3): s4.add((ln[k], ln[k+1], ln[k+2], ln[k+3]))
        a1[fid] = c1; a2[fid] = c2; a3[fid] = c3; a4_sets[fid] = s4; line_sets[fid] = lset
    return fids, w1, w2, a1, a2, a3, a4_sets, ortho, has_ortho, line_sets

def fit_v50_weights_on_benchmark():
    """Fit exact v5.0 Stage-1 weights strictly on benchmark_v3 (ZERO leakage into pilot_500!)."""
    bconn = sqlite3.connect(BM_DB)
    b_ids = set(r[0] for r in bconn.execute('SELECT id FROM distilled').fetchall())
    bconn.close()
    sconn = sqlite3.connect(SRC_DB)
    brows = [r for r in sconn.execute("SELECT id, cdli, script, genres, n_lines, description, atf, signs FROM fragments WHERE cdli!=''").fetchall() if r[0] in b_ids]
    sconn.close()
    fids, w1, w2, a1, a2, a3, a4, ortho, has_o, _ = extract_features_for_corpus(brows)
    fid_idx = {f: i for i, f in enumerate(fids)}
    scripts = [r[2] or '' for r in brows]

    M_w1 = build_sparse_tfidf_matrix(fids, w1); S_w1 = (M_w1 @ M_w1.T).toarray()
    M_w2 = build_sparse_tfidf_matrix(fids, w2); S_w2 = (M_w2 @ M_w2.T).toarray()
    M_a1 = build_sparse_tfidf_matrix(fids, a1); S_a1 = (M_a1 @ M_a1.T).toarray()
    M_a2 = build_sparse_tfidf_matrix(fids, a2); S_a2 = (M_a2 @ M_a2.T).toarray()
    M_a3 = build_sparse_tfidf_matrix(fids, a3); S_a3 = (M_a3 @ M_a3.T).toarray()

    gt_raw = json.load(open(BM_GT))
    gt_set = set()
    for g in gt_raw:
        a, b = (g['a'], g['b']) if g['a'] < g['b'] else (g['b'], g['a'])
        if a in fid_idx and b in fid_idx: gt_set.add((a, b))

    rng = np.random.default_rng(42)
    X, y = [], []
    neg_pool = []
    for i in range(len(fids)):
        for j in range(i + 1, len(fids)):
            if scripts[i] and scripts[j] and scripts[i] != scripts[j]: continue
            pk = (fids[i], fids[j]) if fids[i] < fids[j] else (fids[j], fids[i])
            if pk in gt_set:
                s4a, s4b = a4[fids[i]], a4[fids[j]]
                ov4 = len(s4a & s4b) / max(1, min(len(s4a), len(s4b))) if (s4a and s4b) else 0.0
                od = float(np.linalg.norm(ortho[i] - ortho[j])) if (has_o[i] and has_o[j]) else 0.75
                X.append([S_w1[i,j], S_w2[i,j], S_a1[i,j], S_a2[i,j], S_a3[i,j], ov4, max(0.0, ov4-0.55), od])
                y.append(1)
            else:
                neg_pool.append((i, j))
    for k in rng.choice(len(neg_pool), size=min(12000, len(neg_pool)), replace=False):
        i, j = neg_pool[k]
        s4a, s4b = a4[fids[i]], a4[fids[j]]
        ov4 = len(s4a & s4b) / max(1, min(len(s4a), len(s4b))) if (s4a and s4b) else 0.0
        od = float(np.linalg.norm(ortho[i] - ortho[j])) if (has_o[i] and has_o[j]) else 0.75
        X.append([S_w1[i,j], S_w2[i,j], S_a1[i,j], S_a2[i,j], S_a3[i,j], ov4, max(0.0, ov4-0.55), od])
        y.append(0)
    clf = LogisticRegression(C=0.5, class_weight='balanced', max_iter=1000)
    clf.fit(np.array(X), np.array(y))
    w = clf.coef_[0].tolist()
    b = float(clf.intercept_[0])
    names = ['w1','w2','a1','a2','a3','a4','dup_hi','ortho_d']
    print("Calibrated v5.0 weights (trained strictly on benchmark_v3):", {k: round(v, 3) for k, v in zip(names, w)}, f"bias={b:.3f}", flush=True)
    return np.array(w, dtype=np.float32), b, b_ids

def fetch_ebl_live(fid):
    url = f"https://www.ebl.lmu.de/api/fragments/{urllib.parse.quote(fid)}"
    req = urllib.request.Request(url, headers={'User-Agent': 'NinevehJoinEngine/5.0'})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            obj = json.loads(resp.read().decode('utf-8'))
        joins = set()
        for grp in (obj.get('joins') or []):
            for item in grp:
                mn = item.get('museumNumber')
                if isinstance(mn, dict):
                    s = f"{mn.get('prefix','')}.{mn.get('number','')}{mn.get('suffix','')}"
                    joins.add(s)
                elif isinstance(mn, str):
                    joins.add(mn)
        genres = [' > '.join(g.get('category', [])) for g in (obj.get('genres') or [])]
        return fid, {'joins': sorted(joins), 'genres': genres, 'ok': True}
    except Exception as e:
        return fid, {'joins': [], 'genres': [], 'ok': False, 'err': str(e)}

def download_cdli_img(args):
    fid, cdli = args
    out = os.path.join(RAW_DIR, f"{cdli}.jpg")
    if os.path.exists(out) and os.path.getsize(out) > 4000:
        return fid, True
    url = f"https://cdli.mpiwg-berlin.mpg.de/dl/photo/{cdli}.jpg"
    req = urllib.request.Request(url, headers={'User-Agent': 'NinevehJoinEngine/5.0'})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = resp.read()
        if len(data) > 4000 and data[:2] == b'\xff\xd8':
            with open(out, 'wb') as f: f.write(data)
            return fid, True
    except Exception:
        pass
    return fid, False

def main():
    t0 = time.time()
    weights, bias, bm_ids = fit_v50_weights_on_benchmark()

    # Load ALL Neo-Assyrian Nineveh fragments with CDLI photo & >= 4 lines, EXCLUDING benchmark_v3!
    sconn = sqlite3.connect(SRC_DB)
    all_rows = sconn.execute("""
        SELECT id, cdli, script, genres, n_lines, description, atf, signs,
               has_obv, has_rev, top_broken, bot_broken, left_broken, right_broken
        FROM fragments
        WHERE script='Neo-Assyrian' AND cdli!='' AND n_lines >= 4
    """).fetchall()
    sconn.close()

    buckets = defaultdict(list)
    for r in all_rows:
        if r[0] in bm_ids: continue
        g = r[3] or ''
        coarse = g.split(' > ')[1] if ' > ' in g else (g if g else 'UNCLASSIFIED')
        if coarse == 'UNCLASSIFIED': buckets['UNCLASSIFIED'].append(r)
        elif coarse == 'Literature': buckets['Literature'].append(r)
        elif coarse == 'MONUMENTAL': buckets['Monumental'].append(r)
        elif coarse == 'Letter': buckets['Letter'].append(r)
        elif coarse == 'Technical': buckets['Technical'].append(r)
        elif coarse in ('Magic', 'Lexicography', 'Divination'): buckets['MagicLexDiv'].append(r)

    rng = np.random.default_rng(2026)
    quotas = [('UNCLASSIFIED', 220), ('Literature', 100), ('Monumental', 40), ('Letter', 50), ('Technical', 45), ('MagicLexDiv', 45)]
    sample = []
    for bname, q in quotas:
        pool = buckets[bname]
        idx = rng.choice(len(pool), size=min(q, len(pool)), replace=False)
        for i in idx: sample.append(pool[i])
        print(f"  Sampled {min(q, len(pool)):3d} / {len(pool):5d} from {bname}")
    print(f"Total 500-tablet stratified unseen pilot: {len(sample)} fragments ({len(sample)*(len(sample)-1)//2:,} pairs)!", flush=True)

    # Stage 1: Exact Sparse Matrix Multiplication + Vectorized 10D Scribal Orthography across all 124,750 pairs!
    t1 = time.time()
    fids, w1, w2, a1, a2, a3, a4, ortho, has_o, line_sets = extract_features_for_corpus(sample)
    row_map = {r[0]: r for r in sample}
    N = len(fids)

    S_w1 = (build_sparse_tfidf_matrix(fids, w1) @ build_sparse_tfidf_matrix(fids, w1).T).toarray()
    S_w2 = (build_sparse_tfidf_matrix(fids, w2) @ build_sparse_tfidf_matrix(fids, w2).T).toarray()
    S_a1 = (build_sparse_tfidf_matrix(fids, a1) @ build_sparse_tfidf_matrix(fids, a1).T).toarray()
    S_a2 = (build_sparse_tfidf_matrix(fids, a2) @ build_sparse_tfidf_matrix(fids, a2).T).toarray()
    S_a3 = (build_sparse_tfidf_matrix(fids, a3) @ build_sparse_tfidf_matrix(fids, a3).T).toarray()

    # Vectorized 10D ortho pairwise L2 distance
    diff = ortho[:, None, :] - ortho[None, :, :]
    D_ortho = np.linalg.norm(diff, axis=2)
    both_o = has_o[:, None] & has_o[None, :]
    D_ortho = np.where(both_o, D_ortho, 0.75)

    # Pre-score with dense vector terms + compute exact a4_ov for top 3000 candidates
    base_score = (weights[0]*S_w1 + weights[1]*S_w2 + weights[2]*S_a1 + weights[3]*S_a2 + weights[4]*S_a3 + weights[7]*D_ortho + bias)
    iu, ju = np.triu_indices(N, k=1)
    b_vals = base_score[iu, ju]
    top_k = np.argpartition(-b_vals, 2500)[:2500]
    scored = []
    for idx in top_k:
        i, j = int(iu[idx]), int(ju[idx])
        fa, fb = fids[i], fids[j]
        s4a, s4b = a4[fa], a4[fb]
        ov4 = len(s4a & s4b) / max(1, min(len(s4a), len(s4b))) if (s4a and s4b) else 0.0
        la, lb = line_sets[fa], line_sets[fb]
        exact_line_ov = len(la & lb) / max(1, min(len(la), len(lb))) if (la and lb) else 0.0
        dup_hi = max(0.0, ov4 - 0.55)
        sc = float(b_vals[idx] + weights[5]*ov4 + weights[6]*dup_hi)
        scored.append({
            'a': fa, 'b': fb, 'score_v50': round(sc, 3),
            'w1': round(float(S_w1[i,j]), 3), 'w2': round(float(S_w2[i,j]), 3),
            'a1': round(float(S_a1[i,j]), 3), 'a2': round(float(S_a2[i,j]), 3), 'a3': round(float(S_a3[i,j]), 3),
            'a4_ov': round(ov4, 3), 'exact_line_ov': round(exact_line_ov, 3),
            'ortho_d': round(float(D_ortho[i,j]), 3),
            'genres_a': row_map[fa][3] or 'UNCLASSIFIED', 'genres_b': row_map[fb][3] or 'UNCLASSIFIED',
            'lines_a': row_map[fa][4], 'lines_b': row_map[fb][4],
            'cdli_a': row_map[fa][1], 'cdli_b': row_map[fb][1],
        })
    scored.sort(key=lambda x: -x['score_v50'])
    print(f"Stage-1 v5.0 scored all 124,750 pairs in {time.time()-t1:.2f}s!", flush=True)

    # Check LIVE 2026 eBL API for ALL fragments in Top 80 pairs!
    top80 = scored[:80]
    uniq_ids = sorted(set(x['a'] for x in top80) | set(x['b'] for x in top80))
    print(f"Querying live 2026 eBL API for {len(uniq_ids)} fragments in Top 80 pairs...", flush=True)
    ebl_live = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for fid, rec in ex.map(fetch_ebl_live, uniq_ids):
            ebl_live[fid] = rec

    n_redisc = 0
    for item in top80:
        ja = set(ebl_live.get(item['a'], {}).get('joins', []))
        jb = set(ebl_live.get(item['b'], {}).get('joins', []))
        already = (item['b'] in ja) or (item['a'] in jb)
        item['already_joined_ebl'] = already
        if already: n_redisc += 1
    print(f"LIVE 2026 eBL AUDIT OF TOP 80: {n_redisc} BLIND REDISCOVERED REAL JOINS | {80 - n_redisc} NOVEL UNJOINED CANDIDATES!\n", flush=True)

    # Download CDLI photos for all tablets in Top 50 pairs + run v4.5 Clay Chromaticity & Deskewed Seam Fit!
    top50 = top80[:50]
    dl_tasks = sorted(set((x['a'], x['cdli_a']) for x in top50) | set((x['b'], x['cdli_b']) for x in top50))
    with ThreadPoolExecutor(max_workers=6) as ex:
        dl_res = dict(ex.map(download_cdli_img, dl_tasks))
    n_ok = sum(dl_res.values())
    print(f"CDLI images ready for Top 50 pairs: {n_ok}/{len(dl_tasks)} tablets!", flush=True)

    ebl_raw = json.load(open(EBL_JSON))
    ebl_dims = {}
    for f in ebl_raw:
        m = f.get('museumNumber')
        if isinstance(m, dict):
            ebl_dims[f"{m.get('prefix','')}.{m.get('number','')}{m.get('suffix','')}"] = f
    def gv_mm(fid, k):
        v = ebl_dims.get(fid, {}).get(k)
        val = v.get('value') if isinstance(v, dict) else v
        return float(val) * 10.0 if (val and val > 0) else None

    vtasks = [(fid, row_map[fid][1], gv_mm(fid, 'width'), gv_mm(fid, 'length')) for fid, ok in dl_res.items() if ok]
    vis = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for fid, res in pool.map(extract_v45_visual, vtasks, chunksize=4):
            if res is not None: vis[fid] = res

    # Run Auto-Deskewed Tier-2 Seam Fit on Top 40 pairs with both photos!
    s2_tasks = [(x['a'], x['b'], 0) for x in top50[:40] if x['a'] in vis and x['b'] in vis]
    slim = {fid: {'cdli': row_map[fid][1], 'bm_w': gv_mm(fid, 'width'), 'bm_l': gv_mm(fid, 'length'), 'deskew_ang': vis[fid]['deskew_ang']} for fid in vis}
    s2_map = {}
    with ProcessPoolExecutor(max_workers=6, initializer=_init_w, initargs=(slim,)) as pool:
        for res in pool.map(_eval_s2_deskewed, s2_tasks, chunksize=2):
            if res: s2_map[(res['a'], res['b'])] = res

    for item in top50:
        a, b = item['a'], item['b']
        if a in vis and b in vis:
            va, vb = vis[a], vis[b]
            item['chr_raw_d'] = round(float(np.linalg.norm(np.array(va['raw_chr']) - np.array(vb['raw_chr']))), 4)
            item['wb_wass'] = round(float(np.mean(np.abs(np.array(va['wb_q25'])-np.array(vb['wb_q25']))+np.abs(np.array(va['wb_med'])-np.array(vb['wb_med']))+np.abs(np.array(va['wb_q75'])-np.array(vb['wb_q75'])))), 1)
            item['wA_hA'] = f"{va['w_mm']:.0f}x{va['h_mm']:.0f}"
            item['wB_hB'] = f"{vb['w_mm']:.0f}x{vb['h_mm']:.0f}"
        s2 = s2_map.get((a, b))
        if s2:
            item['rel_edge_cov'] = round(s2['rel_edge_cov'], 2)
            item['obv_score'] = round(s2['obv_score'], 1)
            item['seam_dE'] = round(s2['seam_dE'], 1) if not np.isnan(s2['seam_dE']) else None

    # Print comprehensive audit table of Top 35 pairs!
    print("================ TOP 35 PAIRS FROM 500-TABLET UNSEEN PILOT (v5.0) ================")
    for rk, x in enumerate(top50[:35], 1):
        tag = "REAL-JOIN!" if x['already_joined_ebl'] else ("LIKELY-DUP" if (x['a4_ov'] >= 0.45 or x['exact_line_ov'] >= 0.35) else "NOVEL     ")
        ga = x['genres_a'].split(' > ')[-1][:16]
        gb = x['genres_b'].split(' > ')[-1][:16]
        ch = f"{x.get('chr_raw_d', -1):.3f}" if 'chr_raw_d' in x else "  n/a"
        print(f"#{rk:2d} [{tag}] {x['a']:12s} + {x['b']:12s} | sc={x['score_v50']:5.2f} | a2={x['a2']:.2f} a3={x['a3']:.2f} w1={x['w1']:.2f} a4={x['a4_ov']:.2f} lOv={x['exact_line_ov']:.2f} od={x['ortho_d']:.2f} chr={ch} | {ga} <-> {gb}")

    # Save audit JSON & pilot sample IDs for Phase-2 retuning!
    out_json = os.path.join(OUT_DIR, 'pilot_500_v50_audit.json')
    with open(out_json, 'w') as f:
        json.dump({'n_sample': len(sample), 'sample_ids': fids, 'n_redisc_top80': n_redisc, 'top80': top80}, f, indent=2)

    # Render side-by-side contact sheet of top 12 NOVEL (non-already-joined) leads for visual audit!
    novel12 = [x for x in top50 if not x['already_joined_ebl'] and x['a'] in vis and x['b'] in vis][:12]
    rows_img = []
    for rk, x in enumerate(novel12, 1):
        imA = cv2.imread(os.path.join(RAW_DIR, f"{x['cdli_a']}.jpg"))
        imB = cv2.imread(os.path.join(RAW_DIR, f"{x['cdli_b']}.jpg"))
        if imA is None or imB is None: continue
        def fit(im, h=200, w=460):
            sc = min(h/im.shape[0], w/im.shape[1])
            r = cv2.resize(im, (int(im.shape[1]*sc), int(im.shape[0]*sc)))
            can = np.zeros((h, w, 3), np.uint8); can[:r.shape[0], :r.shape[1]] = r; return can
        cA, cB = fit(imA), fit(imB)
        cv2.putText(cA, f"N{rk}: {x['a']} ({x.get('wA_hA','?')}mm) {x['genres_a'].split(' > ')[-1][:20]}", (4,192), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0,255,255), 1)
        cv2.putText(cB, f"{x['b']} ({x.get('wB_hB','?')}mm) a2={x['a2']:.2f} a4={x['a4_ov']:.2f} od={x['ortho_d']:.2f} chr={x.get('chr_raw_d',0):.3f}", (4,192), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0,255,255), 1)
        rows_img.append(np.hstack([cA, np.full((200,8,3), 90, np.uint8), cB]))
    if rows_img:
        sheet = np.vstack(rows_img)
        sp = '/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/f422b216-99bb-4a4f-97bc-9a24499922fe/scratch/pilot500_top12_novel.jpg'
        cv2.imwrite(sp, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"Saved visual audit sheet -> {sp}")

    print(f"\nPILOT 500 v5.0 DONE in {time.time()-t0:.1f}s -> {out_json}", flush=True)

if __name__ == '__main__':
    main()
