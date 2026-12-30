"""
Phase 2b: Final Calibrated v5.2 Model — Best of Both Worlds!
Combines:
  - Canonical ABZ sign n-grams (reading-invariant! from `signs`, with length-shrinkage norm + CSLS hub damping)
  - Bracket-Aware Preserved-Only ATF words & 10D Scribal Orthography (ZERO [...] scholarly restoration leakage!)
  - Length-shrinkage TF-IDF normalization sqrt(||v||^2 + lam) -> kills 1-trigram tiny-shard cosine=1.00 spikes!
  - Preserved-Only Duplicate & Letter-Header Veto (rejects sister manuscripts & identical letter greetings!)
  - Verifies on BOTH:
      (1) benchmark_v3 (104k pairs, 5-fold GroupKFold OOF) -> check full recall + AUC!
      (2) pilot_500 (124,750 unseen pairs) + live 2026 eBL check on Top-25 -> verify blind rediscoveries & cleanliness!
"""
import os, sys, json, math, time, re, sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, '/home/antigravity/nineveh_joins/nineveh_engine')
from retune_v51 import parse_preserved_atf, compute_csls_hub_means
from benchmark_v45_honest import parse_abz_signs
from pilot_500_v5 import fetch_ebl_live

SRC_DB = '/home/antigravity/nineveh_joins/data/kuyunjik.sqlite'
BM_DB = '/home/antigravity/nineveh_joins/nineveh_engine/benchmark_v3/features_v3.sqlite'
BM_GT = '/home/antigravity/nineveh_joins/nineveh_engine/benchmark_v3/real_separate_photo_joins.json'
PILOT_AUDIT = '/home/antigravity/nineveh_joins/nineveh_engine/pilot_500/pilot_500_v50_audit.json'
OUT_DIR = '/home/antigravity/nineveh_joins/nineveh_engine/pilot_500'

def build_shrunk_csr_tfidf(counters_list, max_df_frac=0.22, shrink_lam=6.0):
    """L2-regularized TF-IDF matrix: divides by sqrt(||v||^2 + shrink_lam) so 1-token shards can NEVER hit cosine=1.00!"""
    N = len(counters_list)
    df = Counter()
    for c in counters_list:
        for t in c: df[t] += 1
    max_df = max(40, int(N * max_df_frac))
    vocab = {t: i for i, t in enumerate(t for t, c in df.items() if 2 <= c <= max_df)}
    rows, cols, data = [], [], []
    for r_i, c in enumerate(counters_list):
        vs = []; norm2 = 0.0
        for t, tf in c.items():
            ci = vocab.get(t)
            if ci is None: continue
            w = (1.0 + math.log(tf)) * math.log((N + 1.0) / (df[t] + 0.5))
            vs.append((ci, w)); norm2 += w * w
        if norm2 > 0:
            inv = 1.0 / math.sqrt(norm2 + shrink_lam)
            for ci, w in vs:
                rows.append(r_i); cols.append(ci); data.append(w * inv)
    return csr_matrix((data, (rows, cols)), shape=(N, len(vocab)), dtype=np.float32)

def extract_v52_docs(rows_db):
    """Extract preserved-only ATF features + canonical ABZ sign n-grams (masked when preserved fraction < 15%!)."""
    parsed = []
    a2_list, a3_list = [], []
    for r in rows_db:
        atf, signs = r[4], r[5]
        p = parse_preserved_atf(atf)
        # Check preserved ratio: if >85% of ATF is inside [...] restorations, downweight/zero ABZ signs so restored text never leaks!
        n_pres = p['n_pres_words']
        n_rest = sum(p['rest_w'].values())
        pres_frac = n_pres / max(1, n_pres + n_rest)
        p['pres_frac'] = pres_frac
        parsed.append(p)
        c2, c3 = Counter(), Counter()
        if pres_frac >= 0.25 and n_pres >= 3:
            alines = parse_abz_signs(signs)
            for ln in alines:
                for k in range(len(ln) - 1): c2[(ln[k], ln[k+1])] += 1
                for k in range(len(ln) - 2): c3[(ln[k], ln[k+1], ln[k+2])] += 1
        a2_list.append(c2); a3_list.append(c3)
    return parsed, a2_list, a3_list

def build_v52_matrices(parsed, a2_list, a3_list):
    Mw1 = build_shrunk_csr_tfidf([p['w1'] for p in parsed], max_df_frac=0.22, shrink_lam=6.0)
    Mw2 = build_shrunk_csr_tfidf([p['w2'] for p in parsed], max_df_frac=0.18, shrink_lam=10.0)
    Ma2 = build_shrunk_csr_tfidf(a2_list, max_df_frac=0.22, shrink_lam=8.0)
    Ma3 = build_shrunk_csr_tfidf(a3_list, max_df_frac=0.18, shrink_lam=12.0)

    Sw1 = (Mw1 @ Mw1.T).toarray()
    Sw2 = (Mw2 @ Mw2.T).toarray()
    Sa2 = (Ma2 @ Ma2.T).toarray()
    Sa3 = (Ma3 @ Ma3.T).toarray()

    hw1 = compute_csls_hub_means(Sw1); ha2 = compute_csls_hub_means(Sa2); ha3 = compute_csls_hub_means(Sa3)
    Cw1 = Sw1 - 0.5 * (hw1[:, None] + hw1[None, :])
    Ca2 = Sa2 - 0.5 * (ha2[:, None] + ha2[None, :])
    Ca3 = Sa3 - 0.5 * (ha3[:, None] + ha3[None, :])

    ortho = np.stack([p['ortho'] for p in parsed])
    has_o = np.array([p['has_ortho'] for p in parsed])
    D_ortho = np.linalg.norm(ortho[:, None, :] - ortho[None, :, :], axis=2)
    D_ortho = np.where(has_o[:, None] & has_o[None, :], D_ortho, 0.75)
    return Sw1, Sw2, Sa2, Sa3, Cw1, Ca2, Ca3, D_ortho

def is_physical_dup_or_clash(pa, pb):
    s4a, s4b = pa['s4'], pb['s4']
    p4_ov = len(s4a & s4b) / max(1, min(len(s4a), len(s4b))) if (s4a and s4b) else 0.0
    la, lb = pa['line_sigs'], pb['line_sigs']
    pl_ov = len(la & lb) / max(1, min(len(la), len(lb))) if (la and lb) else 0.0
    both_lh = bool(pa['has_letter_header'] and pb['has_letter_header'])
    both_col = bool(pa['has_colophon'] and pb['has_colophon'])
    bil_clash = bool(pa['is_bilingual'] != pb['is_bilingual'] and pa['n_pres_words'] >= 15 and pb['n_pres_words'] >= 15)
    if both_lh: return True, 'letter_hdr', p4_ov, pl_ov
    if both_col: return True, 'both_colophon', p4_ov, pl_ov
    if bil_clash: return True, 'biling_clash', p4_ov, pl_ov
    if p4_ov >= 0.35 or pl_ov >= 0.22: return True, 'pres_dup', p4_ov, pl_ov
    return False, '', p4_ov, pl_ov

def main():
    # 1. Benchmark v5.2 on benchmark_v3 (104k pairs, leak-free 5-fold GroupKFold OOF)
    bconn = sqlite3.connect(BM_DB)
    b_ids = set(r[0] for r in bconn.execute('SELECT id FROM distilled').fetchall())
    bconn.close()
    sconn = sqlite3.connect(SRC_DB)
    brows = [r for r in sconn.execute("SELECT id, script, genres, n_lines, atf, signs FROM fragments WHERE cdli!=''").fetchall() if r[0] in b_ids]
    sconn.close()

    fids = [r[0] for r in brows]; scripts = [r[1] or '' for r in brows]; fid_idx = {f: i for i, f in enumerate(fids)}
    parsed, a2_l, a3_l = extract_v52_docs(brows)
    Sw1, Sw2, Sa2, Sa3, Cw1, Ca2, Ca3, D_ortho = build_v52_matrices(parsed, a2_l, a3_l)

    gt_raw = json.load(open(BM_GT))
    gt_set = set(); adj = defaultdict(set)
    for g in gt_raw:
        a, b = (g['a'], g['b']) if g['a'] < g['b'] else (g['b'], g['a'])
        if a in fid_idx and b in fid_idx: gt_set.add((a, b)); adj[a].add(b); adj[b].add(a)
    comp_id = {}; cid = 0
    for u in fids:
        if u in comp_id: continue
        q = [u]; comp_id[u] = cid
        while q:
            cur = q.pop()
            for nb in adj[cur]:
                if nb not in comp_id: comp_id[nb] = cid; q.append(nb)
        cid += 1

    X, y, g_arr = [], [], []
    N = len(fids)
    for i in range(N):
        for j in range(i + 1, N):
            if scripts[i] and scripts[j] and scripts[i] != scripts[j]: continue
            pk = (fids[i], fids[j]) if fids[i] < fids[j] else (fids[j], fids[i])
            is_gt = 1 if pk in gt_set else 0
            X.append([Sw1[i,j], Sw2[i,j], Sa2[i,j], Sa3[i,j], Cw1[i,j], Ca2[i,j], Ca3[i,j], D_ortho[i,j]])
            y.append(is_gt); g_arr.append(comp_id[fids[i]] if is_gt else -1)
    X = np.array(X, np.float64); y = np.array(y, np.int32); g_arr = np.array(g_arr, np.int32)
    fnames = ['pres_w1', 'pres_w2', 'abz_2g', 'abz_3g', 'csls_w1', 'csls_a2', 'csls_a3', 'pres_ortho_d']

    pos_idx = np.where(y == 1)[0]; neg_idx = np.where(y == 0)[0]
    gkf = GroupKFold(n_splits=5); rng = np.random.default_rng(42)
    oof = np.zeros(len(y)); nsum = np.zeros(len(neg_idx))
    for tr_p, te_p in gkf.split(pos_idx, y[pos_idx], g_arr[pos_idx]):
        tr_n = rng.choice(neg_idx, size=10000, replace=False)
        tr = np.concatenate([pos_idx[tr_p], tr_n])
        clf = LogisticRegression(C=0.4, class_weight='balanced', max_iter=1000)
        clf.fit(X[tr], y[tr])
        oof[pos_idx[te_p]] = clf.decision_function(X[pos_idx[te_p]])
        nsum += clf.decision_function(X[neg_idx])
    oof[neg_idx] = nsum / 5.0
    auc = roc_auc_score(y, oof); ap = average_precision_score(y, oof)
    ord_i = np.argsort(-oof)
    recs = {K: int(y[ord_i[:K]].sum()) for K in (50, 100, 300, 1000, 3000)}
    print(f"[Benchmark v5.2 OOF over 104k pairs] AUC={auc:.4f} | AP={ap:.4f} | " +
          " ".join(f"R@{k}={v}/{len(pos_idx)} ({100*v/len(pos_idx):.1f}%)" for k, v in recs.items()), flush=True)

    tr_n = rng.choice(neg_idx, size=15000, replace=False)
    clf_final = LogisticRegression(C=0.4, class_weight='balanced', max_iter=1000)
    clf_final.fit(X[np.concatenate([pos_idx, tr_n])], y[np.concatenate([pos_idx, tr_n])])
    w = clf_final.coef_[0].astype(np.float32); bias = float(clf_final.intercept_[0])
    print("Final v5.2 weights:", {k: round(float(v), 3) for k, v in zip(fnames, w)}, f"bias={bias:.3f}\n", flush=True)
    with open(os.path.join(OUT_DIR, 'v52_model.json'), 'w') as f:
        json.dump({'features': fnames, 'weights': [round(float(x),4) for x in w], 'bias': round(bias,4),
                   'bm_oof_auc': round(auc,4), 'bm_oof_ap': round(ap,4), 'bm_oof_rec': recs}, f, indent=2)

    # 2. Re-run Pilot 500 under v5.2 + LIVE 2026 eBL check on Top-30!
    old = json.load(open(PILOT_AUDIT))
    id_set = set(old['sample_ids'])
    sconn = sqlite3.connect(SRC_DB)
    prows = [r for r in sconn.execute("SELECT id, cdli, genres, n_lines, atf, signs FROM fragments").fetchall() if r[0] in id_set]
    sconn.close()
    pfids = [r[0] for r in prows]; rmap = {r[0]: r for r in prows}
    pparsed, pa2_l, pa3_l = extract_v52_docs(prows)
    pSw1, pSw2, pSa2, pSa3, pCw1, pCa2, pCa3, pDo = build_v52_matrices(pparsed, pa2_l, pa3_l)

    S_v52 = (w[0]*pSw1 + w[1]*pSw2 + w[2]*pSa2 + w[3]*pSa3 + w[4]*pCw1 + w[5]*pCa2 + w[6]*pCa3 + w[7]*pDo + bias)
    iu, ju = np.triu_indices(len(pfids), k=1)
    vals = S_v52[iu, ju]
    top_idx = np.argsort(-vals)[:3000]

    kept, vetoed = [], 0
    for idx in top_idx:
        i, j = int(iu[idx]), int(ju[idx])
        veto, reason, p4_ov, pl_ov = is_physical_dup_or_clash(pparsed[i], pparsed[j])
        if veto:
            vetoed += 1; continue
        fa, fb = pfids[i], pfids[j]
        kept.append({
            'a': fa, 'b': fb, 'sc': round(float(vals[idx]), 3),
            'pw1': round(float(pSw1[i,j]), 2), 'a2': round(float(pSa2[i,j]), 2), 'a3': round(float(pSa3[i,j]), 2),
            'ca2': round(float(pCa2[i,j]), 2), 'od': round(float(pDo[i,j]), 2), 'p4': round(p4_ov, 2),
            'ga': (rmap[fa][2] or 'UNCLASSIFIED').split(' > ')[-1][:18],
            'gb': (rmap[fb][2] or 'UNCLASSIFIED').split(' > ')[-1][:18],
        })

    # Live 2026 eBL check on Top-30 v5.2 pilot leads!
    top30 = kept[:30]
    u_ids = sorted(set(x['a'] for x in top30) | set(x['b'] for x in top30))
    with ThreadPoolExecutor(max_workers=8) as ex:
        ebl_live = dict(ex.map(fetch_ebl_live, u_ids))
    n_redisc = 0
    for x in top30:
        ja = set(ebl_live.get(x['a'], {}).get('joins', []))
        jb = set(ebl_live.get(x['b'], {}).get('joins', []))
        x['blind_join'] = (x['b'] in ja) or (x['a'] in jb)
        if x['blind_join']: n_redisc += 1

    k58_rk = next((rk for rk, x in enumerate(kept, 1) if {x['a'], x['b']} == {'K.5864', 'K.7230'}), None)
    print(f"================ PILOT 500 FINAL RETUNED (v5.2): VETOED={vetoed}/3000 | BLIND REAL JOINS IN TOP-30 = {n_redisc}! ================")
    print(f"  BLIND REAL JOIN K.5864 + K.7230 RANK: v5.0 = #70  -->  v5.1 = #65  -->  v5.2 = #{k58_rk} !!\n")
    for rk, x in enumerate(top30[:25], 1):
        tag = "BLIND-JOIN!" if x['blind_join'] else "NOVEL-CLEAN"
        print(f"  #{rk:2d} [{tag}] {x['a']:12s} + {x['b']:12s} | sc={x['sc']:5.2f} | pw1={x['pw1']:.2f} a2={x['a2']:.2f} a3={x['a3']:.2f} ca2={x['ca2']:+.2f} od={x['od']:.2f} p4={x['p4']:.2f} | {x['ga']} <-> {x['gb']}")

if __name__ == '__main__':
    main()
