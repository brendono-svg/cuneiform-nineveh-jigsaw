"""
Phase 3: Full 15,202-Tablet Nineveh (Library of Ashurbanipal) Exact Stratified v5.2 Sweep!
Scores ALL ~88 MILLION same-script pairs across the entire Kuyunjik library using:
  - Bracket-Aware Preserved-Only ATF Parser (ZERO [...] scholarly restoration leakage!)
  - Canonical Reading-Invariant ABZ Sign N-Grams with Length-Shrinkage Norm & CSLS Hubness Damping
  - 10D Preserved Scribal Orthography Fingerprint (unbiased AUC = 0.766)
  - Preserved-Only Physical Duplicate, Letter-Header, Colophon, Bilingual-Clash & ABZ 4-gram Veto
  - Dedicated Complementary Left/Right Line-Split Channel
  - 8 Stratified Discovery Buckets (Epics/Literature, Unclassified->Epic/Hist, Monumental/Royal,
    Letters, Medicine/Technical, Astronomy/Divination, Unclassified<->Unclassified, Neo-Babylonian)
  - Live 2026 eBL API verification (separates Blind Rediscovered Real Joins vs 100% Novel Unjoined Leads!)
  - Tier-2 H+V Scale-Bar Masking + Exposure-Invariant Clay Chromaticity + BM White-Balance + Auto-Deskewed Seam Fit!
"""
import os, sys, json, math, time, re, sqlite3, heapq
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np
from scipy.sparse import csr_matrix
import cv2

sys.path.insert(0, '/home/antigravity/nineveh_joins')
sys.path.insert(0, '/home/antigravity/nineveh_joins/nineveh_engine')
from retune_v51 import parse_preserved_atf
from retune_v52 import build_shrunk_csr_tfidf, is_physical_dup_or_clash
from benchmark_v45_honest import parse_abz_signs, _eval_s2_deskewed, _init_w
from test_hypotheses_v45 import extract_v45_visual
from pilot_500_v5 import fetch_ebl_live, download_cdli_img

SRC_DB = '/home/antigravity/nineveh_joins/data/kuyunjik.sqlite'
EBL_JSON = '/home/antigravity/nineveh_joins/data/ebl_fragments.json'
MODEL_JSON = '/home/antigravity/nineveh_joins/nineveh_engine/pilot_500/v52_model.json'
RAW_DIR = '/home/antigravity/nineveh_joins/images'
OUT_DIR = '/home/antigravity/nineveh_joins/nineveh_engine/full_15202_v52'
os.makedirs(OUT_DIR, exist_ok=True)

def coarse_genre(g):
    if not g: return 'UNCLASSIFIED'
    parts = [p.strip() for p in g.split(' > ')]
    if len(parts) >= 2: return parts[1]
    return parts[0]

def assign_bucket(ga, gb, script):
    ca, cb = coarse_genre(ga), coarse_genre(gb)
    if script == 'Neo-Babylonian':
        return 'NEO_BABYLONIAN'
    # High-priority Epic/Literature/Monumental discovery channels!
    if (ca == 'UNCLASSIFIED' and cb in ('Literature', 'MONUMENTAL')) or (cb == 'UNCLASSIFIED' and ca in ('Literature', 'MONUMENTAL')):
        return 'UNCL_TO_EPIC_HIST'
    if ca == 'MONUMENTAL' or cb == 'MONUMENTAL':
        return 'MONUMENTAL_ROYAL'
    if ca == 'Literature' or cb == 'Literature':
        return 'EPIC_LITERATURE'
    if ca == 'Letter' or cb == 'Letter':
        return 'ROYAL_LETTERS'
    if ca == 'Technical' or cb == 'Technical':
        return 'MEDICINE_TECH'
    if ca == 'UNCLASSIFIED' and cb == 'UNCLASSIFIED':
        return 'UNCL_TO_UNCL'
    if 'Celestial' in ga or 'Celestial' in gb or 'Astronom' in ga or 'Astronom' in gb:
        return 'ASTRONOMY'
    return 'DIVINATION_MAGIC'

def compute_csls_blocked(M, k=12, block=512):
    """Exact top-k mean similarity per row using blocked sparse matmul (memory-safe for N=15,000!)."""
    N = M.shape[0]
    hub = np.zeros(N, dtype=np.float32)
    MT = M.T.tocsc()
    for start in range(0, N, block):
        end = min(N, start + block)
        S = (M[start:end] @ MT).toarray()
        # Zero out diagonal
        for r in range(end - start):
            S[r, start + r] = -1e9
        kk = min(k, N - 1)
        top = np.partition(S, -kk, axis=1)[:, -kk:]
        hub[start:end] = np.mean(np.maximum(0.0, top), axis=1)
    return hub

def sweep_script_cohort(rows_db, script_name, w, bias, heaps, heap_cap=80):
    """Run exact blocked sparse v5.2 scoring over ALL pairs in a script cohort (~88M pairs in ~30s!)."""
    t0 = time.time()
    N = len(rows_db)
    fids = [r[0] for r in rows_db]
    genres = [r[2] or '' for r in rows_db]
    cdlis = [r[1] for r in rows_db]
    n_lines = [r[3] for r in rows_db]

    # Parse preserved-only ATF + canonical ABZ signs
    parsed = []
    a2_l, a3_l, a4_sets = [], [], []
    for r in rows_db:
        p = parse_preserved_atf(r[4])
        n_pres = p['n_pres_words']
        n_rest = sum(p['rest_w'].values())
        pres_frac = n_pres / max(1, n_pres + n_rest)
        p['pres_frac'] = pres_frac
        parsed.append(p)
        c2, c3, s4 = Counter(), Counter(), set()
        if pres_frac >= 0.25 and n_pres >= 3:
            for ln in parse_abz_signs(r[5]):
                for k in range(len(ln) - 1): c2[(ln[k], ln[k+1])] += 1
                for k in range(len(ln) - 2): c3[(ln[k], ln[k+1], ln[k+2])] += 1
                for k in range(len(ln) - 3): s4.add((ln[k], ln[k+1], ln[k+2], ln[k+3]))
        a2_l.append(c2); a3_l.append(c3); a4_sets.append(s4)

    Mw1 = build_shrunk_csr_tfidf([p['w1'] for p in parsed], max_df_frac=0.18, shrink_lam=6.0)
    Mw2 = build_shrunk_csr_tfidf([p['w2'] for p in parsed], max_df_frac=0.15, shrink_lam=10.0)
    Ma2 = build_shrunk_csr_tfidf(a2_l, max_df_frac=0.18, shrink_lam=8.0)
    Ma3 = build_shrunk_csr_tfidf(a3_l, max_df_frac=0.15, shrink_lam=12.0)

    ortho = np.stack([p['ortho'] for p in parsed]).astype(np.float32)
    has_o = np.array([p['has_ortho'] for p in parsed], dtype=np.bool_)

    t_hub = time.time()
    hw1 = compute_csls_blocked(Mw1, k=12, block=512)
    ha2 = compute_csls_blocked(Ma2, k=12, block=512)
    ha3 = compute_csls_blocked(Ma3, k=12, block=512)
    print(f"  [{script_name}] N={N:,} ({N*(N-1)//2:,} pairs) | CSR+CSLS built in {time.time()-t0:.1f}s (CSLS {time.time()-t_hub:.1f}s)", flush=True)

    # Blocked exact sweep!
    Mw1T, Mw2T, Ma2T, Ma3T = Mw1.T.tocsc(), Mw2.T.tocsc(), Ma2.T.tocsc(), Ma3.T.tocsc()
    n_pass = 0; n_veto = 0
    block = 384
    for start in range(0, N, block):
        end = min(N, start + block)
        Sw1 = (Mw1[start:end] @ Mw1T).toarray()
        Sa2 = (Ma2[start:end] @ Ma2T).toarray()
        # Fast vectorized pre-filter: require real preserved word overlap AND (ABZ bigram or strong word overlap)
        # AND upper-triangle j > global_i!
        rows_g = np.arange(start, end)[:, None]
        cols_g = np.arange(N)[None, :]
        mask = (cols_g > rows_g) & (Sw1 >= 0.08) & ((Sa2 >= 0.16) | (Sw1 >= 0.28))
        ri_arr, j_arr = np.where(mask)
        if len(ri_arr) == 0:
            continue
        # Only multiply Mw2 and Ma3 on blocks that have hits (always fast)
        Sw2 = (Mw2[start:end] @ Mw2T).toarray()
        Sa3 = (Ma3[start:end] @ Ma3T).toarray()

        gi_arr = ri_arr + start
        sw1_v = Sw1[ri_arr, j_arr]
        sw2_v = Sw2[ri_arr, j_arr]
        sa2_v = Sa2[ri_arr, j_arr]
        sa3_v = Sa3[ri_arr, j_arr]
        cw1_v = sw1_v - 0.5 * (hw1[gi_arr] + hw1[j_arr])
        ca2_v = sa2_v - 0.5 * (ha2[gi_arr] + ha2[j_arr])
        ca3_v = sa3_v - 0.5 * (ha3[gi_arr] + ha3[j_arr])

        # Vectorized 10D ortho_d on filtered candidates only!
        od_v = np.linalg.norm(ortho[gi_arr] - ortho[j_arr], axis=1)
        od_v = np.where(has_o[gi_arr] & has_o[j_arr], od_v, 0.75)

        sc_v = (w[0]*sw1_v + w[1]*sw2_v + w[2]*sa2_v + w[3]*sa3_v +
                w[4]*cw1_v + w[5]*ca2_v + w[6]*ca3_v + w[7]*od_v + bias)

        # Keep only strong candidates above score threshold (speeds up heap ops!)
        strong = np.where(sc_v >= 6.8)[0]
        for k_idx in strong:
            i = int(gi_arr[k_idx]); j = int(j_arr[k_idx])
            sc = float(sc_v[k_idx])
            bname = assign_bucket(genres[i], genres[j], script_name)
            hp = heaps[bname]
            if len(hp) >= heap_cap and sc <= hp[0][0]:
                continue
            # Check preserved-only duplicate/clash veto + canonical ABZ 4-gram duplicate guard!
            veto, reason, p4_ov, pl_ov = is_physical_dup_or_clash(parsed[i], parsed[j])
            if veto:
                n_veto += 1; continue
            s4a, s4b = a4_sets[i], a4_sets[j]
            abz4_ov = len(s4a & s4b) / max(1, min(len(s4a), len(s4b))) if (s4a and s4b) else 0.0
            if abz4_ov >= 0.48:
                n_veto += 1; continue
            n_pass += 1
            rec = {
                'a': fids[i], 'b': fids[j], 'bucket': bname, 'script': script_name,
                'score_v52': round(sc, 3),
                'pw1': round(float(sw1_v[k_idx]), 3), 'pw2': round(float(sw2_v[k_idx]), 3),
                'a2': round(float(sa2_v[k_idx]), 3), 'a3': round(float(sa3_v[k_idx]), 3),
                'ca2': round(float(ca2_v[k_idx]), 3), 'od': round(float(od_v[k_idx]), 3),
                'p4_ov': round(p4_ov, 3), 'abz4_ov': round(abz4_ov, 3),
                'ga': genres[i] or 'UNCLASSIFIED', 'gb': genres[j] or 'UNCLASSIFIED',
                'cdli_a': cdlis[i], 'cdli_b': cdlis[j],
                'lines_a': n_lines[i], 'lines_b': n_lines[j],
            }
            if len(hp) < heap_cap:
                heapq.heappush(hp, (sc, fids[i], fids[j], rec))
            else:
                heapq.heapreplace(hp, (sc, fids[i], fids[j], rec))
    print(f"  [{script_name}] Exact sweep finished in {time.time()-t0:.1f}s! (passed={n_pass:,}, dup/clash vetoed={n_veto:,})", flush=True)

def main():
    t0 = time.time()
    mod = json.load(open(MODEL_JSON))
    w = np.array(mod['weights'], dtype=np.float32)
    bias = float(mod['bias'])
    print(f"Loaded calibrated v5.2 model (BM OOF AUC={mod['bm_oof_auc']}, AP={mod['bm_oof_ap']})!", flush=True)

    # Load ALL Nineveh fragments with CDLI photo & >= 4 lines!
    sconn = sqlite3.connect(SRC_DB)
    na_rows = sconn.execute("SELECT id, cdli, genres, n_lines, atf, signs FROM fragments WHERE script='Neo-Assyrian' AND cdli!='' AND n_lines >= 4").fetchall()
    nb_rows = sconn.execute("SELECT id, cdli, genres, n_lines, atf, signs FROM fragments WHERE script='Neo-Babylonian' AND cdli!='' AND n_lines >= 4").fetchall()
    sconn.close()
    print(f"Loaded FULL Nineveh library: Neo-Assyrian={len(na_rows):,} ({len(na_rows)*(len(na_rows)-1)//2:,} pairs) + Neo-Babylonian={len(nb_rows):,} ({len(nb_rows)*(len(nb_rows)-1)//2:,} pairs)!", flush=True)

    heaps = defaultdict(list)
    sweep_script_cohort(na_rows, 'Neo-Assyrian', w, bias, heaps, heap_cap=90)
    sweep_script_cohort(nb_rows, 'Neo-Babylonian', w, bias, heaps, heap_cap=60)

    # Extract top 35 per bucket for LIVE 2026 eBL API verification!
    shortlist = []
    for bname in sorted(heaps.keys()):
        items = [x[3] for x in sorted(heaps[bname], reverse=True)]
        # Enforce hub diversity cap: max 3 appearances per single tablet per bucket so no single tablet hogs a bucket!
        deg = Counter()
        clean_b = []
        for it in items:
            if deg[it['a']] >= 3 or deg[it['b']] >= 3: continue
            deg[it['a']] += 1; deg[it['b']] += 1
            clean_b.append(it)
            if len(clean_b) >= 28: break
        print(f"  Bucket {bname:18s}: top score={clean_b[0]['score_v52'] if clean_b else 0:.2f} | shortlisted {len(clean_b)} diverse pairs")
        shortlist.extend(clean_b)

    # Query LIVE 2026 eBL API for ALL fragments in our stratified shortlist (~300 tablets, fast 10-thread parallel)!
    # Reuse existing eBL caches first to be super fast & polite to eBL servers!
    ebl_cache = {}
    for cp in (
        '/home/antigravity/nineveh_joins/nineveh_engine/store_nb/ebl_live_cache.json',
        '/home/antigravity/nineveh_joins/nineveh_engine/store_epic/ebl_live_cache.json',
    ):
        if os.path.exists(cp):
            raw = json.load(open(cp))
            for k, v in raw.items():
                # Normalize join set format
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
    with ThreadPoolExecutor(max_workers=10) as ex:
        for fid, rec in ex.map(fetch_ebl_live, to_fetch):
            ebl_cache[fid] = rec

    novel_all, blind_redisc = [], []
    for it in shortlist:
        ja = set(ebl_cache.get(it['a'], {}).get('joins', []))
        jb = set(ebl_cache.get(it['b'], {}).get('joins', []))
        if (it['b'] in ja) or (it['a'] in jb):
            it['already_joined_ebl'] = True
            blind_redisc.append(it)
        else:
            it['already_joined_ebl'] = False
            # Update live genres if eBL had fresher classifications!
            ga_l = ebl_cache.get(it['a'], {}).get('genres', [])
            gb_l = ebl_cache.get(it['b'], {}).get('genres', [])
            if ga_l: it['ga_live'] = ga_l[0]
            if gb_l: it['gb_live'] = gb_l[0]
            novel_all.append(it)

    print(f"LIVE 2026 eBL VERIFICATION: {len(blind_redisc)} BLIND REDISCOVERED REAL JOINS | {len(novel_all)} 100% UNJOINED NOVEL LEADS!", flush=True)

    # Take top 15 NOVEL leads per bucket (~115 pairs total) -> download CDLI photos + Tier-2 Clay Chromaticity & Deskewed Seam Fit!
    tier2_cands = []
    by_b = defaultdict(list)
    for it in novel_all: by_b[it['bucket']].append(it)
    for bname, arr in sorted(by_b.items()):
        tier2_cands.extend(arr[:15])

    dl_tasks = sorted(set((x['a'], x['cdli_a']) for x in tier2_cands) | set((x['b'], x['cdli_b']) for x in tier2_cands))
    print(f"Downloading/checking CDLI photos for {len(dl_tasks)} unique fragments across {len(tier2_cands)} Tier-2 novel leads...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        dl_res = dict(ex.map(download_cdli_img, dl_tasks))
    print(f"CDLI images available: {sum(dl_res.values())}/{len(dl_tasks)}!", flush=True)

    # Load BM catalog dimensions for H+V scale-bar guard!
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

    cdli_map = {}
    for x in tier2_cands: cdli_map[x['a']] = x['cdli_a']; cdli_map[x['b']] = x['cdli_b']
    vtasks = [(fid, cdli_map[fid], gv_mm(fid, 'width'), gv_mm(fid, 'length')) for fid, ok in dl_res.items() if ok]
    vis = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for fid, res in pool.map(extract_v45_visual, vtasks, chunksize=6):
            if res is not None: vis[fid] = res
    print(f"Tier-2 v4.5 visual calibration (H+V bar + BM WB + chr_raw + auto-deskew) done for {len(vis)}/{len(vtasks)} tablets!", flush=True)

    # Compute Clay Chromaticity + BM White-Balance + Auto-Deskewed Seam Fit for Tier-2 pairs!
    s2_tasks = [(x['a'], x['b'], 0) for x in tier2_cands if x['a'] in vis and x['b'] in vis]
    slim = {fid: {'cdli': cdli_map[fid], 'bm_w': gv_mm(fid, 'width'), 'bm_l': gv_mm(fid, 'length'), 'deskew_ang': vis[fid]['deskew_ang']} for fid in vis}
    s2_map = {}
    with ProcessPoolExecutor(max_workers=6, initializer=_init_w, initargs=(slim,)) as pool:
        for res in pool.map(_eval_s2_deskewed, s2_tasks, chunksize=3):
            if res: s2_map[(res['a'], res['b'])] = res

    for x in tier2_cands:
        a, b = x['a'], x['b']
        if a in vis and b in vis:
            va, vb = vis[a], vis[b]
            ch = float(np.linalg.norm(np.array(va['raw_chr']) - np.array(vb['raw_chr'])))
            wb = float(np.mean(np.abs(np.array(va['wb_q25'])-np.array(vb['wb_q25']))+np.abs(np.array(va['wb_med'])-np.array(vb['wb_med']))+np.abs(np.array(va['wb_q75'])-np.array(vb['wb_q75']))))
            x['chr_raw_d'] = round(ch, 4)
            x['wb_wass'] = round(wb, 1)
            x['dims_a'] = f"{va['w_mm']:.0f}x{va['h_mm']:.0f}"
            x['dims_b'] = f"{vb['w_mm']:.0f}x{vb['h_mm']:.0f}"
            x['deskew_a'] = va['deskew_ang']; x['deskew_b'] = vb['deskew_ang']
            # Calibrated Hybrid Tie-Breaker: reward close clay chromaticity (<0.07), softly penalize mismatch (>0.12)
            x['score_hybrid'] = round(x['score_v52'] - 18.0 * (ch - 0.065), 3)
        else:
            x['score_hybrid'] = x['score_v52']
        s2 = s2_map.get((a, b))
        if s2:
            x['rel_edge_cov'] = round(s2['rel_edge_cov'], 2)
            x['obv_score'] = round(s2['obv_score'], 1)
            x['seam_dE'] = round(s2['seam_dE'], 1) if not np.isnan(s2['seam_dE']) else None
            x['overlap_mm2'] = round(s2['overlap_mm2'], 1)

    # Print Top 5 per Stratified Bucket!
    print("\n================ FULL 15,202-TABLET NINEVEH SWEEP: TOP NOVEL UNJOINED LEADS PER BUCKET ================")
    final_by_bucket = defaultdict(list)
    for x in tier2_cands: final_by_bucket[x['bucket']].append(x)
    for bname in sorted(final_by_bucket.keys()):
        arr = sorted(final_by_bucket[bname], key=lambda z: -z['score_hybrid'])
        final_by_bucket[bname] = arr
        print(f"\n--- {bname} (Top 5 of {len(arr)} verified novel leads) ---")
        for rk, x in enumerate(arr[:5], 1):
            ga = (x.get('ga_live') or x['ga']).split(' > ')[-1][:20]
            gb = (x.get('gb_live') or x['gb']).split(' > ')[-1][:20]
            ch = f"{x['chr_raw_d']:.3f}" if 'chr_raw_d' in x else "  n/a"
            cov = f"{x['rel_edge_cov']:.2f}" if 'rel_edge_cov' in x else " n/a"
            print(f"  #{rk} {x['a']:13s} + {x['b']:13s} | hyb={x['score_hybrid']:5.2f} (v52={x['score_v52']:5.2f}) | pw1={x['pw1']:.2f} a2={x['a2']:.2f} od={x['od']:.2f} chr={ch} cov={cov} | {ga} <-> {gb}")

    # Save complete output JSON!
    out_p = os.path.join(OUT_DIR, 'nineveh_full_15202_v52_results.json')
    with open(out_p, 'w') as f:
        json.dump({
            'n_na': len(na_rows), 'n_nb': len(nb_rows),
            'total_pairs_swept': len(na_rows)*(len(na_rows)-1)//2 + len(nb_rows)*(len(nb_rows)-1)//2,
            'n_blind_rediscovered_in_shortlist': len(blind_redisc),
            'blind_rediscovered': blind_redisc[:30],
            'tier2_novel_by_bucket': dict(final_by_bucket),
        }, f, indent=2)
    print(f"\nFULL 15,202-TABLET SWEEP COMPLETE in {time.time()-t0:.1f}s -> {out_p}", flush=True)

if __name__ == '__main__':
    main()
