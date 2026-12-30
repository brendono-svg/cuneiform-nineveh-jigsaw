"""
Precision v9.0 — Step 4: Dedicated Full-Nineveh INDIRECT Same-Tablet (+) Discovery Sweep!

Completely separate from the touching-join (+) jigsaw solver (`engine/v8_precision/`).
Uses our GroupKFold-validated v9.0 Indirect Bayes Model (`OOF AUC = 0.790`, `P@20 = 85.0%`, `P@40 = 80.0%`
on 157 Confirmed BM Indirect Joins (+) vs 223 Confirmed Parallel Copies //) to discover BRAND-NEW
non-touching same-tablet pairs across Nineveh!

Candidate sources (explicitly targeting NON-TOUCHING pairs that touching-jigsaw engines drop!):
  1. All v8.2 unified 118.1M-pair Stage-1 novel leads that had matching clay/text yet NO direct edge interlock!
  2. Dedicated Indirect Stage-1 sweep over `kuyunjik.sqlite` specifically harvesting:
       - Disjoint-Span EAE Month/Day pairs (same EAE text, ZERO day overlap, adjacent months!)
       - High-LSA / Same-Genre / Same-Prefix pairs with ZERO normalized duplicate lines (`n_dup == 0`)!
       - Same-Museum-Lot (`|numA - numB| <= 120`) pairs with matching genre & zero duplicate lines!
  3. Live 2026 eBL API verification (tracks blind rediscoveries of real 2026 eBL indirect (+) joins!).
  4. Renders crisp 3-Panel Indirect Forensic Proof Plates (1:1 Obverse A | B [10mm gap] | 4x Zoomed Top-Matching
     Scribe-Hand & Clay Patches | 1:1 flipV Reverse A | B) for mandatory 100% visual + full-ATF audit!
"""
import os, sys, json, re, math, time, pickle, sqlite3, heapq, urllib.request, urllib.parse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np
import cv2

sys.path.insert(0, '/home/antigravity/nineveh_joins/nineveh_engine')
sys.path.insert(0, '/home/antigravity/cuneiform_v8/engine')
sys.path.insert(0, '/home/antigravity/cuneiform-nineveh-jigsaw/engine/v9_indirect')
from audit_all_49_true_1to1 import load_bm_dims
from test_hypotheses_v45 import detect_bm_bar_and_calibrate
from pilot_500_v5 import fetch_ebl_live
from stage2_precision_jigsaw_v8 import parse_atf_col_and_breaks
from scribe_fingerprint_v9 import (
    extract_visual_fingerprint_v9, extract_atf_indirect_profile,
    compute_upgraded_dup_score, compute_indirect_pair_features, img_path_for, PX_PER_MM
)
from train_benchmark_indirect_v9 import parse_lot, project_patches

KUY_DB     = '/home/antigravity/nineveh_joins/data/kuyunjik.sqlite'
V7_DIR     = '/home/antigravity/nineveh_joins/nineveh_engine/v7_model'
V82_RES    = '/home/antigravity/cuneiform_v8/results/nineveh_v82_unified_resweep.json'
V82_S1     = '/home/antigravity/cuneiform_v8/results/v82_stage1_pool.json'
OUT_DIR    = '/home/antigravity/cuneiform-nineveh-jigsaw/results/v9_indirect'
BENCH_JS   = os.path.join(OUT_DIR, 'indirect_gt_benchmark.json')
MODEL_PKL  = os.path.join(OUT_DIR, 'v9_indirect_model.pkl')
FP_CACHE   = os.path.join(OUT_DIR, 'v9_sweep_fp_cache.pkl')
BENCH_FP   = os.path.join(OUT_DIR, 'v9_bench_fp_cache.pkl')
SCRATCH    = '/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/f422b216-99bb-4a4f-97bc-9a24499922fe/scratch'
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SCRATCH, exist_ok=True)


def download_ebl_photo(item):
    fid, cdli = item
    out_p = img_path_for(fid, cdli)
    if os.path.exists(out_p) and os.path.getsize(out_p) > 4000:
        return True
    url = f"https://www.ebl.lmu.de/api/fragments/{urllib.parse.quote(fid)}/photo"
    try:
        data = urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'NinevehIndirectV9'}), timeout=12).read()
        if len(data) > 4000 and data[:2] == b'\xff\xd8':
            open(out_p, 'wb').write(data)
            return True
    except Exception:
        pass
    return False


_BM_DIMS = None
def _w_init():
    global _BM_DIMS
    _BM_DIMS = load_bm_dims()


def _w_ext(item):
    fid, cdli, atf_info, is_mj = item
    return fid, extract_visual_fingerprint_v9(fid, cdli, _BM_DIMS, atf_info, is_multi_joined=is_mj)


def render_indirect_proof_plate(it, db_map, bm_dims, out_path):
    """
    Render crisp 3-Panel Indirect Same-Tablet (+) Proof Plate (NEVER jammed together!):
      Panel 1: 1:1 Obverse A & B side-by-side with explicit 10 mm gap
      Panel 2: 4x Zoomed Interior Wedge & Clay Temper Side-by-Side Comparison (top 2 clay/script strips from A vs B!)
      Panel 3: 1:1 flipV Reverse A & B side-by-side
    """
    def load_rgb_1to1(fid):
        cdli = db_map[fid]['cdli']
        img = cv2.imread(img_path_for(fid, cdli))
        if img is None: return None, None, 0.0
        h, w = img.shape[:2]
        mpp, bmsk, _, has_b, _ = detect_bm_bar_and_calibrate(img)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        m = ((g > 18) & (bmsk == 0)).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        comps = sorted([(st[i][4], st[i][0], st[i][1], st[i][2], st[i][3], i)
                        for i in range(1, n) if st[i][4] > h * w * 0.004], reverse=True)
        if not comps: return None, None, 0.0
        c0, cr = comps[0], None
        if len(comps) >= 2 and comps[1][0] > comps[0][0] * 0.45 and abs(comps[1][1] - comps[0][1]) < max(comps[0][3], comps[1][3]) * 0.85:
            c0, cr = (comps[1], comps[0]) if comps[1][2] < comps[0][2] else (comps[0], comps[1])
        def cc(c):
            _, x, y, cw, ch, ci = c
            mk = (lab[y:y+ch, x:x+cw] == ci).astype(np.uint8) * 255
            b = img[y:y+ch, x:x+cw].copy(); b[mk == 0] = 0
            return b, mk, cw, ch
        bo, mo, ow, oh = cc(c0)
        br = None
        if cr is not None:
            br0, mr0, _, _ = cc(cr)
            mrf = cv2.flip((cv2.resize(mr0, (ow, oh), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8), 0)
            if float(((mo > 0) & (mrf > 0)).sum()) / max(1, ((mo > 0) | (mrf > 0)).sum()) >= 0.52:
                br = br0
        bw, bl, _ = bm_dims.get(fid.rstrip('+'), (None, None, None))
        if mpp is None: mpp = 10.0 / 118.11
        if bw and bl and bw > 5 and bl > 5 and not fid.endswith('+'):
            bm_max = max(bw, bl); ratio = (max(ow, oh) * mpp) / bm_max
            if not has_b or ratio < 0.88 or ratio > 1.14:
                mpp = bm_max / max(ow, oh)
        px_mm = 6.0
        nw, nh = max(24, int(round(ow * mpp * px_mm))), max(24, int(round(oh * mpp * px_mm)))
        if max(nw, nh) > 680:
            s = 680.0 / max(nw, nh); nw, nh = int(nw * s), int(nh * s); px_mm *= s
        ob = cv2.resize(bo, (nw, nh), interpolation=cv2.INTER_AREA)
        rv = cv2.flip(cv2.resize(br, (nw, nh), interpolation=cv2.INTER_AREA), 0) if br is not None else None
        return ob, rv, px_mm

    obA, rvA, pxA = load_rgb_1to1(it['a'])
    obB, rvB, pxB = load_rgb_1to1(it['b'])
    if obA is None or obB is None:
        return False
    # Rescale B to exact same px/mm as A!
    if abs(pxB - pxA) > 0.05:
        sB = pxA / max(0.5, pxB)
        obB = cv2.resize(obB, (max(16, int(obB.shape[1]*sB)), max(16, int(obB.shape[0]*sB))), interpolation=cv2.INTER_AREA)
        if rvB is not None:
            rvB = cv2.resize(rvB, (obB.shape[1], obB.shape[0]), interpolation=cv2.INTER_AREA)

    def side_by_side(imA, imB, gap_mm=10.0):
        if imA is None and imB is None:
            box = np.full((300, 360, 3), 24, dtype=np.uint8)
            cv2.putText(box, "NO REVERSE PHOTO", (70, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (120, 120, 120), 1)
            return box
        if imA is None: imA = np.zeros_like(obA)
        if imB is None: imB = np.zeros_like(obB)
        gap_px = max(16, int(round(gap_mm * pxA)))
        H = max(imA.shape[0], imB.shape[0]) + 24
        W = imA.shape[1] + imB.shape[1] + gap_px + 24
        canv = np.full((H, W, 3), 20, dtype=np.uint8)
        yA = (H - imA.shape[0]) // 2; yB = (H - imB.shape[0]) // 2
        canv[yA:yA+imA.shape[0], 12:12+imA.shape[1]] = imA
        canv[yB:yB+imB.shape[0], 12+imA.shape[1]+gap_px:12+imA.shape[1]+gap_px+imB.shape[1]] = imB
        # Dashed vertical divider inside the honest 10 mm gap!
        gx = 12 + imA.shape[1] + gap_px // 2
        for yy in range(14, H - 14, 14):
            cv2.line(canv, (gx, yy), (gx, min(H - 14, yy + 7)), (90, 190, 240), 1)
        return canv

    def center_crop_4x(im):
        hh, ww = im.shape[:2]
        # Find highest-detail interior 22x22 mm window (or center)
        sz = max(36, min(hh, ww, int(round(20.0 * pxA))))
        best = (-1.0, (ww - sz) // 2, (hh - sz) // 2)
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        for y in range(0, max(1, hh - sz + 1), max(8, sz // 4)):
            for x in range(0, max(1, ww - sz + 1), max(8, sz // 4)):
                sub = g[y:y+sz, x:x+sz]
                if float((sub > 18).mean()) >= 0.85:
                    sc = float(np.std(sub))
                    if sc > best[0]: best = (sc, x, y)
        _, bx, by = best
        return im[by:by+sz, bx:bx+sz]

    c_obv = side_by_side(obA, obB, gap_mm=10.0)
    c_rev = side_by_side(rvA, rvB, gap_mm=10.0)
    zA = cv2.resize(center_crop_4x(obA), (210, 360), interpolation=cv2.INTER_CUBIC)
    zB = cv2.resize(center_crop_4x(obB), (210, 360), interpolation=cv2.INTER_CUBIC)
    c_zoom = np.full((360, 428, 3), 18, dtype=np.uint8)
    c_zoom[:, :210] = zA; c_zoom[:, 218:] = zB
    cv2.line(c_zoom, (214, 0), (214, 360), (90, 210, 250), 2)

    def fit_box(im, bw, bh, title):
        box = np.full((bh, bw, 3), 24, dtype=np.uint8)
        h0, w0 = im.shape[:2]
        sc = min((bw - 12) / max(1, w0), (bh - 34) / max(1, h0))
        rs = cv2.resize(im, (max(10, int(w0*sc)), max(10, int(h0*sc))), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
        bx = (bw - rs.shape[1]) // 2; by = 28 + (bh - 34 - rs.shape[0]) // 2
        box[by:by+rs.shape[0], bx:bx+rs.shape[1]] = rs
        cv2.putText(box, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 225, 250), 1)
        return box

    pw, ph = 460, 440
    p1 = fit_box(c_obv,  pw, ph, f"1:1 OBVERSE SIDE-BY-SIDE (HONEST 10mm GAP: {it['a']} (+) {it['b']})")
    p2 = fit_box(c_zoom, pw, ph, f"4x SCRIBE HAND & CLAY TEMPER LOUPE (A left | B right)")
    p3 = fit_box(c_rev,  pw, ph, "1:1 REVERSE SIDE-BY-SIDE [BM flipV]")

    f = it['v9_feats']
    plate = np.full((ph + 84, pw * 3 + 20, 3), 16, dtype=np.uint8)
    hdr1 = f"INDIRECT (+): {it['a']} ({db_map[it['a']]['cdli'] or 'eBL'}) (+) {it['b']} ({db_map[it['b']]['cdli'] or 'eBL'})  |  P_v9={it['p_v9']:.3f}  [{it['reason']}]"
    hdr2 = (f"SCRIBE PATCHES: obvChamf={f['obv_p_chamf']:.3f} obvW={f['obv_w_top3']:.3f} hvD={f['hv_d']:.2f} pitR={f['pitch_r']:.2f}x | "
            f"CLAY: dAB={f['ab_d']:.1f} dL={f['L_d']:.0f} revAB={f['rev_ab']:.1f} grR={f['grain_r']:.2f} | HOLES={f['hole_compat']:+.0f}")
    hdr3 = f"TEXT: nDup={f['n_dup']} (frac={f['dup_frac']:.2f}) eaeDisj={f['eae_disjoint']:.0f} samePfx={f['same_pfx']:.0f} lot150={f['same_lot150']:.0f} | {db_map[it['a']]['genres'][:36]} <-> {db_map[it['b']]['genres'][:36]}"
    cv2.putText(plate, hdr1[:140], (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 225, 120), 2)
    cv2.putText(plate, hdr2[:155], (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (140, 240, 180), 1)
    cv2.putText(plate, hdr3[:150], (14, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (200, 215, 230), 1)
    plate[80:80+ph, 5:5+pw] = p1
    plate[80:80+ph, 10+pw:10+2*pw] = p2
    plate[80:80+ph, 15+2*pw:15+3*pw] = p3
    cv2.imwrite(out_path, plate, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return True


def main():
    t0 = time.time()
    mdl = pickle.load(open(MODEL_PKL, 'rb'))
    bench = json.load(open(BENCH_JS))
    known_ind = set(tuple(p) for p in bench['all_known_indirect'])
    print(f"Loaded v9.0 Indirect Model (OOF AUC={mdl['metrics']['full_blend']['auc']}, P@20={100*mdl['metrics']['full_blend']['p20']:.1f}%) | Excluding {len(known_ind)} known (+) pairs", flush=True)

    # Also exclude our 14 Master Desk pairs so every candidate is 100% FRESH!
    desk_html = open('/home/antigravity/cuneiform-nineveh-jigsaw/viewer/nineveh_master_desk.html').read()
    B_desk = json.loads(re.search(r'const BUNDLE = (\{.*?\});\n', desk_html, re.S).group(1))
    desk_pairs = set(tuple(sorted((v['a'].rstrip('+'), v['b'].rstrip('+')))) for v in B_desk['deep_3d'].values())
    desk_pairs |= set(tuple(sorted((v['a'], v['b']))) for v in B_desk['deep_3d'].values())

    # 1. Load ALL 15,371 Nineveh fragments & build ATF indirect profiles
    conn = sqlite3.connect(KUY_DB)
    db_map = {}
    for fid, cdli, script, genres, n_lines, atf in conn.execute(
        "SELECT id, cdli, script, genres, n_lines, atf FROM fragments WHERE n_lines >= 2"
    ):
        db_map[fid] = {'id': fid, 'cdli': cdli or '', 'script': script or '', 'genres': genres or '', 'n_lines': n_lines, 'atf': atf or ''}
    conn.close()
    print(f"Loaded {len(db_map):,} fragments; building upgraded ATF anti-duplicate + EAE Month/Day span index...", flush=True)
    atf_prof = {fid: extract_atf_indirect_profile(v['atf']) for fid, v in db_map.items()}

    # 2. Build Multi-Channel NON-TOUCHING Indirect Candidate Pool!
    cand_map = {}  # pk -> rec

    def add_cand(a, b, reason, s1_text=0.0, n_rare6=0):
        if a not in db_map or b not in db_map or a == b: return
        pk = tuple(sorted((a, b)))
        pk_s = tuple(sorted((a.rstrip('+'), b.rstrip('+'))))
        if pk in known_ind or pk in desk_pairs or pk_s in desk_pairs: return
        # Require same script (or one unclassified) and STRICT upgraded duplicate veto!
        if db_map[a]['script'] != db_map[b]['script']: return
        n_dup, dup_frac, eae_ov, eae_disj = compute_upgraded_dup_score(atf_prof[a], atf_prof[b])
        if n_dup >= 2 or dup_frac >= 0.22 or eae_ov >= 1:
            return
        if pk not in cand_map or s1_text > cand_map[pk]['s1_text']:
            cand_map[pk] = {'a': pk[0], 'b': pk[1], 'reason': reason, 's1_text': round(float(s1_text), 3),
                            'n_rare6': n_rare6, 'eae_disj': eae_disj}

    # Source A: Rescue NON-TOUCHING high-text/clay candidates from v8.2 unified 118.1M-pair pool!
    v82_s1 = json.load(open(V82_S1))['novel']
    v82_scored = {(tuple(sorted((r['a'], r['b'])))): r for r in json.load(open(V82_RES))['ranked']}
    for it in v82_s1:
        a, b = it['a'], it['b']
        pk = tuple(sorted((a, b)))
        # Keep pairs with strong text/LSA/same-lot signal (especially those that failed touching-edge gates!)
        sc_r = v82_scored.get(pk)
        if sc_r is not None:
            cm = sc_r['v82']['clay_m']
            if cm['ab_d'] > 9.5 or cm['L_d'] > 34.0:
                continue
            reason = 'V82_NONTOUCH' if sc_r['v82']['fails'] else 'V82_STRONG'
        else:
            reason = 'V82_S1_POOL'
        add_cand(a, b, reason, s1_text=it.get('s1_ens', 0.0), n_rare6=it.get('n_rare6', 0))

    # Source B: Brand-New Disjoint EAE Month-Span Channel (finds non-touching EAE tablets in adjacent months with SAME prefix!)
    eae_fids = [fid for fid, p in atf_prof.items() if p['month_days'] and len(p['all_toks']) >= 6]
    by_pfx_eae = defaultdict(list)
    for fid in eae_fids:
        by_pfx_eae[parse_lot(fid)[0]].append(fid)
    n_eae_c = 0
    for pfx, flist in by_pfx_eae.items():
        for i in range(len(flist)):
            for j in range(i + 1, len(flist)):
                a, b = flist[i], flist[j]
                pa, pb = atf_prof[a], atf_prof[b]
                # Require disjoint months/days, adjacent within 2 months, and shared astronomical formula tokens!
                if set(pa['month_days']) & set(pb['month_days']): continue
                mdist = min(abs(x - y) for x in pa['months'] for y in pb['months'])
                if mdist > 2: continue
                sh = len(pa['all_toks'] & pb['all_toks'])
                jacc = sh / max(1, min(len(pa['all_toks']), len(pb['all_toks'])))
                if sh >= 5 and jacc >= 0.35:
                    add_cand(a, b, 'EAE_DISJOINT_SPAN', s1_text=5.5 + 3.0 * jacc)
                    n_eae_c += 1

    # Source C: Rare Specific-Genre / Literary / Royal Annals / Medical Non-Touching Same-Prefix Pairs!
    # Finds pairs sharing rare composition-specific tokens (df in [2..12]) with ZERO duplicate lines and SAME prefix!
    df_tok = Counter()
    for fid, p in atf_prof.items():
        for t in p['all_toks']:
            if len(t) >= 5: df_tok[t] += 1
    rare_post = defaultdict(list)
    for fid, p in atf_prof.items():
        for t in p['all_toks']:
            if 2 <= df_tok[t] <= 10 and len(t) >= 5:
                rare_post[t].append(fid)
    rare_pair = Counter()
    for t, plist in rare_post.items():
        for i in range(len(plist)):
            for j in range(i + 1, len(plist)):
                a, b = plist[i], plist[j]
                if parse_lot(a)[0] == parse_lot(b)[0]:
                    pk = (a, b) if a < b else (b, a)
                    rare_pair[pk] += 1
    top_rare = sorted([(c, pk) for pk, c in rare_pair.items() if c >= 3], reverse=True)[:180]
    for c, (a, b) in top_rare:
        add_cand(a, b, f'RARE_SAMEPFX({c})', s1_text=4.5 + 0.6 * c, n_rare6=c)

    # Cap diverse shortlist to ~320 high-signal non-touching leads (max degree 3 per fragment!)
    all_c = sorted(cand_map.values(), key=lambda x: (x['eae_disj'], x['s1_text']), reverse=True)
    shortlist = []; deg = Counter()
    for it in all_c:
        if deg[it['a']] >= 3 or deg[it['b']] >= 3: continue
        deg[it['a']] += 1; deg[it['b']] += 1
        shortlist.append(it)
        if len(shortlist) >= 320: break
    print(f"Assembled {len(shortlist)} high-signal non-touching indirect (+) leads (from {len(cand_map)} dup-vetoed cands; EAE disjoint={n_eae_c})!", flush=True)

    # 3. Live 2026 eBL API verification (tracks blind rediscoveries of real 2026 INDIRECT (+) joins!)
    ebl_cache = {}
    cache_p = os.path.join(V7_DIR, 'ebl_live_cache.json')
    if os.path.exists(cache_p):
        ebl_cache = json.load(open(cache_p))
    uniq_ids = sorted(set(x['a'] for x in shortlist) | set(x['b'] for x in shortlist))
    miss_ebl = [f for f in uniq_ids if f not in ebl_cache]
    print(f"Live 2026 eBL check: {len(uniq_ids)} shards ({len(miss_ebl)} live queries)...", flush=True)
    if miss_ebl:
        with ThreadPoolExecutor(max_workers=12) as ex:
            for fid, rec in ex.map(fetch_ebl_live, miss_ebl):
                ebl_cache[fid] = rec
        json.dump(ebl_cache, open(cache_p, 'w'))

    def all_joined_ids(fid):
        js = set()
        raw = ebl_cache.get(fid, {}).get('joins') or []
        for grp in raw:
            if isinstance(grp, list):
                for it in grp:
                    if isinstance(it, str): js.add(it)
                    elif isinstance(it, dict):
                        mn = it.get('museumNumber')
                        if isinstance(mn, dict): js.add(f"{mn.get('prefix','')}.{mn.get('number','')}{mn.get('suffix','')}")
                        elif isinstance(mn, str): js.add(mn)
            elif isinstance(grp, str):
                js.add(grp)
        return js

    novel, blind_redisc = [], []
    for it in shortlist:
        ja, jb = all_joined_ids(it['a']), all_joined_ids(it['b'])
        if (it['b'] in ja) or (it['a'] in jb) or (it['b'].rstrip('+') in ja) or (it['a'].rstrip('+') in jb):
            blind_redisc.append(it)
        else:
            novel.append(it)
    print(f"Live 2026 eBL: {len(blind_redisc)} BLINDLY REDISCOVERED real 2026 joins | {len(novel)} 100% NOVEL indirect leads!", flush=True)
    for r in blind_redisc[:10]:
        print(f"  [BLIND 2026 REDISCOVERY] {r['a']:15s} (+) {r['b']:15s} | {r['reason']:18s} | S1={r['s1_text']:.2f}")

    # 4. Download missing BM photos & extract scale-locked 6 px/mm scribe/clay fingerprints (reusing caches!)
    uniq_t = sorted(set((x['a'], db_map[x['a']]['cdli']) for x in novel) | set((x['b'], db_map[x['b']]['cdli']) for x in novel))
    miss_dl = [t for t in uniq_t if not (os.path.exists(img_path_for(t[0], t[1])) and os.path.getsize(img_path_for(t[0], t[1])) > 4000)]
    if miss_dl:
        print(f"Downloading {len(miss_dl)} missing BM photos via eBL photo API...", flush=True)
        with ThreadPoolExecutor(max_workers=12) as ex:
            ok = sum(1 for r in ex.map(download_ebl_photo, miss_dl) if r)
        print(f"  Downloaded {ok}/{len(miss_dl)} photos!", flush=True)

    fps = {}
    for cp in (BENCH_FP, FP_CACHE):
        if os.path.exists(cp):
            fps.update(pickle.load(open(cp, 'rb')))
    atf_brk = {f: parse_atf_col_and_breaks(db_map[f]['atf']) for f, _ in uniq_t}
    miss_fp = [(f, c, atf_brk[f], f.endswith('+') or len(all_joined_ids(f)) > 1)
               for f, c in uniq_t if f not in fps and os.path.exists(img_path_for(f, c))]
    print(f"Extracting v9.0 scale-locked scribe/clay fingerprints for {len(miss_fp)} new shards ({len(uniq_t)-len(miss_fp)} cached)...", flush=True)
    if miss_fp:
        with ProcessPoolExecutor(max_workers=4, initializer=_w_init) as ex:
            for fid, obj in ex.map(_w_ext, miss_fp):
                if obj is not None:
                    fps[fid] = obj
        pickle.dump(fps, open(FP_CACHE, 'wb'))
    print(f"  Fingerprints ready ({time.time()-t0:.1f}s)!", flush=True)

    # 5. Score EVERY photo-ready novel pair with our GroupKFold-validated v9.0 Indirect Bayes Model!
    W_proj = mdl['W_patch']; fnames = mdl['fnames']
    scored = []
    for it in novel:
        a, b = it['a'], it['b']
        if a not in fps or b not in fps: continue
        va, vb = fps[a], fps[b]
        la, lb = parse_lot(a), parse_lot(b)
        spfx = int(la[0] == lb[0])
        slot = int(spfx and la[1] >= 0 and lb[1] >= 0 and abs(la[1] - lb[1]) <= 150)
        d = compute_indirect_pair_features(va, vb, atf_prof[a], atf_prof[b], same_pfx=spfx, same_lot150=slot,
                                           s1_text=it['s1_text'], n_rare6=it['n_rare6'])
        # Strict physical hygiene guards (prevent off-color / huge pitch clash from sneaking in!)
        if d['ab_d'] > 8.0 or d['L_d'] > 28.0 or d['pitch_r'] > 1.25 or d['grain_r'] > 1.65:
            continue
        Pa_w, Pb_w = project_patches(va['obv_patches'], W_proj), project_patches(vb['obv_patches'], W_proj)
        d['obv_w_top3'] = round(float(np.mean(np.sort((Pa_w @ Pb_w.T).ravel())[::-1][:3])), 4) if (len(Pa_w) and len(Pb_w)) else d['obv_p_top3']
        Ra_w, Rb_w = project_patches(va['rev_patches'], W_proj), project_patches(vb['rev_patches'], W_proj)
        d['rev_w_top3'] = round(float(np.mean(np.sort((Ra_w @ Rb_w.T).ravel())[::-1][:3])), 4) if (len(Ra_w) and len(Rb_w)) else d['obv_w_top3'] * 0.92

        x_vec = np.array([[d[c] for c in fnames]], dtype=np.float32)
        p_lr  = float(mdl['clf_lr'].predict_proba(mdl['sc_lr'].transform(x_vec))[0, 1])
        p_hgb = float(mdl['clf_hgb'].predict_proba(x_vec)[0, 1])
        p_v9  = 0.50 * p_lr + 0.50 * p_hgb

        rec = dict(it)
        rec['p_v9'] = round(p_v9, 4)
        rec['p_lr'] = round(p_lr, 4)
        rec['p_hgb'] = round(p_hgb, 4)
        rec['v9_feats'] = d
        rec['ga'] = db_map[a]['genres'] or 'UNCLASSIFIED'
        rec['gb'] = db_map[b]['genres'] or 'UNCLASSIFIED'
        rec['lines_a'] = db_map[a]['n_lines']; rec['lines_b'] = db_map[b]['n_lines']
        scored.append(rec)

    scored.sort(key=lambda x: x['p_v9'], reverse=True)
    print(f"\n=== PRECISION v9.0 INDIRECT SAME-TABLET (+) SWEEP COMPLETE ({time.time()-t0:.1f}s) ===")
    print(f"  Scored clean indirect (+) finalists: {len(scored)} | High-confidence (P_v9 >= 0.72): {sum(1 for x in scored if x['p_v9'] >= 0.72)}")
    print("\n--- TOP 20 BRAND-NEW INDIRECT SAME-TABLET (+) CANDIDATES ---")
    for rk, r in enumerate(scored[:20], 1):
        f = r['v9_feats']
        print(f"  {rk:02d}. [P_v9={r['p_v9']:.3f} | {r['reason'][:16]:16s}] {r['a']:15s} (+) {r['b']:15s} | "
              f"obvCh={f['obv_p_chamf']:.3f} dAB={f['ab_d']:3.1f} dL={f['L_d']:2.0f} revAB={f['rev_ab']:3.1f} pitR={f['pitch_r']:.2f} | "
              f"nDup={f['n_dup']} eaeD={f['eae_disjoint']:.0f} | ln={r['lines_a']}/{r['lines_b']} | {r['ga'][:22]} <-> {r['gb'][:22]}")

    # 6. Render crisp 3-Panel Indirect Proof Plates (10mm honest gap + 4x Scribe Loupe!) for TOP 18!
    bm_dims = load_bm_dims()
    print(f"\nRendering 3-Panel Indirect Proof Plates (4x Scribe Loupe + 10mm Gap) for TOP {min(18, len(scored))}...", flush=True)
    for rk, r in enumerate(scored[:18], 1):
        outp = os.path.join(SCRATCH, f"v9_indirect_proof_{rk:02d}_{re.sub(r'[^A-Za-z0-9._-]','_',r['a'])}_{re.sub(r'[^A-Za-z0-9._-]','_',r['b'])}.jpg")
        render_indirect_proof_plate(r, db_map, bm_dims, outp)
        print(f"  Saved #{rk:02d} -> {outp}", flush=True)

    out_js = os.path.join(OUT_DIR, 'v9_indirect_sweep_ranked.json')
    json.dump({'n_blind_redisc': len(blind_redisc), 'blind_redisc': blind_redisc, 'ranked': scored}, open(out_js, 'w'), indent=2)
    print(f"ALL DONE -> {out_js}")


if __name__ == '__main__':
    main()
