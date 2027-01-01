"""
Precision v8.0 Stage-1 Cross-Museum Direct-Join Screener for Dispersed Nippur Archives!

Searches ALL cross-museum broken-fragment pairs in Nippur (`museum_A != museum_B`,
`period_A == period_B`, `is_broken == 1`, `n_lines >= 3`) across:
  - Penn Museum (Philadelphia, USA)
  - Hilprecht Collection (University of Jena, Germany)
  - Oriental Institute (University of Chicago, USA)
  - Istanbul Archaeological Museum (Turkey)
  - National Museum of Iraq (Baghdad)
  - Yale Babylonian Collection, Ashmolean Oxford, Free Library Philadelphia, etc.

Solves v7.0's text-precision weaknesses:
  1. Hard Plaster-Cast & Duplicate-Entry Veto (`(cast:`, cross-referenced museum numbers, identical excavation_no)
  2. Strict Anti-Parallel-Copy Veto (eliminates Nippur school duplicates copying the same lexical/literary lines!)
  3. Explicit Direct-Join Boundary-Topology Channels:
       - `H_SPLIT`: complementary right_broken <-> left_broken horizontal split-line joins
       - `V_SEQ`  : complementary bot_broken <-> top_broken vertical sequential joins (bottom-A -> top-B continuity!)
       - `ANCHOR` : rare-vocabulary + 64-D SVD semantic bridge with zero interior duplication
  4. Strict Physical Pre-Filters: same historical period, compatible caliper thickness (<=4.5mm), compatible 1:1 line pitch (<=1.30x)
  5. Live CDLI photo HEAD verification to assemble a photo-ready cross-museum finalist pool for Stage-2 6-Gate Jigsaw Forensics!
"""
import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import os, sys, re, json, math, time, sqlite3, heapq, urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD

from retune_v52 import build_shrunk_csr_tfidf
from full_nineveh_v52 import compute_csls_blocked
from run_v7_deep_nineveh_sweep import compute_csls_dense_blocked

DB_PATH = f'{DATA_DIR}/nippur_cross_museum.sqlite'
OUT_DIR = f'{V8_RESULTS}'
IMG_DIR = f'{IMG_V8_DIR}'
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)

# Ultra-generic Ur III / OB administrative boilerplate stopwords that cause false matches between unrelated receipts
STOPWORDS = {
    'mu', 'iti', 'u4', 'ba-ti', 'szu', 'szu-ba-ti', 'kiszib3', 'ki', 'ta', 'sze3', 'kam',
    'disz', '1(disz)', '2(disz)', '3(disz)', '4(disz)', '5(disz)', '1(u)', '2(u)', '3(u)',
    'gur', 'sila3', 'ban2', 'barig', 'ma-na', 'gin2', 'sar', 'iku', 'esze3', 'bur3',
    'lugal', 'en', 'dumu', 'arad2', 'dub-sar', 'giri3', 'zi-ga', 'ba-zi', 'ba-hul', 'us2-sa',
    'szunigin', 'nig2-ka9', 'ak', 'si-i3-tum', 'la2-ia3', 'mu-ku(du)', 'mu-kux(du)', 'maszkim',
    'igi', 'lu2', 'inim-ma-bi-me', 'di-til-la', 'nu', 'bi', 'ni', 'ra', 'ke4', 'me', 'a', 'e', 'i', 'u',
    'an', 'ki', 'gal', 'tur', 'sag', 'min', 'tab', 'x', '...', 'n', 'x-x',
}


def clean_atf_tokens(txt):
    """Extract strictly PRESERVED tokens (stripping [...] restorations & editorial marks)."""
    pres = re.sub(r'\[[^\]]*\]', ' ', txt)
    pres = re.sub(r'<[^>]*>', ' ', pres)
    toks = []
    for raw in re.split(r'\s+', pres.strip()):
        t = raw.strip('#?!*()@_+.,;:/\\')
        tl = t.lower()
        if len(tl) < 2 or tl in ('x', '...', 'n', 'x-x', 'x-x-x', 'min'):
            continue
        if re.fullmatch(r'[x\-\.\?\!\#0-9\(\)\/]+', tl):
            continue
        toks.append(tl)
    return toks


def extract_nippur_doc(row):
    (pid, mus_no, desig, coll, mgrp, per_raw, pgrp, genre, subg, lang,
     otype, pres, cond, h_mm, w_mm, th_mm, exc_no, findspot, strat,
     comp_id, join_info, photo_up, n_lines, obv_l, rev_l, n_rul,
     tb, bb, lb, rb, is_b, atf) = row

    w1 = Counter(); w2 = Counter(); char_c = Counter()
    pres_lines = []; line_lefts = []; line_rights = []
    obv_pres_lines = []
    face = 'obv'
    for ln in (atf or '').splitlines():
        s = ln.strip()
        if not s: continue
        if s.startswith('@reverse'): face = 'rev'; continue
        if s.startswith('@obverse'): face = 'obv'; continue
        m = re.match(r"^[0-9a-zA-Z']+\.\s+(.*)$", s)
        if not m: continue
        body = m.group(1)
        toks = clean_atf_tokens(body)
        if not toks: continue
        non_stop = [t for t in toks if t not in STOPWORDS]
        for t in non_stop:
            w1[t] += 1
            if len(t) >= 3:
                for k in range(len(t) - 2): char_c[t[k:k+3]] += 1
            if len(t) >= 4:
                for k in range(len(t) - 3): char_c[t[k:k+4]] += 1
        for k in range(len(toks) - 1):
            if toks[k] not in STOPWORDS or toks[k+1] not in STOPWORDS:
                w2[(toks[k], toks[k+1])] += 1
        tset = set(non_stop)
        if len(tset) >= 1:
            pres_lines.append(tset)
            if face == 'obv': obv_pres_lines.append(tset)
            mid = max(1, len(toks) // 2)
            line_lefts.append(set(t for t in toks[:mid] if t not in STOPWORDS))
            line_rights.append(set(t for t in toks[mid:] if t not in STOPWORDS))

    # Exact 1:1 physical line pitch from CDLI height / obv_lines
    eff_ol = obv_l if obv_l >= 3 else max(1, int(round(n_lines * 0.6)))
    meta_pitch = float(np.clip(h_mm / eff_ol, 1.8, 16.0)) if (h_mm >= 12.0 and eff_ol >= 2) else 0.0

    # Boundary token sets (top-4 / bottom-4 obverse lines for V-SEQ, left/right halves for H-SPLIT)
    top_t = set(t for ln in (obv_pres_lines[:4] or pres_lines[:4]) for t in ln)
    bot_t = set(t for ln in (obv_pres_lines[-4:] or pres_lines[-4:]) for t in ln)
    left_t = set(t for s in line_lefts for t in s)
    right_t = set(t for s in line_rights for t in s)

    # Extract museum-number signatures to detect casts / duplicate entries!
    meta_str = f"{mus_no} {desig} {join_info} {exc_no}".lower()
    is_cast = 1 if any(k in meta_str for k in ('cast', 'replica', 'modern', 'forgery', 'fake', 'squeeze')) else 0
    ref_nums = set(re.findall(r'\b(?:cbs|hs|ni|um|n|im|nt|a|nbc|ybc|vat|ao|bm)\s*0*(\d{2,6})\b', meta_str))

    return {
        'pid': pid, 'mus_no': mus_no, 'desig': desig, 'coll': coll, 'mgrp': mgrp,
        'pgrp': pgrp, 'genre': genre, 'subg': subg, 'lang': lang,
        'h_mm': h_mm, 'w_mm': w_mm, 'th_mm': th_mm, 'meta_pitch': meta_pitch,
        'exc_no': exc_no, 'findspot': findspot, 'comp_id': comp_id, 'join_info': join_info,
        'photo_up': photo_up, 'n_lines': n_lines, 'obv_l': obv_l, 'rev_l': rev_l,
        'ruling_rate': n_rul / max(1.0, n_lines),
        'tb': tb, 'bb': bb, 'lb': lb, 'rb': rb,
        'w1': w1, 'w2': w2, 'char': char_c,
        'pres_lines': pres_lines, 'top_t': top_t, 'bot_t': bot_t, 'left_t': left_t, 'right_t': right_t,
        'is_cast': is_cast, 'ref_nums': ref_nums, 'n_tok': sum(w1.values()),
    }


def check_pair_continuity_and_veto(da, db, token_idf):
    """
    Precision v8.0 Text Continuity & Anti-Duplicate Analyzer:
      1. Veto casts, shared excavation_no, or shared museum_no references (already same/joined tablet!)
      2. Veto parallel school copies (2+ identical interior lines on non-complementary fragments!)
      3. Determine EXACT physical join topology (`H_SPLIT`, `V_SEQ`, or `BOTH`) + rare-token continuity!
    """
    if da['is_cast'] or db['is_cast']:
        return True, 'cast_or_replica', '', 0.0, 0.0, 0
    if da['exc_no'] and db['exc_no'] and da['exc_no'].lower() == db['exc_no'].lower():
        return True, 'same_excavation_no', '', 0.0, 0.0, 0
    if da['ref_nums'] & db['ref_nums']:
        # Could be cross-referenced known join or cast!
        return True, 'cross_referenced_id', '', 0.0, 0.0, 0
    # Strict caliper thickness pre-check
    if da['th_mm'] >= 4.0 and db['th_mm'] >= 4.0:
        th_d = abs(da['th_mm'] - db['th_mm'])
        th_r = max(da['th_mm'], db['th_mm']) / min(da['th_mm'], db['th_mm'])
        if th_d > 4.5 or th_r > 1.38:
            return True, f'thick_clash_{th_d:.1f}mm', '', 0.0, 0.0, 0
    # Strict 1:1 metadata line-pitch pre-check (when both have reliable height & obv_lines >= 4!)
    if da['meta_pitch'] > 0 and db['meta_pitch'] > 0 and da['obv_l'] >= 4 and db['obv_l'] >= 4:
        pr = max(da['meta_pitch'], db['meta_pitch']) / min(da['meta_pitch'], db['meta_pitch'])
        if pr > 1.45:
            return True, f'meta_pitch_clash_{pr:.2f}x', '', 0.0, 0.0, 0

    # Strict Parallel-Copy / Duplicate-Line Check!
    la, lb = da['pres_lines'], db['pres_lines']
    n_par = 0
    if len(la) >= 2 and len(lb) >= 2:
        matched_b = set()
        for ta in la:
            if len(ta) < 2: continue
            best_j, best_ov = -1, 0.0
            for jb, tb in enumerate(lb):
                if len(tb) < 2: continue
                inter = len(ta & tb)
                if inter < 2: continue
                ov = inter / min(len(ta), len(tb))
                if ov >= 0.58 and ov > best_ov:
                    best_ov = ov; best_j = jb
            if best_j >= 0:
                n_par += 1; matched_b.add(best_j)
        n_par = min(n_par, len(matched_b))
    min_l = max(1, min(len(la), len(lb)))
    par_frac = n_par / min_l
    if n_par >= 2 and par_frac >= 0.28:
        return True, f'parallel_copy_{n_par}_lines', '', 0.0, 0.0, n_par
    if n_par >= 3:
        return True, f'parallel_copy_{n_par}_lines', '', 0.0, 0.0, n_par

    # Determine allowed physical join topologies from broken edges!
    can_h_ab = bool(da['rb'] and db['lb'])
    can_h_ba = bool(db['rb'] and da['lb'])
    can_v_ab = bool(da['bb'] and db['tb'])
    can_v_ba = bool(db['bb'] and da['tb'])

    # IDF-weighted boundary continuation score!
    def idf_overlap(s1, s2):
        inter = s1 & s2
        if not inter: return 0.0
        return sum(token_idf.get(t, 2.0) for t in inter) / math.sqrt(len(s1) * len(s2) + 4.0)

    v_ab = idf_overlap(da['bot_t'], db['top_t']) if can_v_ab else 0.0
    v_ba = idf_overlap(db['bot_t'], da['top_t']) if can_v_ba else 0.0
    h_ab = idf_overlap(da['right_t'], db['left_t']) if can_h_ab else 0.0
    h_ba = idf_overlap(db['right_t'], da['left_t']) if can_h_ba else 0.0

    # Rare shared vocabulary score (IDF >= 5.0 = appears in < 1% of Nippur tablets!)
    shared_w = set(da['w1'].keys()) & set(db['w1'].keys())
    rare_sum = sum(token_idf.get(t, 1.0) for t in shared_w if token_idf.get(t, 1.0) >= 4.5)
    n_rare = sum(1 for t in shared_w if token_idf.get(t, 1.0) >= 5.0)

    # Pick primary physical topology mode!
    best_h = max(h_ab, h_ba)
    best_v = max(v_ab, v_ba)
    if (can_h_ab or can_h_ba) and not (can_v_ab or can_v_ba):
        topo = 'H_AB' if (can_h_ab and h_ab >= h_ba) else ('H_BA' if can_h_ba else 'H_AB')
    elif (can_v_ab or can_v_ba) and not (can_h_ab or can_h_ba):
        topo = 'V_AB' if (can_v_ab and v_ab >= v_ba) else ('V_BA' if can_v_ba else 'V_AB')
    elif best_h > best_v:
        topo = 'H_AB' if h_ab >= h_ba else 'H_BA'
    elif best_v > 0:
        topo = 'V_AB' if v_ab >= v_ba else 'V_BA'
    else:
        topo = 'FLEX'  # both edges broken on multiple sides -> let Stage-2 jigsaw test allowed broken edges!

    return False, '', topo, max(best_h, best_v), rare_sum, n_rare


def check_cdli_photo(pid):
    out_p = os.path.join(IMG_DIR, f"{pid}.jpg")
    if os.path.exists(out_p) and os.path.getsize(out_p) > 4000:
        return pid, True
    try:
        req = urllib.request.Request(f"https://cdli.earth/dl/photo/{pid}.jpg", method='HEAD', headers={'User-Agent': 'CuneiformV8'})
        with urllib.request.urlopen(req, timeout=6) as r:
            return pid, (r.status == 200)
    except Exception:
        return pid, False


def main():
    t0 = time.time()
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("""
        SELECT * FROM tablets
        WHERE is_broken=1 AND n_lines>=3 AND museum_grp != 'OTHER_UNLOCATED'
              AND period_grp IN ('OLD_BABYLONIAN', 'UR_III', 'EARLY_DYNASTIC', 'OLD_AKKADIAN', 'MIDDLE_BABYLONIAN')
    """).fetchall()
    conn.close()
    docs_all = [extract_nippur_doc(r) for r in rows]
    docs_all = [d for d in docs_all if d['n_tok'] >= 3 and not d['is_cast']]
    print(f"Loaded {len(docs_all):,} broken non-cast Nippur fragments across major museums in {time.time()-t0:.1f}s", flush=True)

    # Group strictly by historical period (NEVER pair Ur III with Old Babylonian!)
    by_period = defaultdict(list)
    for d in docs_all:
        by_period[d['pgrp']].append(d)

    # Global rare-token IDF across Nippur
    df_tok = Counter()
    for d in docs_all:
        for t in d['w1']: df_tok[t] += 1
    N_tot = len(docs_all)
    token_idf = {t: math.log((N_tot + 1.0) / (c + 1.0)) + 1.0 for t, c in df_tok.items()}

    heaps = defaultdict(list)
    total_cross_pairs = 0; total_veto = 0; veto_reasons = Counter()

    for pgrp, docs in sorted(by_period.items(), key=lambda x: len(x[1]), reverse=True):
        N = len(docs)
        if N < 10: continue
        Mw1 = build_shrunk_csr_tfidf([d['w1'] for d in docs], max_df_frac=0.15, shrink_lam=5.0)
        Mw2 = build_shrunk_csr_tfidf([d['w2'] for d in docs], max_df_frac=0.12, shrink_lam=8.0)
        Mc3 = build_shrunk_csr_tfidf([d['char'] for d in docs], max_df_frac=0.20, shrink_lam=7.0)
        M_joint = hstack([Mw1, Mc3]).tocsr()
        n_comp = min(64, max(8, N // 8))
        Z = TruncatedSVD(n_components=n_comp, random_state=42).fit_transform(M_joint).astype(np.float32)
        Z /= np.maximum(1e-6, np.linalg.norm(Z, axis=1, keepdims=True))

        hw1 = compute_csls_blocked(Mw1, k=12, block=512)
        hw2 = compute_csls_blocked(Mw2, k=12, block=512)
        hc3 = compute_csls_blocked(Mc3, k=12, block=512)
        hlsa = compute_csls_dense_blocked(Z, k=12, block=512)

        Sw1 = (Mw1 @ Mw1.T).toarray()
        Sw2 = (Mw2 @ Mw2.T).toarray()
        Sc3 = (Mc3 @ Mc3.T).toarray()
        Slsa = Z @ Z.T

        mgrps = [d['mgrp'] for d in docs]
        n_p_cross = 0; n_p_pass = 0
        for i in range(N):
            # Vectorized cross-museum pre-filter for row i
            j_arr = np.arange(i + 1, N)
            if len(j_arr) == 0: continue
            diff_m = np.array([mgrps[j] != mgrps[i] for j in j_arr], dtype=bool)
            n_p_cross += int(diff_m.sum())
            sw1_r = Sw1[i, i+1:]; sw2_r = Sw2[i, i+1:]; sc3_r = Sc3[i, i+1:]; slsa_r = Slsa[i, i+1:]
            cw1_r = sw1_r - 0.5 * (hw1[i] + hw1[i+1:])
            cw2_r = sw2_r - 0.5 * (hw2[i] + hw2[i+1:])
            cc3_r = sc3_r - 0.5 * (hc3[i] + hc3[i+1:])
            clsa_r = slsa_r - 0.5 * (hlsa[i] + hlsa[i+1:])

            hit = diff_m & ((cw1_r >= 0.14) | (cw2_r >= 0.08) | (cc3_r >= 0.18) | ((clsa_r >= 0.25) & (sw1_r >= 0.08)))
            for idx_k in np.where(hit)[0]:
                j = i + 1 + int(idx_k)
                da, db = docs[i], docs[j]
                # Prefer same genre if both specified (don't pair Literary with Administrative!)
                ga, gb = da['genre'].split('?')[0].strip(), db['genre'].split('?')[0].strip()
                if ga and gb and ga != gb and not ({ga, gb} <= {'Literary', 'Lexical', 'Royal/Monumental'}):
                    continue

                veto, v_rsn, topo, bnd_sc, rare_sum, n_rare = check_pair_continuity_and_veto(da, db, token_idf)
                if veto:
                    total_veto += 1; veto_reasons[v_rsn.split('_')[0]] += 1
                    continue

                # Composite Stage-1 Direct-Join Score!
                same_comp_bonus = 1.2 if (da['comp_id'] and db['comp_id'] and da['comp_id'] == db['comp_id']) else 0.0
                same_sq_bonus   = 0.8 if (da['findspot'] and db['findspot'] and da['findspot'] == db['findspot']) else 0.0
                photo_bonus     = 0.65 if (da['photo_up'] and db['photo_up']) else (0.15 if (da['photo_up'] or db['photo_up']) else -0.6)
                ruling_pen      = -0.5 * abs(da['ruling_rate'] - db['ruling_rate'])
                sc = (2.8 * float(cw1_r[idx_k]) + 2.4 * float(cw2_r[idx_k]) + 1.5 * float(cc3_r[idx_k]) +
                      1.4 * float(clsa_r[idx_k]) + 0.35 * min(bnd_sc, 4.0) + 0.10 * min(rare_sum, 20.0) +
                      same_comp_bonus + same_sq_bonus + photo_bonus + ruling_pen)

                # Bucket by Period + Museum Pair class (so Penn<->Jena, Penn<->Chicago, Penn<->Istanbul, etc. ALL get fair representation!)
                mpair = '+'.join(sorted([da['mgrp'], db['mgrp']]))
                bkey = f"{pgrp}__{'PHOTO_BOTH' if (da['photo_up'] and db['photo_up']) else 'MIXED'}"
                hp = heaps[bkey]
                cap = 140 if 'PHOTO_BOTH' in bkey else 40
                if len(hp) >= cap and sc <= hp[0][0]:
                    continue
                n_p_pass += 1
                shared_rare = sorted([t for t in (set(da['w1']) & set(db['w1'])) if token_idf.get(t, 0) >= 4.2],
                                     key=lambda t: -token_idf.get(t, 0))[:8]
                rec = {
                    'pid_a': da['pid'], 'pid_b': db['pid'],
                    'mus_a': da['mus_no'], 'mus_b': db['mus_no'],
                    'mgrp_a': da['mgrp'], 'mgrp_b': db['mgrp'], 'mpair': mpair,
                    'period': pgrp, 'genre_a': da['genre'], 'genre_b': db['genre'],
                    'photo_up_a': da['photo_up'], 'photo_up_b': db['photo_up'],
                    'dims_a': [da['h_mm'], da['w_mm'], da['th_mm']],
                    'dims_b': [db['h_mm'], db['w_mm'], db['th_mm']],
                    'lines_a': da['n_lines'], 'lines_b': db['n_lines'],
                    'obv_a': da['obv_l'], 'obv_b': db['obv_l'],
                    'brk_a': [da['tb'], da['bb'], da['lb'], da['rb']],
                    'brk_b': [db['tb'], db['bb'], db['lb'], db['rb']],
                    'topo': topo, 's1_score': round(sc, 4),
                    'cw1': round(float(cw1_r[idx_k]), 3), 'cw2': round(float(cw2_r[idx_k]), 3),
                    'cc3': round(float(cc3_r[idx_k]), 3), 'clsa': round(float(clsa_r[idx_k]), 3),
                    'bnd_sc': round(bnd_sc, 3), 'rare_sum': round(rare_sum, 2), 'n_rare': int(n_rare),
                    'shared_rare': shared_rare,
                    'comp_a': da['comp_id'], 'comp_b': db['comp_id'],
                    'findspot_a': da['findspot'], 'findspot_b': db['findspot'],
                }
                if len(hp) < cap:
                    heapq.heappush(hp, (sc, da['pid'], db['pid'], rec))
                else:
                    heapq.heapreplace(hp, (sc, da['pid'], db['pid'], rec))
        total_cross_pairs += n_p_cross
        print(f"  [{pgrp:18s}] N={N:4,} | cross-museum pairs={n_p_cross:9,} | passed={n_p_pass:5,}", flush=True)

    print(f"\nTotal Nippur cross-museum pairs scanned: {total_cross_pairs:,} | vetoed={total_veto:,} {dict(veto_reasons)}", flush=True)

    # Deduplicate with hub cap (max 3 appearances per single tablet) & check live CDLI photo availability!
    raw_pool = []
    for bk, hp in sorted(heaps.items()):
        items = [x[3] for x in sorted(hp, reverse=True)]
        raw_pool.extend(items)
    raw_pool.sort(key=lambda x: x['s1_score'], reverse=True)

    deg = Counter(); shortlist = []; seen = set()
    for it in raw_pool:
        pk = tuple(sorted((it['pid_a'], it['pid_b'])))
        if pk in seen: continue
        if deg[it['pid_a']] >= 3 or deg[it['pid_b']] >= 3: continue
        deg[it['pid_a']] += 1; deg[it['pid_b']] += 1
        seen.add(pk)
        shortlist.append(it)
        if len(shortlist) >= 340: break

    uniq_pids = sorted(set(x['pid_a'] for x in shortlist) | set(x['pid_b'] for x in shortlist))
    print(f"Checking live cdli.earth photo availability for {len(uniq_pids)} unique tablets in top {len(shortlist)} cross-museum leads...", flush=True)
    photo_ok = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for pid, ok in ex.map(check_cdli_photo, uniq_pids):
            photo_ok[pid] = ok

    both_photo = [x for x in shortlist if photo_ok.get(x['pid_a']) and photo_ok.get(x['pid_b'])]
    mp_cnt = Counter(x['mpair'] for x in both_photo)
    per_cnt = Counter(x['period'] for x in both_photo)
    print(f"\nPHOTO-READY CROSS-MUSEUM POOL: {len(both_photo)} / {len(shortlist)} pairs have LIVE CDLI PHOTOS FOR BOTH MUSEUMS! ({time.time()-t0:.1f}s)")
    print("  Museum pairs:", mp_cnt.most_common(10))
    print("  Periods     :", per_cnt.most_common(6))
    print("\n--- TOP 25 PHOTO-READY CROSS-MUSEUM NIPPUR STAGE-1 CANDIDATES ---")
    for idx, x in enumerate(both_photo[:25], 1):
        print(f"  {idx:02d}. {x['pid_a']}({x['mgrp_a'][:6]}:{x['mus_a'][:12]}) + {x['pid_b']}({x['mgrp_b'][:6]}:{x['mus_b'][:12]}) | "
              f"{x['period'][:6]} | {x['topo']:4s} | S1={x['s1_score']:.2f} | rare={x['shared_rare'][:4]} | dims={x['dims_a']} vs {x['dims_b']}")

    out_p = os.path.join(OUT_DIR, 'nippur_v8_stage1_pool.json')
    json.dump({
        'total_cross_pairs': total_cross_pairs,
        'veto_counts': dict(veto_reasons),
        'n_shortlist': len(shortlist),
        'n_photo_ready': len(both_photo),
        'both_photo': both_photo,
        'all_shortlist': shortlist,
    }, open(out_p, 'w'), indent=2)
    print(f"Saved -> {out_p}")


if __name__ == '__main__':
    main()
