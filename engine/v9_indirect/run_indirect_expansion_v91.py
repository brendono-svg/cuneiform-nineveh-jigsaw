#!/usr/bin/env python3
"""
Precision v9.1 — Genre-Targeted Indirect Same-Tablet (+) Expansion Sweep.
Targets high-value non-touching Nineveh sub-corpora outside the v8.2 touching-edge pool:
  1. Literature / Epics / Lamentations (Balaĝ, Eršema, Gilgamesh, Enūma Eliš, Lugal-e, etc.)
  2. Royal Annals & Historical Inscriptions
  3. Medical / Therapeutics & Incantations / Magic
  4. Neo-Babylonian Named-Scribe Library Editions
Incorporates visual-audit lessons from v9.0:
  - Dot/space-normalized anti-duplicate veto + explicit eBL '//' parallel-note veto
  - Strict script match (NA<->NA, NB<->NB) + min 5 meaningful ATF lines per shard
  - Strict scribe/clay gates: pitch_r <= 1.16, ab_d <= 5.8, L_d <= 22, obv_p_chamf >= 0.960
"""
import os, re, sys, json, time, pickle, sqlite3
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np

sys.path.insert(0, '/home/antigravity/nineveh_joins/nineveh_engine')
sys.path.insert(0, '/home/antigravity/cuneiform_v8/engine')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from audit_all_49_true_1to1 import load_bm_dims
from pilot_500_v5 import fetch_ebl_live
from stage2_precision_jigsaw_v8 import parse_atf_col_and_breaks
from scribe_fingerprint_v9 import (
    extract_atf_indirect_profile, compute_upgraded_dup_score,
    compute_indirect_pair_features, img_path_for,
)
from run_indirect_sweep_v9 import (
    parse_lot, project_patches, _w_init, _w_ext, render_indirect_proof_plate,
    BENCH_FP, FP_CACHE,
)

DB_PATH    = '/home/antigravity/nineveh_joins/data/kuyunjik.sqlite'
EBL_JSON   = '/home/antigravity/nineveh_joins/data/ebl_fragments.json'
BENCH_JSON = '/home/antigravity/cuneiform-nineveh-jigsaw/results/v9_indirect/indirect_gt_benchmark.json'
MODEL_PKL  = '/home/antigravity/cuneiform-nineveh-jigsaw/results/v9_indirect/v9_indirect_model.pkl'
V90_JSON   = '/home/antigravity/cuneiform-nineveh-jigsaw/results/v9_indirect/v9_indirect_sweep_ranked.json'
OUT_JSON   = '/home/antigravity/cuneiform-nineveh-jigsaw/results/v9_indirect/v91_expansion_ranked.json'
EBL_CACHE  = '/home/antigravity/cuneiform-nineveh-jigsaw/results/v9_indirect/ebl_live_cache_v9.json'
SCRATCH    = '/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/f422b216-99bb-4a4f-97bc-9a24499922fe/scratch'

def dot_norm_lines(atf):
    """Normalize dots, dashes, brackets, damage marks, and spaces so 'TUG₂ BI' == 'TUG₂.BI'."""
    out = []
    for ln in (atf or '').splitlines():
        s = ln.strip()
        if not s or s[0] in '&@#>$': continue
        s = re.sub(r"^\d+['′]?\.\s*", '', s)
        s = re.sub(r'^%[a-z]+\s+', '', s)
        s = re.sub(r'\(\$___\$\)\s*', '', s)
        s = re.sub(r'[\[\]<>!?#*°\\]', '', s)
        s = re.sub(r'[\.\-\s_]+', ' ', s).strip().lower()
        toks = [t for t in s.split() if t not in ('x', 'min', 'diš', 'ina', 'ana', 'ša₂', 'u', 'ki') and len(t) >= 2]
        if len(toks) >= 2:
            out.append(frozenset(toks))
    return out

def strict_dot_dup_count(la, lb):
    if not la or not lb: return 0, 0.0
    hits = 0
    for sa in la:
        for sb in lb:
            inter = len(sa & sb)
            if inter >= 3 and inter / min(len(sa), len(sb)) >= 0.70:
                hits += 1
                break
    return hits, hits / max(1, min(len(la), len(lb)))

def extract_ebl_parallels(notes_text):
    out = set()
    if not notes_text: return out
    for m in re.finditer(r'//([^\n;]+)', notes_text):
        seg = m.group(1)
        for fm in re.finditer(r'\b(?:K|Sm|Rm|Rm-II|DT|BM|Bu|Th|Ki|\d{4},\d{4})\.[0-9A-Za-z\.]+', seg):
            out.add(fm.group(0).rstrip('.+'))
    return out

def main():
    t0 = time.time()
    mdl = pickle.load(open(MODEL_PKL, 'rb'))
    bench = json.load(open(BENCH_JSON))
    known_ind = set(tuple(sorted(p)) for p in bench.get('all_known_indirect', []))
    v90_prev = set(tuple(sorted((r['a'], r['b']))) for r in json.load(open(V90_JSON))['ranked'])
    # Exclude Master Desk 14 pairs
    desk_pairs = {
        ('K.18918+', 'K.8678+'), ('K.3903+', 'K.3912+'), ('1879,0708.246', 'Rm-II.597'),
        ('K.15968', 'K.4497'), ('DT.223', 'K.6459'), ('K.5302', 'K.7613'),
        ('K.19319', 'K.19347'), ('1883,0118.736', '1883,0118.810'), ('K.18679', 'K.18736'),
        ('1881,0204.201', 'BM.99101'), ('K.17588', 'K.19651'), ('K.4827', 'K.5036+'),
        ('K.17127', 'K.19427'), ('K.11957', 'K.16457'),
    }
    desk_pairs = {tuple(sorted((a.rstrip('+'), b.rstrip('+')))) for a, b in desk_pairs}

    ebl_raw = json.load(open(EBL_JSON))
    ebl_par, ebl_joins = {}, {}
    for x in ebl_raw:
        fid = x['_id']
        nt = (x.get('notes') or {}).get('text', '') if isinstance(x.get('notes'), dict) else str(x.get('notes') or '')
        ebl_par[fid] = extract_ebl_parallels(nt)
        jset = set()
        for grp in (x.get('joins') or []):
            for item in grp:
                mn = item.get('museumNumber')
                if isinstance(mn, dict):
                    jset.add(f"{mn.get('prefix','')}.{mn.get('number','')}" + (f".{mn.get('suffix','')}" if mn.get('suffix') else ""))
                elif isinstance(mn, str):
                    jset.add(mn)
        ebl_joins[fid] = jset

    conn = sqlite3.connect(DB_PATH)
    db_map = {}
    for fid, cdli, script, genres, n_lines, atf in conn.execute(
        "SELECT id, cdli, script, genres, n_lines, atf FROM fragments WHERE n_lines >= 5"
    ):
        p = img_path_for(fid, cdli or '')
        if not (os.path.exists(p) and os.path.getsize(p) > 4000):
            continue
        db_map[fid] = {'id': fid, 'cdli': cdli or '', 'script': script or '', 'genres': genres or '', 'n_lines': n_lines, 'atf': atf or ''}
    conn.close()
    print(f"Loaded {len(db_map):,} photo-ready fragments (n_lines >= 5)", flush=True)

    atf_prof = {fid: extract_atf_indirect_profile(v['atf']) for fid, v in db_map.items()}
    dn_lines = {fid: dot_norm_lines(v['atf']) for fid, v in db_map.items()}

    df_tok = Counter()
    for fid, p in atf_prof.items():
        for t in p['all_toks']:
            if len(t) >= 4: df_tok[t] += 1

    def get_buckets(fid):
        g = db_map[fid]['genres']
        sc = db_map[fid]['script']
        b = []
        if any(k in g for k in ('Literature', 'Lamentation', 'Epic', 'Myth', 'Hymn', 'Prayer', 'Wisdom')):
            b.append('LITERATURE')
        if any(k in g for k in ('Royal', 'Historical', 'Annals', 'Inscription', 'Chronicle')):
            b.append('ROYAL_HIST')
        if any(k in g for k in ('Medicine', 'Magic', 'Incantation', 'Ritual', 'Therapeutic', 'Anti-witchcraft')):
            b.append('MED_MAGIC')
        if 'Neo-Babylonian' in sc or 'Late Babylonian' in sc:
            b.append('NB_SCRIBE')
        return b

    by_bucket_tok = defaultdict(lambda: defaultdict(list))
    for fid, p in atf_prof.items():
        bks = get_buckets(fid)
        if not bks: continue
        for t in p['all_toks']:
            if 2 <= df_tok[t] <= 30 and len(t) >= 4:
                for bk in bks:
                    by_bucket_tok[bk][t].append(fid)

    pair_score = {}
    for bk, tmap in by_bucket_tok.items():
        pc = defaultdict(float)
        psh = Counter()
        for t, flist in tmap.items():
            if len(flist) > 30: continue
            w = 1.0 / np.log2(df_tok[t] + 1.5)
            for i in range(len(flist)):
                a = flist[i]
                for j in range(i + 1, len(flist)):
                    b = flist[j]
                    if db_map[a]['script'] != db_map[b]['script']: continue
                    pa, _ = parse_lot(a)
                    pb, _ = parse_lot(b)
                    if bk == 'MED_MAGIC' and pa != pb: continue
                    pk = (a, b) if a < b else (b, a)
                    pc[pk] += w
                    psh[pk] += 1
        scored_bk = []
        for pk, sc in pc.items():
            if psh[pk] < 3: continue
            a, b = pk
            pk_s = tuple(sorted((a.rstrip('+'), b.rstrip('+'))))
            if pk in known_ind or pk in v90_prev or pk_s in desk_pairs: continue
            if a in ebl_joins.get(b, set()) or b in ebl_joins.get(a, set()): continue
            if a.rstrip('+') in ebl_par.get(b, set()) or b.rstrip('+') in ebl_par.get(a, set()): continue
            n_dup, dup_frac, eae_ov, _ = compute_upgraded_dup_score(atf_prof[a], atf_prof[b])
            if n_dup >= 2 or dup_frac >= 0.18 or eae_ov >= 1: continue
            d_hits, d_frac = strict_dot_dup_count(dn_lines[a], dn_lines[b])
            if d_hits >= 2 or d_frac >= 0.20: continue
            pa, na = parse_lot(a); pb, nb = parse_lot(b)
            same_p = 1.0 if pa == pb else 0.0
            lot_b = 1.0 if (pa == pb and na >= 0 and nb >= 0 and abs(na - nb) <= 250) else 0.0
            if not same_p and psh[pk] < 4: continue
            tot = sc + 0.8 * same_p + 0.8 * lot_b
            scored_bk.append((tot, psh[pk], pk, bk))
        scored_bk.sort(reverse=True)
        print(f"  Bucket {bk:12s}: {len(scored_bk):4d} dup-vetoed leads -> keeping top 75", flush=True)
        for tot, sh, pk, bk_name in scored_bk[:75]:
            if pk not in pair_score or tot > pair_score[pk][0]:
                pair_score[pk] = (tot, sh, bk_name)

    cands = sorted([(v[0], v[1], pk, v[2]) for pk, v in pair_score.items()], reverse=True)[:240]
    print(f"Total v9.1 expansion leads to check & fingerprint: {len(cands)}", flush=True)

    # Live 2026 eBL check
    ebl_cache = json.load(open(EBL_CACHE)) if os.path.exists(EBL_CACHE) else {}
    uniq_ids = sorted({fid for _, _, pk, _ in cands for fid in pk})
    miss_ebl = [f for f in uniq_ids if f not in ebl_cache]
    print(f"Live 2026 eBL check: {len(uniq_ids)} shards ({len(miss_ebl)} live queries)...", flush=True)
    if miss_ebl:
        with ThreadPoolExecutor(max_workers=12) as ex:
            for fid, rec in ex.map(fetch_ebl_live, miss_ebl):
                ebl_cache[fid] = rec
        json.dump(ebl_cache, open(EBL_CACHE, 'w'))

    def all_joined_ids(fid):
        js = set()
        for grp in (ebl_cache.get(fid, {}).get('joins') or []):
            if isinstance(grp, list):
                for it in grp:
                    if isinstance(it, str): js.add(it)
                    elif isinstance(it, dict):
                        mn = it.get('museumNumber')
                        if isinstance(mn, dict): js.add(f"{mn.get('prefix','')}.{mn.get('number','')}{mn.get('suffix','')}")
                        elif isinstance(mn, str): js.add(mn)
            elif isinstance(grp, str): js.add(grp)
        return js

    novel, blind_redisc = [], []
    for tot, sh, (a, b), bk in cands:
        ja, jb = all_joined_ids(a), all_joined_ids(b)
        if (b in ja) or (a in jb) or (b.rstrip('+') in ja) or (a.rstrip('+') in jb):
            blind_redisc.append({'a': a, 'b': b, 'reason': bk, 's1_text': round(float(tot), 2), 'n_rare6': sh})
        else:
            novel.append({'a': a, 'b': b, 'reason': bk, 's1_text': round(float(tot), 2), 'n_rare6': sh})
    print(f"Live 2026 eBL: {len(blind_redisc)} BLINDLY REDISCOVERED real 2026 joins | {len(novel)} 100% NOVEL!", flush=True)
    for r in blind_redisc[:10]:
        print(f"  [BLIND 2026 REDISCOVERY!] {r['a']:15s} (+) {r['b']:15s} | {r['reason']:12s} | idf={r['s1_text']:.2f}")

    # Extract scale-locked v9 fingerprints (reusing both caches!)
    fps = {}
    for cp in (BENCH_FP, FP_CACHE):
        if os.path.exists(cp):
            fps.update(pickle.load(open(cp, 'rb')))
    uniq_t = sorted({(x['a'], db_map[x['a']]['cdli']) for x in novel} | {(x['b'], db_map[x['b']]['cdli']) for x in novel})
    atf_brk = {f: parse_atf_col_and_breaks(db_map[f]['atf']) for f, _ in uniq_t}
    miss_fp = [(f, c, atf_brk[f], f.endswith('+') or len(all_joined_ids(f)) > 1)
               for f, c in uniq_t if f not in fps]
    print(f"Extracting v9 fingerprints for {len(miss_fp)} new shards ({len(uniq_t)-len(miss_fp)} cached)...", flush=True)
    if miss_fp:
        with ProcessPoolExecutor(max_workers=4, initializer=_w_init) as ex:
            for fid, obj in ex.map(_w_ext, miss_fp):
                if obj is not None:
                    fps[fid] = obj
        pickle.dump(fps, open(FP_CACHE, 'wb'))
    print(f"  Fingerprints ready ({time.time()-t0:.1f}s)!", flush=True)

    # Score with trained v9.0 model + strict v9.1 scribe/clay hygiene!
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
        # Strict visual-audit hygiene!
        if d['ab_d'] > 5.8 or d['L_d'] > 22.0 or d['pitch_r'] > 1.16 or d['grain_r'] > 1.55: continue
        if d['obv_p_chamf'] < 0.960: continue
        Pa_w, Pb_w = project_patches(va['obv_patches'], W_proj), project_patches(vb['obv_patches'], W_proj)
        d['obv_w_top3'] = round(float(np.mean(np.sort((Pa_w @ Pb_w.T).ravel())[::-1][:3])), 4) if (len(Pa_w) and len(Pb_w)) else d['obv_p_top3']
        Ra_w, Rb_w = project_patches(va['rev_patches'], W_proj), project_patches(vb['rev_patches'], W_proj)
        d['rev_w_top3'] = round(float(np.mean(np.sort((Ra_w @ Rb_w.T).ravel())[::-1][:3])), 4) if (len(Ra_w) and len(Rb_w)) else d['obv_w_top3'] * 0.92

        x_vec = np.array([[d[c] for c in fnames]], dtype=np.float32)
        p_lr  = float(mdl['clf_lr'].predict_proba(mdl['sc_lr'].transform(x_vec))[0, 1])
        p_hgb = float(mdl['clf_hgb'].predict_proba(x_vec)[0, 1])
        p_v9  = 0.50 * p_lr + 0.50 * p_hgb

        rec = dict(it)
        rec['p_v9'] = round(p_v9, 4); rec['p_lr'] = round(p_lr, 4); rec['p_hgb'] = round(p_hgb, 4)
        rec['v9_feats'] = d
        rec['ga'] = db_map[a]['genres'] or 'UNCLASSIFIED'
        rec['gb'] = db_map[b]['genres'] or 'UNCLASSIFIED'
        rec['lines_a'] = db_map[a]['n_lines']; rec['lines_b'] = db_map[b]['n_lines']
        rec['script'] = db_map[a]['script']
        scored.append(rec)

    scored.sort(key=lambda x: x['p_v9'], reverse=True)
    print(f"\n=== PRECISION v9.1 GENRE-EXPANSION SWEEP COMPLETE ({time.time()-t0:.1f}s) ===")
    print(f"  Strict v9.1 finalists: {len(scored)} | P_v9 >= 0.72: {sum(1 for x in scored if x['p_v9'] >= 0.72)}")
    for rk, r in enumerate(scored[:15], 1):
        f = r['v9_feats']
        print(f"  {rk:02d}. [P_v9={r['p_v9']:.3f} | {r['reason']:10s}] {r['a']:15s} (+) {r['b']:15s} | "
              f"obvCh={f['obv_p_chamf']:.3f} dAB={f['ab_d']:3.1f} dL={f['L_d']:2.0f} revAB={f['rev_ab']:3.1f} pitR={f['pitch_r']:.2f} | "
              f"sh={r['n_rare6']} {r['script'][:2]} | {r['ga'][:24]} <-> {r['gb'][:24]}")

    bm_dims = load_bm_dims()
    for rk, r in enumerate(scored[:12], 1):
        outp = os.path.join(SCRATCH, f"v91_exp_proof_{rk:02d}_{re.sub(r'[^A-Za-z0-9._-]','_',r['a'])}_{re.sub(r'[^A-Za-z0-9._-]','_',r['b'])}.jpg")
        render_indirect_proof_plate(r, db_map, bm_dims, outp)
        r['proof_plate'] = outp
        print(f"  Saved v9.1 #{rk:02d} -> {outp}", flush=True)

    json.dump({'n_blind_redisc': len(blind_redisc), 'blind_redisc': blind_redisc, 'ranked': scored},
              open(OUT_JSON, 'w'), indent=2)
    print(f"ALL DONE -> {OUT_JSON}", flush=True)

if __name__ == '__main__':
    main()
