"""
Nineveh Join Engine v2 — Stages 3 & 4:
Parallel Live 2026 eBL Blind Validation + Out-of-Fold Calibrated Ranker +
Sub-Genre & Known-Parallel (//) Culling + Pose-Graph Multi-Piece Clustering +
Stratified Top-20 Epic/Historical/Literary Verification Plate Rendering!
"""
import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import os, sys, json, time, math, urllib.request, urllib.parse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from geo_matcher import extract_tablet_features, render_stitched
from stage2_epic_judge import rescale_faces_to_guarded
from stage3_rank_and_cull import feature_vector, DEFAULT_WEIGHTS, score_linear
import sqlite3

STORE_DIR = f'{LEGACY_STATE}/store_epic'
RAW_CACHE = f'{IMG_DIR}'
FEAT_DB = os.path.join(STORE_DIR, 'features.sqlite')
STAGE2_JSON = os.path.join(STORE_DIR, 'stage2_judged.json')
RANK_JSON = os.path.join(STORE_DIR, 'rank.json')
CULLED_JSON = os.path.join(STORE_DIR, 'candidates_culled.json')
EBL_CACHE_PATH = os.path.join(STORE_DIR, 'ebl_live_cache.json')
RENDER_DIR = os.path.join(STORE_DIR, 'renders')
os.makedirs(RENDER_DIR, exist_ok=True)

def subgenres(glist):
    out = set()
    for g in glist:
        parts = [p.strip() for p in g.split('>')]
        if len(parts) >= 3: out.add(parts[2])
        elif len(parts) == 2: out.add(parts[1])
        elif len(parts) == 1 and parts[0]: out.add(parts[0])
    return out

def run_stage3_and_4():
    t0 = time.time()
    with open(STAGE2_JSON) as f:
        judged = json.load(f)
    print(f"Loaded {len(judged)} Stage-2 judged Nineveh Epic/Historical/Literary pairs.", flush=True)

    # Load existing eBL cache (and seed from store_nb cache too!)
    ebl_cache = {}
    nb_cache = f'{LEGACY_STATE}/store_nb/ebl_live_cache.json'
    if os.path.exists(nb_cache):
        ebl_cache.update(json.load(open(nb_cache)))
    if os.path.exists(EBL_CACHE_PATH):
        ebl_cache.update(json.load(open(EBL_CACHE_PATH)))

    unique_fids = sorted({r['a'] for r in judged} | {r['b'] for r in judged})
    to_fetch = [fid for fid in unique_fids if fid not in ebl_cache]
    print(f"Prefetching {len(to_fetch)}/{len(unique_fids)} unique fragments from live 2026 eBL API (10 threads)...", flush=True)

    def _fetch_one(fid):
        url = f"https://www.ebl.lmu.de/api/fragments/{urllib.parse.quote(fid)}"
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'NinevehJoinEngine/2.5'})
            with urllib.request.urlopen(req, timeout=8) as resp:
                obj = json.loads(resp.read().decode())
            joins_clean = []
            for grp in (obj.get('joins') or []):
                g = []
                for m in grp:
                    mn = m.get('museumNumber') or {}
                    mid = f"{mn.get('prefix','')}.{mn.get('number','')}" + (f".{mn.get('suffix','')}" if mn.get('suffix') else "")
                    g.append(mid)
                joins_clean.append(g)
            return fid, {
                'joins': joins_clean,
                'genres': [' > '.join(g.get('category', [])) for g in (obj.get('genres') or [])],
                'notes': ((obj.get('notes') or {}).get('text') or '')[:260],
                'pub': (obj.get('publication') or '')[:200],
                'has_colophon': '@colophon' in (obj.get('atf') or ''),
            }
        except Exception:
            return fid, {'joins': [], 'genres': [], 'notes': '', 'pub': '', 'has_colophon': False}

    if to_fetch:
        with ThreadPoolExecutor(max_workers=10) as ex:
            for fid, rec in ex.map(_fetch_one, to_fetch):
                ebl_cache[fid] = rec
        with open(EBL_CACHE_PATH, 'w') as f:
            json.dump(ebl_cache, f)
    print(f"Live eBL prefetch done in {time.time()-t0:.1f}s!", flush=True)

    def live_status(a, b):
        oa, ob = ebl_cache[a], ebl_cache[b]
        for g in oa['joins']:
            if a in g and b in g: return 'DIRECT_JOIN'
        for g in ob['joins']:
            if a in g and b in g: return 'DIRECT_JOIN'
        all_a = {x for g in oa['joins'] for x in g}
        all_b = {x for g in ob['joins'] for x in g}
        if b in all_a or a in all_b: return 'INDIRECT_JOIN'
        return 'UNJOINED'

    n_dir = n_ind = n_unj = 0
    for r in judged:
        st = live_status(r['a'], r['b'])
        r['live_status'] = st
        oa, ob = ebl_cache[r['a']], ebl_cache[r['b']]
        r['live_genres_a'] = oa['genres']
        r['live_genres_b'] = ob['genres']
        r['notes_a'] = oa['notes']
        r['notes_b'] = ob['notes']
        r['colophon_a'] = oa['has_colophon']
        r['colophon_b'] = ob['has_colophon']
        # If cross-face match beat obv, record best geo score in features!
        if r.get('cross') and (not r.get('obv') or r['cross']['score'] > r['obv']['score'] + 12):
            r_tmp = dict(r)
            r_tmp['obv'] = r['cross']
            r['features'] = feature_vector(r_tmp)
        else:
            r['features'] = feature_vector(r)
        if st == 'DIRECT_JOIN': n_dir += 1
        elif st == 'INDIRECT_JOIN': n_ind += 1
        else: n_unj += 1

    print(f"Live 2026 eBL check: {n_dir} DIRECT_JOIN, {n_ind} INDIRECT_JOIN (blind hits = {n_dir+n_ind}!), {n_unj} UNJOINED.", flush=True)

    # Calibrate out-of-fold if enough real blind hits exist!
    feat_names = list(DEFAULT_WEIGHTS.keys())
    X = np.array([[r['features'][k] for k in feat_names] for r in judged], dtype=np.float64)
    y = np.array([1 if r['live_status'] != 'UNJOINED' else 0 for r in judged], dtype=np.int32)
    weights = dict(DEFAULT_WEIGHTS)
    bias = -1.2
    calib = {'n_total': len(judged), 'n_known_positives': int(y.sum()), 'mode': 'prior_domain_weights'}

    if y.sum() >= 6 and (len(y) - y.sum()) >= 15:
        n_splits = min(5, int(y.sum()))
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        clf = LogisticRegression(C=0.4, class_weight='balanced', max_iter=500)
        oof = cross_val_predict(clf, X, y, cv=skf, method='predict_proba')[:, 1]
        order = np.argsort(-oof)
        recalls = {f'recall@{K}': round(float(y[order[:K]].sum() / y.sum()), 3) for K in (10, 20, 30, 50)}
        clf.fit(X, y)
        lw = {k: round(float(w), 3) for k, w in zip(feat_names, clf.coef_[0])}
        weights = {k: round(0.5 * DEFAULT_WEIGHTS[k] + 0.5 * lw[k], 3) for k in feat_names}
        bias = round(0.5 * (-1.2) + 0.5 * float(clf.intercept_[0]), 3)
        calib.update({'mode': 'oof_blended_logistic', 'oof_recalls': recalls, 'learned_weights': lw})
        print(f"Out-of-fold Blind Calibration ({y.sum()} real eBL joins!): {recalls}", flush=True)
    elif y.sum() > 0:
        pp = np.array([score_linear(r['features'], weights, bias) for r in judged])
        order = np.argsort(-pp)
        recalls = {f'recall@{K}': round(float(y[order[:K]].sum() / y.sum()), 3) for K in (10, 20, 30, 50)}
        calib['prior_recalls'] = recalls
        print(f"Prior Recall@K on {y.sum()} blind real eBL joins: {recalls}", flush=True)

    # Stage 4 Post-Scan Culling (with sub-genre & known // parallel checks!)
    for r in judged:
        prob = score_linear(r['features'], weights, bias)
        flags = []
        if r['live_status'] != 'UNJOINED': flags.append(f"ALREADY_{r['live_status']}")
        if r['abz_dup'] >= 0.35: flags.append("LIKELY_DUPLICATE")
        na, nb = r.get('notes_a', ''), r.get('notes_b', '')
        if ('//' in na and r['b'] in na) or ('//' in nb and r['a'] in nb):
            flags.append("KNOWN_PARALLEL_NOTES")
        if r['rim_collision']: flags.append("INTACT_RIM_COLLISION")
        if r['colophon_a'] and r['colophon_b']: flags.append("BOTH_HAVE_COLOPHON")
        sa, sb = subgenres(r['live_genres_a']), subgenres(r['live_genres_b'])
        if sa and sb and not (sa & sb):
            # Allow Literature <-> Narrative or Monumental <-> Historiography!
            compat = {('Narrative','Literature'),('MONUMENTAL','Historiography'),('MONUMENTAL','Chronicles'),('Hymns','Lamentations'),('Balaĝ','Lamentations')}
            ok_c = any((x, y) in compat or (y, x) in compat for x in sa for y in sb)
            if not ok_c:
                flags.append("SUBGENRE_CONFLICT")
                prob *= 0.45
        r['rank_prob'] = round(prob, 4)
        r['cull_flags'] = flags
        r['clean_novel'] = (
            r['live_status'] == 'UNJOINED' and
            'LIKELY_DUPLICATE' not in flags and
            'KNOWN_PARALLEL_NOTES' not in flags and
            'INTACT_RIM_COLLISION' not in flags and
            'BOTH_HAVE_COLOPHON' not in flags and
            'SUBGENRE_CONFLICT' not in flags
        )

    judged.sort(key=lambda x: (x['clean_novel'], x['rank_prob']), reverse=True)

    # Pose-Graph Multi-Piece Clustering
    adj = defaultdict(list)
    for r in [x for x in judged if x['clean_novel']][:90]:
        if r['rank_prob'] >= 0.45:
            adj[r['a']].append(r['b']); adj[r['b']].append(r['a'])
    vis, clusters = set(), []
    for n in list(adj.keys()):
        if n in vis: continue
        comp, q = [], [n]; vis.add(n)
        while q:
            u = q.pop(0); comp.append(u)
            for v in adj[u]:
                if v not in vis: vis.add(v); q.append(v)
        if len(comp) >= 3: clusters.append(sorted(comp))

    with open(RANK_JSON, 'w') as f:
        json.dump({'weights': weights, 'bias': bias, 'calibration': calib, 'multi_piece_clusters': clusters}, f, indent=2)
    with open(CULLED_JSON, 'w') as f:
        json.dump(judged, f, indent=2)

    clean = [x for x in judged if x['clean_novel']]
    print(f"\n=== CLEAN NOVEL NINEVEH CANDIDATES: {len(clean)} | MULTI-PIECE CLUSTERS: {len(clusters)} ===", flush=True)
    for cl in clusters[:6]:
        print("  CLUSTER:", " + ".join(cl))

    # Print Stratified Top Results so Epic & Royal Historical shine clearly!
    for label, filt in [
        ('TOP 12 EPIC / MYTH / NARRATIVE NOVEL LEADS', lambda x: 'epic_myth' in x['strata']),
        ('TOP 12 ROYAL ANNALS / HISTORICAL / MONUMENTAL NOVEL LEADS', lambda x: 'royal_hist' in x['strata']),
        ('TOP 10 LITERARY / PURE-GEOMETRY NOVEL LEADS', lambda x: 'epic_myth' not in x['strata'] and 'royal_hist' not in x['strata']),
    ]:
        print(f"\n=== {label} ===")
        sub = [x for x in clean if filt(x)][:12]
        for i, r in enumerate(sub, 1):
            om = r.get('obv') or r.get('cross') or {}
            ga = r['live_genres_a'][0].split('>')[-1].strip() if r['live_genres_a'] else 'UNCLASS'
            gb = r['live_genres_b'][0].split('>')[-1].strip() if r['live_genres_b'] else 'UNCLASS'
            print(f"  #{i:2d} {r['nj_id']} {r['a']:13s} + {r['b']:13s} | {r['script'][:2]} | P={r['rank_prob']:.3f} | obv={om.get('score',0):5.1f}({om.get('contact_mm',0):4.1f}mm) | rare={r['rare_sc']:4.2f} | thMAE={str(r['thick_25d_mae']):4s} | phR={str(r['phase_corr']):6s} | dE={r['dE']:4.1f} | {ga[:14]}/{gb[:14]} | ep={r['epic_a'] or '-'}/{r['epic_b'] or '-'} | {r['rare_words'][:2]}")

    # Print Blind Hits (already joined in live 2026 eBL!)
    blind = [x for x in judged if x['live_status'] != 'UNJOINED']
    if blind:
        print(f"\n=== BLIND PROSPECTIVE VALIDATION HITS ({len(blind)} ALREADY JOINED IN LIVE 2026 eBL!) ===")
        for r in blind[:15]:
            om = r.get('obv') or {}
            print(f"  [{r['live_status']:13s}] {r['nj_id']} {r['a']:13s} + {r['b']:13s} | P={r['rank_prob']:.3f} | ch={','.join(r['channels'])} | obv={om.get('score',0):5.1f} | rare={r['rare_sc']:4.2f} | ep={r['epic_a'] or '-'}/{r['epic_b'] or '-'}")

    # Render top 8 Epic + top 8 Royal Historical + top 4 Literary plates using guarded scale!
    conn = sqlite3.connect(FEAT_DB)
    mm_map = {r[0]: r[1] for r in conn.execute('SELECT id, mm_per_px FROM distilled').fetchall()}
    conn.close()
    to_render = (
        [x for x in clean if 'epic_myth' in x['strata']][:8] +
        [x for x in clean if 'royal_hist' in x['strata']][:8] +
        [x for x in clean if 'epic_myth' not in x['strata'] and 'royal_hist' not in x['strata']][:4]
    )
    seen = set()
    print(f"\nRendering {len(to_render)} stratified verification plates...", flush=True)
    for r in to_render:
        if r['nj_id'] in seen: continue
        seen.add(r['nj_id'])
        pA, pB = os.path.join(RAW_CACHE, f"{r['cdli_a']}.jpg"), os.path.join(RAW_CACHE, f"{r['cdli_b']}.jpg")
        if not (os.path.exists(pA) and os.path.exists(pB)): continue
        fA = rescale_faces_to_guarded(extract_tablet_features(pA), mm_map[r['a']])
        fB = rescale_faces_to_guarded(extract_tablet_features(pB), mm_map[r['b']])
        if not fA or not fB: continue
        m = r.get('obv')
        fa_u, fb_u = fA['faces'][0], fB['faces'][0]
        if r.get('cross') and (not m or r['cross']['score'] > m['score'] + 12):
            m = r['cross']
            if r['cross_label'] == 'obvA_revB' and len(fB['faces']) >= 2: fb_u = fB['faces'][1]
            elif r['cross_label'] == 'revA_obvB' and len(fA['faces']) >= 2: fa_u = fA['faces'][1]
        if not m: continue
        tag = 'EPIC' if 'epic_myth' in r['strata'] else ('HIST' if 'royal_hist' in r['strata'] else 'LIT')
        out = os.path.join(RENDER_DIR, f"{tag}_{r['nj_id']}_{r['a'].replace(',','_')}_{r['b'].replace(',','_')}.jpg")
        render_stitched(fa_u, fb_u, m, f"{r['a']} ({r['cdli_a']})", f"{r['b']} ({r['cdli_b']})", out,
                        f"[{tag}] P={r['rank_prob']:.2f} thMAE={r['thick_25d_mae']} phR={r['phase_corr']} dE={r['dE']} rare={r['rare_sc']}")
    print(f"Stages 3 & 4 v2 DONE in {time.time()-t0:.1f}s!", flush=True)

if __name__ == '__main__':
    run_stage3_and_4()
