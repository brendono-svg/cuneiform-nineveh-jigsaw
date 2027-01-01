import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import os, sys, json, time, math, urllib.request, urllib.parse
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from geo_matcher import extract_tablet_features, render_stitched

STORE_DIR = f'{LEGACY_STATE}/store_nb'
RAW_CACHE = f'{IMG_DIR}'
STAGE2_JSON = os.path.join(STORE_DIR, 'stage2_judged.json')
RANK_JSON = os.path.join(STORE_DIR, 'rank.json')
CULLED_JSON = os.path.join(STORE_DIR, 'candidates_culled.json')
RENDER_DIR = os.path.join(STORE_DIR, 'renders')
os.makedirs(RENDER_DIR, exist_ok=True)

# =================== LIVE eBL KNOWN-JOIN CHECKER ("Prove it is already known first") ===================
EBL_CACHE_PATH = os.path.join(STORE_DIR, 'ebl_live_cache.json')
ebl_cache = json.load(open(EBL_CACHE_PATH)) if os.path.exists(EBL_CACHE_PATH) else {}

def fetch_ebl(fid):
    if fid in ebl_cache:
        return ebl_cache[fid]
    url = f"https://www.ebl.lmu.de/api/fragments/{urllib.parse.quote(fid)}"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            obj = json.loads(resp.read().decode())
        # Store compact summary (never bloat disk!)
        joins_clean = []
        for grp in (obj.get('joins') or []):
            g = []
            for m in grp:
                mn = m.get('museumNumber') or {}
                mid = f"{mn.get('prefix','')}.{mn.get('number','')}" + (f".{mn.get('suffix','')}" if mn.get('suffix') else "")
                g.append(mid)
            joins_clean.append(g)
        rec = {
            'joins': joins_clean,
            'genres': [' > '.join(g.get('category', [])) for g in (obj.get('genres') or [])],
            'notes': ((obj.get('notes') or {}).get('text') or '')[:220],
            'pub': obj.get('publication') or '',
            'has_colophon': '@colophon' in (obj.get('atf') or ''),
        }
        ebl_cache[fid] = rec
        time.sleep(0.06)
        return rec
    except Exception:
        ebl_cache[fid] = {'joins': [], 'genres': [], 'notes': '', 'pub': '', 'has_colophon': False}
        return ebl_cache[fid]

def save_ebl_cache():
    with open(EBL_CACHE_PATH, 'w') as f:
        json.dump(ebl_cache, f)

def live_join_status(a, b):
    oa, ob = fetch_ebl(a), fetch_ebl(b)
    for g in oa['joins']:
        if a in g and b in g: return 'DIRECT_JOIN'
    for g in ob['joins']:
        if a in g and b in g: return 'DIRECT_JOIN'
    all_a = set(x for g in oa['joins'] for x in g)
    all_b = set(x for g in ob['joins'] for x in g)
    if b in all_a or a in all_b:
        return 'INDIRECT_JOIN'
    return 'UNJOINED'

def feature_vector(r):
    """Extract calibrated tabular features (shared schema between Python and browser JS!)."""
    om = r.get('obv') or {}
    rm = r.get('rev') or {}
    obv_sc = float(om.get('score', 0.0))
    rev_sc = float(rm.get('score', 0.0))
    contact = float(om.get('contact_mm', 0.0))
    ov = float(om.get('overlap_mm2', 0.0))
    dx_ok = 1.0 if r.get('dx_consistent') else 0.0
    rare = float(r.get('rare_sc', 0.0))
    dup = float(r.get('abz_dup', 0.0))
    pA, pB = r.get('pitch_a'), r.get('pitch_b')
    pitch_err = abs(pA - pB) / max(pA, pB) if (pA and pB) else 0.12
    th_mae = float(r['thick_25d_mae']) if r.get('thick_25d_mae') is not None else 5.0
    # Soft fire-scorch-aware clay distance (NZ Earthworks Lesson #4!)
    dE_eff = max(0.0, float(r.get('dE', 20.0)) - 0.22 * float(r.get('scorch_max', 0.0)))
    phase = float(r['phase_corr']) if r.get('phase_corr') is not None else 0.0
    holes_both = 1.0 if (r.get('holes_a', 0) >= 2 and r.get('holes_b', 0) >= 2) else 0.0
    rim_col = 1.0 if r.get('rim_collision') else 0.0
    multi_ch = 1.0 if len(r.get('channels', [])) > 1 else 0.0
    return {
        'obv_score': round(obv_sc / 100.0, 3),
        'rev_score': round(rev_sc / 100.0, 3),
        'contact_mm': round(contact / 30.0, 3),
        'dx_consistent': dx_ok,
        'rare_vocab': round(min(rare, 6.0) / 3.0, 3),
        'pitch_err': round(pitch_err, 3),
        'thick_25d_mae': round(min(th_mae, 15.0) / 10.0, 3),
        'dE_scorch_adj': round(min(dE_eff, 40.0) / 20.0, 3),
        'phase_corr': round(max(0.0, phase), 3),
        'holes_both': holes_both,
        'rim_collision': rim_col,
        'multi_channel': multi_ch,
        'abz_dup': round(dup, 3),
    }

# Prior calibrated weights (also refined out-of-fold if enough blind live eBL positives are found!)
DEFAULT_WEIGHTS = {
    'obv_score': 1.15,
    'rev_score': 0.75,
    'contact_mm': 0.65,
    'dx_consistent': 0.90,
    'rare_vocab': 2.40,
    'pitch_err': -2.20,
    'thick_25d_mae': -1.10,
    'dE_scorch_adj': -0.85,
    'phase_corr': 0.85,
    'holes_both': 0.70,
    'rim_collision': -1.60,
    'multi_channel': 1.40,
    'abz_dup': -2.50,
}

def score_linear(fdict, weights, bias=-1.2):
    z = bias + sum(fdict[k] * weights[k] for k in weights)
    return 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, z))))

def run_stage3_and_4():
    t0 = time.time()
    with open(STAGE2_JSON) as f:
        judged = json.load(f)
    print(f"Loaded {len(judged)} Stage-2 judged Neo-Babylonian pairs.")

    # Step A: Check ALL judged candidates against live 2026 eBL ("Prove it is already known first"!)
    # Prefetch unique fragment IDs in parallel (8 threads) so ~260 API calls finish in ~15-25s!
    from concurrent.futures import ThreadPoolExecutor
    unique_fids = sorted({r['a'] for r in judged} | {r['b'] for r in judged})
    to_fetch = [fid for fid in unique_fids if fid not in ebl_cache]
    print(f"Prefetching {len(to_fetch)} unique fragments from live 2026 eBL API (8 threads)...", flush=True)
    def _fetch_one(fid):
        url = f"https://www.ebl.lmu.de/api/fragments/{urllib.parse.quote(fid)}"
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'NinevehJoinEngine/2.0'})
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
                'notes': ((obj.get('notes') or {}).get('text') or '')[:220],
                'pub': obj.get('publication') or '',
                'has_colophon': '@colophon' in (obj.get('atf') or ''),
            }
        except Exception:
            return fid, {'joins': [], 'genres': [], 'notes': '', 'pub': '', 'has_colophon': False}

    if to_fetch:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for fid, rec in ex.map(_fetch_one, to_fetch):
                ebl_cache[fid] = rec
        save_ebl_cache()
    print(f"Live eBL prefetch done in {time.time()-t0:.1f}s!", flush=True)

    n_dir = n_ind = n_unj = 0
    for idx, r in enumerate(judged):
        st = live_join_status(r['a'], r['b'])
        r['live_status'] = st
        oa, ob = ebl_cache[r['a']], ebl_cache[r['b']]
        r['live_genres_a'] = oa['genres']
        r['live_genres_b'] = ob['genres']
        r['live_joins_a'] = len(set(x for g in oa['joins'] for x in g))
        r['live_joins_b'] = len(set(x for g in ob['joins'] for x in g))
        r['colophon_a'] = oa['has_colophon']
        r['colophon_b'] = ob['has_colophon']
        r['features'] = feature_vector(r)
        if st == 'DIRECT_JOIN': n_dir += 1
        elif st == 'INDIRECT_JOIN': n_ind += 1
        else: n_unj += 1
    save_ebl_cache()
    print(f"Live 2026 eBL check complete: {n_dir} DIRECT_JOIN, {n_ind} INDIRECT_JOIN (total blind hits = {n_dir+n_ind}!), {n_unj} STILL UNJOINED.", flush=True)

    # Step B: Out-of-fold Calibration & Marginal-Lift Audit (NZ Earthworks Lessons #2 & #5!)
    feat_names = list(DEFAULT_WEIGHTS.keys())
    X = np.array([[r['features'][k] for k in feat_names] for r in judged], dtype=np.float64)
    y = np.array([1 if r['live_status'] != 'UNJOINED' else 0 for r in judged], dtype=np.int32)

    weights = dict(DEFAULT_WEIGHTS)
    bias = -1.2
    calib_report = {'n_total': len(judged), 'n_known_positives': int(y.sum()), 'mode': 'prior_domain_weights'}

    if y.sum() >= 8 and (len(y) - y.sum()) >= 15:
        n_splits = min(5, int(y.sum()))
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        clf = LogisticRegression(C=0.4, class_weight='balanced', max_iter=500)
        oof_probs = cross_val_predict(clf, X, y, cv=skf, method='predict_proba')[:, 1]
        # Evaluate Recall@top-K (NZ Earthworks Lesson #2!)
        order = np.argsort(-oof_probs)
        recalls = {}
        for K in (10, 20, 30, 50):
            recalls[f'recall@{K}'] = round(float(y[order[:K]].sum() / max(1, y.sum())), 3)

        # NZ Earthworks Lesson #5: Marginal-lift ablation audit by feature group!
        groups = {
            'geometry_fft': ['obv_score', 'rev_score', 'contact_mm', 'dx_consistent'],
            'text_rare_vocab': ['rare_vocab', 'abz_dup'],
            'physical_metrics_25d': ['pitch_err', 'thick_25d_mae', 'dE_scorch_adj'],
            'cuneiform_phase_holes_rim': ['phase_corr', 'holes_both', 'rim_collision', 'multi_channel'],
        }
        ablation = {}
        base_r20 = recalls['recall@20']
        for gname, gcols in groups.items():
            keep_idx = [i for i, col in enumerate(feat_names) if col not in gcols]
            oof_g = cross_val_predict(clf, X[:, keep_idx], y, cv=skf, method='predict_proba')[:, 1]
            og = np.argsort(-oof_g)
            r20_wo = round(float(y[og[:20]].sum() / max(1, y.sum())), 3)
            ablation[gname] = {'recall@20_without': r20_wo, 'marginal_lift_r20': round(base_r20 - r20_wo, 3)}

        clf.fit(X, y)
        learned_w = {k: round(float(w), 3) for k, w in zip(feat_names, clf.coef_[0])}
        # Blend 50% domain prior + 50% out-of-fold calibrated weights to stay robust against small N
        weights = {k: round(0.5 * DEFAULT_WEIGHTS[k] + 0.5 * learned_w[k], 3) for k in feat_names}
        bias = round(0.5 * (-1.2) + 0.5 * float(clf.intercept_[0]), 3)
        calib_report.update({
            'mode': 'oof_blended_logistic',
            'oof_recalls': recalls,
            'marginal_lift_ablation': ablation,
            'learned_weights': learned_w,
        })
        print(f"Out-of-fold Calibration ({y.sum()} real known eBL joins): {recalls}")
        print("Marginal-lift ablation (recall@20 drop when removing each group):")
        for gname, res in ablation.items():
            print(f"  - {gname:26s}: without={res['recall@20_without']:.3f}  lift={res['marginal_lift_r20']:+.3f}")
    else:
        # Still compute Recall@top-K of our domain prior on any known positives found!
        prior_probs = np.array([score_linear(r['features'], weights, bias) for r in judged])
        if y.sum() > 0:
            order = np.argsort(-prior_probs)
            recalls = {f'recall@{K}': round(float(y[order[:K]].sum() / y.sum()), 3) for K in (10, 20, 30, 50)}
            calib_report['prior_recalls'] = recalls
            print(f"Prior Recall@K on {y.sum()} blind known eBL hits: {recalls}")

    # Step C: Stage 4 Post-Scan Culling Stamps (NO destructive deletion of human review items!)
    for r in judged:
        prob = score_linear(r['features'], weights, bias)
        cull_flags = []
        if r['live_status'] != 'UNJOINED':
            cull_flags.append(f"ALREADY_{r['live_status']}")
        if r['abz_dup'] >= 0.35:
            cull_flags.append("LIKELY_DUPLICATE")
        if r['rim_collision']:
            cull_flags.append("INTACT_RIM_COLLISION")
        if r.get('thick_25d_mae') is not None and r['thick_25d_mae'] > 8.5:
            cull_flags.append("THICKNESS_MISMATCH")
        if r['colophon_a'] and r['colophon_b']:
            cull_flags.append("BOTH_HAVE_COLOPHON")
        if r.get('dE', 0) > 22 and r.get('scorch_max', 0) < 30:
            cull_flags.append("CLAY_COLOR_SOFT_PENALTY")
        # Detect genre mismatch if BOTH have specific non-empty top-level genres that clash (e.g. Literature vs Extispicy)
        ga = set(g.split(' > ')[1] for g in r['live_genres_a'] if ' > ' in g)
        gb = set(g.split(' > ')[1] for g in r['live_genres_b'] if ' > ' in g)
        if ga and gb and not (ga & gb):
            cull_flags.append("GENRE_CONFLICT")
            prob *= 0.45
        r['rank_prob'] = round(prob, 4)
        r['cull_flags'] = cull_flags
        r['clean_novel'] = (
            r['live_status'] == 'UNJOINED' and
            'LIKELY_DUPLICATE' not in cull_flags and
            'INTACT_RIM_COLLISION' not in cull_flags and
            'BOTH_HAVE_COLOPHON' not in cull_flags and
            'GENRE_CONFLICT' not in cull_flags
        )

    judged.sort(key=lambda x: (x['clean_novel'], x['rank_prob']), reverse=True)

    # Step D: Pose-Graph Multi-Piece Connected Component Clustering (Idea #4!)
    adj = defaultdict(list)
    clean_top = [r for r in judged if r['clean_novel']][:60]
    for r in clean_top:
        if r['rank_prob'] >= 0.45:
            adj[r['a']].append((r['b'], r['nj_id'], r['rank_prob']))
            adj[r['b']].append((r['a'], r['nj_id'], r['rank_prob']))
    visited = set()
    clusters = []
    for node in list(adj.keys()):
        if node in visited:
            continue
        comp = []
        q = [node]
        visited.add(node)
        while q:
            u = q.pop(0)
            comp.append(u)
            for v, _, _ in adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        if len(comp) >= 3:
            clusters.append(sorted(comp))

    # Save rank.json + culled candidate ledger
    with open(RANK_JSON, 'w') as f:
        json.dump({'weights': weights, 'bias': bias, 'calibration': calib_report, 'multi_piece_clusters': clusters}, f, indent=2)
    with open(CULLED_JSON, 'w') as f:
        json.dump(judged, f, indent=2)

    print(f"\n=== MULTI-PIECE CANDIDATE CLUSTERS (>=3 fragments): {len(clusters)} ===")
    for cl in clusters[:8]:
        print("  CLUSTER:", " + ".join(cl))

    print("\n=== TOP 20 CLEAN NOVEL NEO-BABYLONIAN NINEVEH CANDIDATES (AFTER STAGE 4 CULL!) ===")
    for idx, r in enumerate([x for x in judged if x['clean_novel']][:20], 1):
        om = r.get('obv') or {}
        print(f"  #{idx:2d} {r['nj_id']} {r['a']:14s} + {r['b']:14s} | P={r['rank_prob']:.3f} | ch={','.join(r['channels']):16s} | obv={om.get('score',0):5.1f}({om.get('contact_mm',0):4.1f}mm) | rare={r['rare_sc']:4.2f} | thMAE={r['thick_25d_mae']} | phR={r['phase_corr']} | dE={r['dE']} | p={r['pitch_a']}/{r['pitch_b']} | {r['rare_words'][:2]}")

    print("\n=== BLIND PROSPECTIVE VALIDATION HITS (ALREADY JOINED IN LIVE 2026 eBL!) ===")
    for r in [x for x in judged if x['live_status'] != 'UNJOINED'][:15]:
        om = r.get('obv') or {}
        print(f"  [{r['live_status']:13s}] {r['nj_id']} {r['a']:14s} + {r['b']:14s} | P={r['rank_prob']:.3f} | ch={','.join(r['channels'])} | obv={om.get('score',0):5.1f} | rare={r['rare_sc']:4.2f}")

    # Render 1:1 stitched verification plates for Top 16 clean novel candidates!
    print("\nRendering top 16 clean novel candidate verification plates...")
    for idx, r in enumerate([x for x in judged if x['clean_novel']][:16], 1):
        pA = os.path.join(RAW_CACHE, f"{r['cdli_a']}.jpg")
        pB = os.path.join(RAW_CACHE, f"{r['cdli_b']}.jpg")
        if not (os.path.exists(pA) and os.path.exists(pB)):
            continue
        fA, fB = extract_tablet_features(pA), extract_tablet_features(pB)
        if not fA or not fB or not r.get('obv'):
            continue
        out = os.path.join(RENDER_DIR, f"top{idx:02d}_{r['nj_id']}_{r['a'].replace(',','_')}_{r['b'].replace(',','_')}.jpg")
        render_stitched(fA['faces'][0], fB['faces'][0], r['obv'], f"{r['a']} ({r['cdli_a']})", f"{r['b']} ({r['cdli_b']})", out,
                        f"P={r['rank_prob']:.2f} thMAE={r['thick_25d_mae']} phR={r['phase_corr']} dE={r['dE']} rare={r['rare_sc']}")
    print(f"Stages 3 & 4 done in {time.time()-t0:.1f}s!")

if __name__ == '__main__':
    run_stage3_and_4()
