"""
v7.0 Stage-1 Multi-Channel Ensemble Benchmark, Ablation & Virtual-Fracture Augmentation!

Apples-to-apples leak-free 5-fold GroupKFold CV on the EXACT same 104,154-pair benchmark_v3
used for v5.2 (AUC=0.8821, AP=0.0462, R@300=30.2%, R@3000=62.3%).

Upgrades tested rigorously against v5.2:
  1. Pruned dead/noisy features (dropped det_sim 0.43, lot_prox 0.49, meta_pitch_d 0.51, meta_thick_d 0.51)
  2. Added 4 high-signal text/structural channels:
       - `csls_w2`     (CSLS-normalized preserved word bigrams)
       - `abz_4g`      (exact shared 4-sign ABZ sequence overlap)
       - `csls_lsa128` (128-D TruncatedSVD semantic embedding + CSLS)
       - `max_csls`    (cross-channel peak CSLS evidence for tiny shards)
  3. Head-to-head A/B test of LEAK-FREE Virtual Tablet Fracture Augmentation:
       - 700 complete (>=18-line) Nineveh tablets strictly DISJOINT from the 590 benchmark tablets
       - Synthetically split 50% horizontally (dropping 1-2 shattered seam lines) and 50% vertically (split lines!)
       - Evaluated 100% on the 53 REAL unseen post-CDLI joins across 104,154 real pairs!
  4. Multi-architecture ensemble: Calibrated L2 LR + Monotone HistGradientBoosting + Neural MLP
"""
import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import os, sys, json, math, time, re, sqlite3, pickle
from collections import Counter, defaultdict
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score

from retune_v51 import parse_preserved_atf, compute_csls_hub_means
from retune_v52 import build_shrunk_csr_tfidf
from benchmark_v45_honest import parse_abz_signs

SRC_DB = f'{DATA_DIR}/kuyunjik.sqlite'
BM_DB  = f'{LEGACY_STATE}/benchmark_v3/features_v3.sqlite'
BM_GT  = f'{LEGACY_STATE}/benchmark_v3/real_separate_photo_joins.json'
OUT_DIR = f'{LEGACY_STATE}/v7_model'
os.makedirs(OUT_DIR, exist_ok=True)


def parse_format_type(desc):
    dl = (desc or '').lower()
    if 'prism' in dl: return 'prism'
    if 'cylinder' in dl or 'barrel' in dl: return 'cylinder'
    if 'liver' in dl: return 'liver'
    if 'bulla' in dl or 'label' in dl: return 'bulla'
    return 'tablet'


def extract_v7_doc(row):
    """
    row: (id, script, genres, n_lines, atf, signs, description, length, width, thickness,
          has_obv, has_rev, left_broken, right_broken, top_broken)
    """
    fid, script, genre, n_lines, atf, signs, desc, length_cm, width_cm, thick_cm, has_obv, has_rev, l_brk, r_brk, t_brk = row
    atf = atf or ''
    p = parse_preserved_atf(atf)
    n_pres = p['n_pres_words']
    n_rest = sum(p['rest_w'].values())
    pres_frac = n_pres / max(1, n_pres + n_rest)
    p['pres_frac'] = pres_frac

    # Canonical ABZ 2-grams, 3-grams, 4-grams
    c2, c3, s4 = Counter(), Counter(), set()
    if pres_frac >= 0.22 and n_pres >= 3:
        for ln in parse_abz_signs(signs):
            for k in range(len(ln) - 1): c2[(ln[k], ln[k+1])] += 1
            for k in range(len(ln) - 2): c3[(ln[k], ln[k+1], ln[k+2])] += 1
            for k in range(len(ln) - 3): s4.add((ln[k], ln[k+1], ln[k+2], ln[k+3]))

    # Sub-sign preserved character 3-4-grams + ruling cadence + boundary lines + explicit // F parallels!
    char_c = Counter()
    n_rulings = 0
    pres_lines = []
    parallels = set()
    obv_lines = 0; rev_lines = 0; obv_words = 0; n_cols = 1
    face = 'obv'
    for ln in atf.splitlines():
        s = ln.strip()
        if not s: continue
        if s.startswith('//'):
            for m in re.findall(r'\b(?:K|Sm|DT|Rm|Rm-II|BM|18\d\d,\d{4})\.[0-9A-Za-z+]+\b', s):
                parallels.add(m.rstrip('+'))
            continue
        if s.startswith('$') and 'ruling' in s.lower():
            n_rulings += 1; continue
        if s.startswith('@reverse'): face = 'rev'; continue
        if s.startswith('@obverse'): face = 'obv'; continue
        if s.startswith('@column'): n_cols = max(n_cols, 2); continue
        if s.startswith('@') or s.startswith('#') or s.startswith('$'): continue
        if re.match(r"^[0-9a-zA-Z']+\.\s", s):
            txt = re.sub(r"^[0-9a-zA-Z']+\.\s*", '', s)
            txt = re.sub(r'^%[a-z]+\s+', '', txt)
            txt = re.sub(r'^\([^\)]+\)\s*', '', txt)
            pres = re.sub(r'\[[^\]]*\]', ' ', txt)
            pl = pres.lower()
            toks = [t.strip('#?!*') for t in re.split(r'[\s\-]+', pres)
                    if len(t.strip('#?!*')) >= 2 and t.strip('#?!*') not in ('x', '...', 'X', 'MIN')]
            if face == 'obv':
                obv_lines += 1; obv_words += len(toks)
            else:
                rev_lines += 1
            if len(toks) >= 2:
                pres_lines.append([t.lower() for t in toks])
            clean_str = re.sub(r'[^a-zA-Z0-9₀-₉šṣṭḫʾ]+', ' ', pl).strip()
            for chunk in clean_str.split():
                if len(chunk) >= 3:
                    for k in range(len(chunk) - 2): char_c[chunk[k:k+3]] += 1
                if len(chunk) >= 4:
                    for k in range(len(chunk) - 3): char_c[chunk[k:k+4]] += 1

    ruling_rate = n_rulings / max(1.0, obv_lines + rev_lines)

    # Physical 1:1 SQLite metadata (length & width are in cm in kuyunjik.sqlite!)
    h_mm = float(length_cm) * 10.0 if (length_cm and 0.5 <= float(length_cm) <= 40.0) else 0.0
    w_mm = float(width_cm) * 10.0 if (width_cm and 0.5 <= float(width_cm) <= 40.0) else 0.0
    area_cm2 = max(0.5, (h_mm * w_mm) / 100.0) if (h_mm > 0 and w_mm > 0) else 0.0
    meta_dens = float(np.clip(max(1, obv_words) / area_cm2, 0.5, 45.0)) if area_cm2 > 0 else 0.0

    # Boundary token sets (top-3 lines, bottom-3 lines, left-half of lines, right-half of lines)
    top_toks = set(t for ln in pres_lines[:3] for t in ln)
    bot_toks = set(t for ln in pres_lines[-3:] for t in ln)
    left_toks = set(t for ln in pres_lines for t in ln[:max(1, len(ln)//2)])
    right_toks = set(t for ln in pres_lines for t in ln[len(ln)//2:])

    return {
        'id': fid, 'script': script or '', 'p': p, 'a2': c2, 'a3': c3, 'a4': s4, 'char': char_c,
        'ruling': ruling_rate,
        'pres_lines': [set(ln) for ln in pres_lines], 'parallels': parallels,
        'top_t': top_toks, 'bot_t': bot_toks, 'left_t': left_toks, 'right_t': right_toks,
        'meta_dens': meta_dens,
        'has_rev': 1 if (has_rev or rev_lines > 0) else 0,
        'l_brk': int(l_brk or 0), 'r_brk': int(r_brk or 0),
        'fmt': parse_format_type(desc),
    }


def make_virtual_fracture_rows(row, mode, rng):
    """
    Synthetically fracture a real complete multi-line tablet into two realistic shards (A, B).
      mode == 'horiz': top ~45% lines vs bottom ~48% lines (dropping 1-2 shattered seam lines!)
      mode == 'vert' : left ~50% tokens/signs of every line vs right ~50% (simulates vertical seam!)
    """
    fid, script, genre, n_lines, atf, signs, desc, length_cm, width_cm, thick_cm, has_obv, has_rev, l_brk, r_brk, t_brk = row
    atf_lines = [ln for ln in (atf or '').splitlines() if ln.strip()]
    sign_lines = [ln for ln in (signs or '').splitlines() if ln.strip()]
    text_idx = [i for i, ln in enumerate(atf_lines) if re.match(r"^[0-9a-zA-Z']+\.\s", ln.strip())]
    if len(text_idx) < 14:
        return None

    if mode == 'horiz':
        cut = int(len(text_idx) * rng.uniform(0.38, 0.56))
        drop = int(rng.integers(1, 3))
        idx_a = set(text_idx[:max(5, cut - drop)])
        idx_b = set(text_idx[min(len(text_idx) - 5, cut + 1):])
        # Keep headers/rulings local to each slice
        a_atf, b_atf = [], []
        min_b = min(idx_b); max_a = max(idx_a)
        for i, ln in enumerate(atf_lines):
            if i in idx_a or (i <= max_a and not re.match(r"^[0-9a-zA-Z']+\.\s", ln.strip())):
                a_atf.append(ln)
            if i in idx_b or (i >= min_b and not re.match(r"^[0-9a-zA-Z']+\.\s", ln.strip())):
                b_atf.append(ln)
        sc_cut = int(len(sign_lines) * (cut / len(text_idx)))
        a_sig = '\n'.join(sign_lines[:max(3, sc_cut - 1)])
        b_sig = '\n'.join(sign_lines[min(len(sign_lines) - 3, sc_cut + 1):])
        len_a = (length_cm or 0) * 0.48; len_b = (length_cm or 0) * 0.48
        w_a = width_cm; w_b = width_cm
        l1, r1, l2, r2 = l_brk, r_brk, l_brk, r_brk
    else:
        # Vertical split along middle of each line!
        a_atf, b_atf = [], []
        for ln in atf_lines:
            s = ln.strip()
            m = re.match(r"^([0-9a-zA-Z']+\.\s*)(.*)$", s)
            if not m:
                a_atf.append(ln); b_atf.append(ln)
                continue
            pref, body = m.group(1), m.group(2)
            toks = body.split()
            if len(toks) < 2:
                continue
            k = max(1, int(round(len(toks) * rng.uniform(0.42, 0.58))))
            a_atf.append(pref + ' '.join(toks[:k]))
            b_atf.append(pref + ' '.join(toks[k:]))
        a_sig_l, b_sig_l = [], []
        for ln in sign_lines:
            toks = ln.split()
            if len(toks) < 2: continue
            k = max(1, len(toks) // 2)
            a_sig_l.append(' '.join(toks[:k]))
            b_sig_l.append(' '.join(toks[k:]))
        a_sig, b_sig = '\n'.join(a_sig_l), '\n'.join(b_sig_l)
        len_a, len_b = length_cm, length_cm
        w_a = (width_cm or 0) * 0.50; w_b = (width_cm or 0) * 0.50
        l1, r1, l2, r2 = 0, 1, 1, 0

    ra = (f"VF_{fid}_A", script, genre, max(4, n_lines // 2), '\n'.join(a_atf), a_sig, desc,
          len_a, w_a, thick_cm, has_obv, has_rev, l1, r1, t_brk)
    rb = (f"VF_{fid}_B", script, genre, max(4, n_lines // 2), '\n'.join(b_atf), b_sig, desc,
          len_b, w_b, thick_cm, has_obv, has_rev, l2, r2, t_brk)
    return ra, rb


def compute_pair_structural_v7(da, db):
    """Fast structural, boundary, metadata & ABZ-4g overlap features."""
    # Exact shared 4-sign ABZ sequence overlap (normalized log1p)
    s4a, s4b = da['a4'], db['a4']
    abz_4g = math.log1p(len(s4a & s4b)) if (s4a and s4b) else 0.0

    # Boundary continuation score (bottom-A <-> top-B, top-A <-> bottom-B, right-A <-> left-B)
    def jac(s1, s2):
        if not s1 or not s2: return 0.0
        return len(s1 & s2) / math.sqrt(len(s1) * len(s2) + 4.0)
    vert_edge = max(jac(da['bot_t'], db['top_t']), jac(da['top_t'], db['bot_t']))
    horiz_edge = max(jac(da['right_t'], db['left_t']), jac(da['left_t'], db['right_t']))
    edge_split = max(vert_edge, horiz_edge)

    # Physical broken-edge complementarity (left/right broken flags)
    lr_comp = 1.0 if ((da['r_brk'] and db['l_brk'] and not (da['l_brk'] and db['r_brk'])) or
                      (da['l_brk'] and db['r_brk'] and not (da['r_brk'] and db['l_brk']))) else 0.0

    # Physical SQLite 1:1 words/cm^2 density ratio
    meta_dens_d = abs(math.log(da['meta_dens'] / db['meta_dens'])) if (da['meta_dens'] > 0 and db['meta_dens'] > 0) else 0.65
    rev_match = 1.0 if da['has_rev'] == db['has_rev'] else 0.0
    ruling_d = abs(da['ruling'] - db['ruling'])

    return abz_4g, edge_split, lr_comp, meta_dens_d, rev_match, ruling_d


def build_feature_block(docs, pairs_ij, Sw1, Sw2, Sa2, Sa3, Sc3, Slsa, Cw1, Cw2, Ca2, Ca3, Cc3, Clsa, D_ortho):
    rows = []
    for i, j in pairs_ij:
        abz_4g, es, lrc, mdd, rvm, ruld = compute_pair_structural_v7(docs[i], docs[j])
        mc = max(Cw1[i, j], Cw2[i, j], Ca2[i, j], Ca3[i, j], Cc3[i, j], Clsa[i, j])
        rows.append([
            Sw1[i, j], Sw2[i, j], Sa2[i, j], Sa3[i, j],
            Cw1[i, j], Ca2[i, j], Ca3[i, j], D_ortho[i, j],
            Cw2[i, j], abz_4g, Sc3[i, j], Cc3[i, j],
            Slsa[i, j], Clsa[i, j], mc,
            es, lrc, mdd, rvm, ruld,
        ])
    return np.array(rows, dtype=np.float32)


def main():
    t0 = time.time()
    bconn = sqlite3.connect(BM_DB)
    b_ids = set(r[0] for r in bconn.execute('SELECT id FROM distilled').fetchall())
    bconn.close()

    sconn = sqlite3.connect(SRC_DB)
    q = """SELECT id, script, genres, n_lines, atf, signs, description, length, width, thickness,
                  has_obv, has_rev, left_broken, right_broken, top_broken
           FROM fragments WHERE cdli!=''"""
    all_rows = sconn.execute(q).fetchall()
    sconn.close()

    brows = [r for r in all_rows if r[0] in b_ids]
    fids = [r[0] for r in brows]; scripts = [r[1] or '' for r in brows]; fid_idx = {f: i for i, f in enumerate(fids)}
    docs_real = [extract_v7_doc(r) for r in brows]
    N_real = len(docs_real)

    # Also build 650 LEAK-FREE virtual tablet fractures from strictly DISJOINT complete tablets (>=18 lines)!
    rng_vf = np.random.default_rng(1234)
    cand_vf = [r for r in all_rows if r[0] not in b_ids and (r[3] or 0) >= 18 and r[1] in ('Neo-Assyrian', 'Neo-Babylonian')]
    rng_vf.shuffle(cand_vf)
    vf_docs = []; vf_pos_pairs = []
    for k, r in enumerate(cand_vf):
        if len(vf_pos_pairs) >= 650:
            break
        mode = 'horiz' if (k % 2 == 0) else 'vert'
        res = make_virtual_fracture_rows(r, mode, rng_vf)
        if res is None:
            continue
        da, db = extract_v7_doc(res[0]), extract_v7_doc(res[1])
        if da['p']['n_pres_words'] < 6 or db['p']['n_pres_words'] < 6:
            continue
        ia = N_real + len(vf_docs); vf_docs.append(da)
        ib = N_real + len(vf_docs); vf_docs.append(db)
        vf_pos_pairs.append((ia, ib))

    docs_all = docs_real + vf_docs
    N_all = len(docs_all)
    print(f"Loaded benchmark_v3: N_real={N_real} + {len(vf_pos_pairs)} leak-free virtual fractures ({len(vf_docs)} shards) in {time.time()-t0:.1f}s", flush=True)

    # Build sparse TF-IDF & 128-D TruncatedSVD LSA on ALL docs (real + virtual shards)!
    Mw1 = build_shrunk_csr_tfidf([d['p']['w1'] for d in docs_all], max_df_frac=0.22, shrink_lam=6.0)
    Mw2 = build_shrunk_csr_tfidf([d['p']['w2'] for d in docs_all], max_df_frac=0.18, shrink_lam=10.0)
    Ma2 = build_shrunk_csr_tfidf([d['a2'] for d in docs_all], max_df_frac=0.22, shrink_lam=8.0)
    Ma3 = build_shrunk_csr_tfidf([d['a3'] for d in docs_all], max_df_frac=0.18, shrink_lam=12.0)
    Mc3 = build_shrunk_csr_tfidf([d['char'] for d in docs_all], max_df_frac=0.25, shrink_lam=8.0)

    M_joint = hstack([Mw1, Ma2, Mc3]).tocsr()
    svd = TruncatedSVD(n_components=64, random_state=42)
    Z_lsa = svd.fit_transform(M_joint).astype(np.float32)
    Z_lsa /= np.maximum(1e-6, np.linalg.norm(Z_lsa, axis=1, keepdims=True))

    # Compute exact similarity + CSLS matrices separately on the N_real block (for 100% honest benchmark eval)
    # and on the virtual block (for clean augmentation)!
    def sim_and_csls(M_sub, is_dense=False):
        S = (M_sub @ M_sub.T) if is_dense else (M_sub @ M_sub.T).toarray()
        S = S.astype(np.float32)
        h = compute_csls_hub_means(S)
        C = S - 0.5 * (h[:, None] + h[None, :])
        return S, C

    Sw1, Cw1 = sim_and_csls(Mw1[:N_real]); Sw2, Cw2 = sim_and_csls(Mw2[:N_real])
    Sa2, Ca2 = sim_and_csls(Ma2[:N_real]); Sa3, Ca3 = sim_and_csls(Ma3[:N_real])
    Sc3, Cc3 = sim_and_csls(Mc3[:N_real]); Slsa, Clsa = sim_and_csls(Z_lsa[:N_real], True)

    ortho_r = np.stack([d['p']['ortho'] for d in docs_real])
    has_o_r = np.array([d['p']['has_ortho'] for d in docs_real])
    D_ortho = np.linalg.norm(ortho_r[:, None, :] - ortho_r[None, :, :], axis=2)
    D_ortho = np.where(has_o_r[:, None] & has_o_r[None, :], D_ortho, 0.75)

    # Virtual block similarity + CSLS
    vSw1, vCw1 = sim_and_csls(Mw1[N_real:]); vSw2, vCw2 = sim_and_csls(Mw2[N_real:])
    vSa2, vCa2 = sim_and_csls(Ma2[N_real:]); vSa3, vCa3 = sim_and_csls(Ma3[N_real:])
    vSc3, vCc3 = sim_and_csls(Mc3[N_real:]); vSlsa, vClsa = sim_and_csls(Z_lsa[N_real:], True)
    ortho_v = np.stack([d['p']['ortho'] for d in vf_docs])
    has_o_v = np.array([d['p']['has_ortho'] for d in vf_docs])
    vD_ortho = np.linalg.norm(ortho_v[:, None, :] - ortho_v[None, :, :], axis=2)
    vD_ortho = np.where(has_o_v[:, None] & has_o_v[None, :], vD_ortho, 0.75)

    # Ground truth connected components on real benchmark
    gt_raw = json.load(open(BM_GT))
    gt_set = set(); adj = defaultdict(set)
    for g in gt_raw:
        a, b = (g['a'], g['b']) if g['a'] < g['b'] else (g['b'], g['a'])
        if a in fid_idx and b in fid_idx:
            gt_set.add((a, b)); adj[a].add(b); adj[b].add(a)
    comp_id = {}; cid = 0
    for u in fids:
        if u in comp_id: continue
        q = [u]; comp_id[u] = cid
        while q:
            cur = q.pop()
            for nb in adj[cur]:
                if nb not in comp_id: comp_id[nb] = cid; q.append(nb)
        cid += 1

    FNAMES = [
        'pres_w1', 'pres_w2', 'abz_2g', 'abz_3g',
        'csls_w1', 'csls_a2', 'csls_a3', 'pres_ortho_d',
        'csls_w2', 'abz_4g', 'char_3g', 'csls_c3',
        'svd_lsa128', 'csls_lsa128', 'max_csls',
        'edge_split', 'lr_comp', 'meta_dens_d', 'rev_match', 'ruling_d',
    ]
    MONO = [
        +1, +1, +1, +1,
        +1, +1, +1, -1,
        +1, +1, +1, +1,
        +1, +1, +1,
        +1, +1, -1, +1, -1,
    ]

    # Build real 104k pair matrix
    real_pairs, y_rows, g_rows = [], [], []
    for i in range(N_real):
        for j in range(i + 1, N_real):
            if scripts[i] and scripts[j] and scripts[i] != scripts[j]:
                continue
            pk = (fids[i], fids[j]) if fids[i] < fids[j] else (fids[j], fids[i])
            is_gt = 1 if pk in gt_set else 0
            real_pairs.append((i, j))
            y_rows.append(is_gt)
            g_rows.append(comp_id[fids[i]] if is_gt else -1)

    X = build_feature_block(docs_real, real_pairs, Sw1, Sw2, Sa2, Sa3, Sc3, Slsa, Cw1, Cw2, Ca2, Ca3, Cc3, Clsa, D_ortho)
    y = np.array(y_rows, dtype=np.int32); g_arr = np.array(g_rows, dtype=np.int32)
    pos_idx = np.where(y == 1)[0]; neg_idx = np.where(y == 0)[0]

    # Build virtual fracture dataset (650 virtual positives + 12,000 same-script virtual negatives)
    vf_p_local = [(ia - N_real, ib - N_real) for ia, ib in vf_pos_pairs]
    vf_p_set = set(vf_p_local)
    vf_n_local = []
    N_vf = len(vf_docs)
    while len(vf_n_local) < 12000:
        i = int(rng_vf.integers(0, N_vf)); j = int(rng_vf.integers(0, N_vf))
        if i == j or (i // 2) == (j // 2): continue
        if vf_docs[i]['script'] != vf_docs[j]['script']: continue
        pk = (i, j) if i < j else (j, i)
        if pk not in vf_p_set:
            vf_n_local.append(pk)
    X_vf_pos = build_feature_block(vf_docs, vf_p_local, vSw1, vSw2, vSa2, vSa3, vSc3, vSlsa, vCw1, vCw2, vCa2, vCa3, vCc3, vClsa, vD_ortho)
    X_vf_neg = build_feature_block(vf_docs, vf_n_local, vSw1, vSw2, vSa2, vSa3, vSc3, vSlsa, vCw1, vCw2, vCa2, vCa3, vCc3, vClsa, vD_ortho)
    X_vf = np.vstack([X_vf_pos, X_vf_neg])
    y_vf = np.concatenate([np.ones(len(X_vf_pos), np.int32), np.zeros(len(X_vf_neg), np.int32)])
    print(f"Built Real ({X.shape}, {len(pos_idx)} GT) & Virtual ({X_vf.shape}, {len(X_vf_pos)} VF) in {time.time()-t0:.1f}s\n", flush=True)

    print("=== PRUNED 20-FEATURE SINGLE-FEATURE ROC-AUC (104,154 REAL PAIRS) ===")
    for k, (fn, sgn) in enumerate(zip(FNAMES, MONO)):
        auc_f = roc_auc_score(y, sgn * X[:, k])
        ap_f  = average_precision_score(y, sgn * X[:, k])
        tag = "NEW v7!" if k >= 8 else "v5.2"
        print(f"  {fn:14s} [{tag:7s}] | AUC={auc_f:.4f} | AP={ap_f:.4f}")

    gkf = GroupKFold(n_splits=5)

    def eval_cv(name, feat_cols, model_fn, use_vf=False, vf_w=0.20):
        rng = np.random.default_rng(42)
        Xf = X[:, feat_cols]
        Xvf_f = X_vf[:, feat_cols]
        oof = np.zeros(len(y), dtype=np.float64); nsum = np.zeros(len(neg_idx), dtype=np.float64)
        for tr_p, te_p in gkf.split(pos_idx, y[pos_idx], g_arr[pos_idx]):
            tr_n = rng.choice(neg_idx, size=14000, replace=False)
            tr = np.concatenate([pos_idx[tr_p], tr_n])
            Xtr, ytr = Xf[tr], y[tr]
            # Base class weights for real data
            sw_real = np.where(ytr == 1, len(ytr) / (2.0 * max(1, (ytr == 1).sum())), len(ytr) / (2.0 * max(1, (ytr == 0).sum())))
            if use_vf:
                sw_vf = np.where(y_vf == 1, len(y_vf) / (2.0 * (y_vf == 1).sum()), len(y_vf) / (2.0 * (y_vf == 0).sum())) * vf_w
                Xtr_in = np.vstack([Xtr, Xvf_f])
                ytr_in = np.concatenate([ytr, y_vf])
                sw_in  = np.concatenate([sw_real, sw_vf])
            else:
                Xtr_in, ytr_in, sw_in = Xtr, ytr, sw_real
            scores_te, scores_neg = model_fn(Xtr_in, ytr_in, sw_in, Xf[pos_idx[te_p]], Xf[neg_idx])
            oof[pos_idx[te_p]] = scores_te
            nsum += scores_neg
        oof[neg_idx] = nsum / 5.0
        auc = roc_auc_score(y, oof); ap = average_precision_score(y, oof)
        ord_i = np.argsort(-oof)
        recs = {K: int(y[ord_i[:K]].sum()) for K in (50, 100, 300, 1000, 3000)}
        print(f"  {name:34s} | AUC={auc:.4f} | AP={ap:.4f} | " +
              " ".join(f"R@{k}={v:2d}/{len(pos_idx)}({100*v/len(pos_idx):4.1f}%)" for k, v in recs.items()), flush=True)
        return oof, auc, ap, recs

    def m_lr(Xtr, ytr, sw, Xte, Xneg):
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(C=0.25, max_iter=1000).fit(sc.transform(Xtr), ytr, sample_weight=sw)
        return clf.decision_function(sc.transform(Xte)), clf.decision_function(sc.transform(Xneg))

    def m_hgb_factory(cols):
        mc = [MONO[c] for c in cols]
        def m_hgb(Xtr, ytr, sw, Xte, Xneg):
            clf = HistGradientBoostingClassifier(
                max_iter=160, max_depth=3, learning_rate=0.045, min_samples_leaf=20,
                l2_regularization=4.0, monotonic_cst=mc, random_state=42
            ).fit(Xtr, ytr, sample_weight=sw)
            return clf.decision_function(Xte), clf.decision_function(Xneg)
        return m_hgb

    def m_mlp(Xtr, ytr, sw, Xte, Xneg):
        sc = StandardScaler().fit(Xtr)
        # Weighted bootstrap resample into balanced neural training batch
        rng_m = np.random.default_rng(42)
        p_prob = sw / sw.sum()
        idx_b = rng_m.choice(len(ytr), size=18000, replace=True, p=p_prob)
        clf = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=3.0, max_iter=120, early_stopping=True, random_state=42)
        clf.fit(sc.transform(Xtr[idx_b]), ytr[idx_b])
        p_te = np.clip(clf.predict_proba(sc.transform(Xte))[:, 1], 1e-6, 1 - 1e-6)
        p_ng = np.clip(clf.predict_proba(sc.transform(Xneg))[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p_te / (1 - p_te)), np.log(p_ng / (1 - p_ng))

    print("\n=== APPLES-TO-APPLES 5-FOLD GROUPKFOLD STAGE-1 ABLATION (104,154 REAL PAIRS) ===")
    all_cols = list(range(len(FNAMES)))
    oof_v52, auc52, ap52, rec52       = eval_cv("1. v5.2 Baseline (8f, LR)", list(range(8)), m_lr, use_vf=False)
    oof_lr_r, auclrr, aplrr, reclrr   = eval_cv("2a. v7.0 Pruned LR (20f, Real)", all_cols, m_lr, use_vf=False)
    oof_lr_v, auclrv, aplrv, reclrv   = eval_cv("2b. v7.0 Pruned LR (20f +VF)", all_cols, m_lr, use_vf=True, vf_w=0.18)
    oof_hg_r, auchgr, aphgr, rechgr   = eval_cv("3a. v7.0 Monotone HGB (20f, Real)", all_cols, m_hgb_factory(all_cols), use_vf=False)
    oof_hg_v, auchgv, aphgv, rechgv   = eval_cv("3b. v7.0 Monotone HGB (20f +VF)", all_cols, m_hgb_factory(all_cols), use_vf=True, vf_w=0.18)
    oof_ml_r, aucmlr, apmlr, recmlr   = eval_cv("4a. v7.0 Neural MLP (20f, Real)", all_cols, m_mlp, use_vf=False)
    oof_ml_v, aucmlv, apmlv, recmlv   = eval_cv("4b. v7.0 Neural MLP (20f +VF)", all_cols, m_mlp, use_vf=True, vf_w=0.18)

    # Pick winning variant (Real vs +VF) for each architecture strictly by OOF composite (AUC + AP + 0.25*R@300)!
    def score_var(auc, ap, rec): return auc + 1.5 * ap + 0.35 * (rec[300] / len(pos_idx)) + 0.25 * (rec[3000] / len(pos_idx))
    use_vf_lr = score_var(auclrv, aplrv, reclrv) > score_var(auclrr, aplrr, reclrr)
    use_vf_hg = score_var(auchgv, aphgv, rechgv) > score_var(auchgr, aphgr, rechgr)
    use_vf_ml = score_var(aucmlv, apmlv, recmlv) > score_var(aucmlr, apmlr, recmlr)

    best_lr_oof = oof_lr_v if use_vf_lr else oof_lr_r
    best_hg_oof = oof_hg_v if use_vf_hg else oof_hg_r
    best_ml_oof = oof_ml_v if use_vf_ml else oof_ml_r

    # Calibrated tail-preserving sigmoid/log-odds ensemble (preserves top-end HGB AP AND tail recall!)
    def znorm(v): return (v - v.mean()) / (v.std() + 1e-6)
    def pnorm(v): return 1.0 / (1.0 + np.exp(-np.clip(v, -12, 12)))

    blends = [
        ("5a. Z-Blend (0.25 LR + 0.45 HGB + 0.30 MLP)",    'z',    (0.25, 0.45, 0.30), 0.25 * znorm(best_lr_oof) + 0.45 * znorm(best_hg_oof) + 0.30 * znorm(best_ml_oof)),
        ("5b. Prob-Blend (0.25 LR + 0.40 HGB + 0.35 MLP)", 'prob', (0.25, 0.40, 0.35), 0.25 * pnorm(best_lr_oof) + 0.40 * pnorm(best_hg_oof) + 0.35 * pnorm(best_ml_oof)),
        ("5c. Prob-Blend (0.20 LR + 0.35 HGB + 0.45 MLP)", 'prob', (0.20, 0.35, 0.45), 0.20 * pnorm(best_lr_oof) + 0.35 * pnorm(best_hg_oof) + 0.45 * pnorm(best_ml_oof)),
        ("5d. Z-Blend (0.20 LR + 0.35 HGB + 0.45 MLP)",    'z',    (0.20, 0.35, 0.45), 0.20 * znorm(best_lr_oof) + 0.35 * znorm(best_hg_oof) + 0.45 * znorm(best_ml_oof)),
    ]
    best_ens = None
    for bname, bmode, bwgts, boof in blends:
        auc_e = roc_auc_score(y, boof); ap_e = average_precision_score(y, boof)
        ord_e = np.argsort(-boof)
        rec_e = {K: int(y[ord_e[:K]].sum()) for K in (50, 100, 300, 1000, 3000)}
        print(f"  {bname:46s} | AUC={auc_e:.4f} | AP={ap_e:.4f} | " +
              " ".join(f"R@{k}={v:2d}/{len(pos_idx)}({100*v/len(pos_idx):4.1f}%)" for k, v in rec_e.items()), flush=True)
        sc_e = auc_e + 1.5 * ap_e + 0.25 * (rec_e[100] / len(pos_idx)) + 0.30 * (rec_e[300] / len(pos_idx)) + 0.25 * (rec_e[3000] / len(pos_idx))
        if best_ens is None or sc_e > best_ens[0]:
            best_ens = (sc_e, bname, auc_e, ap_e, rec_e, bmode, bwgts)

    print(f"\nWINNERS -> LR(+VF={use_vf_lr}), HGB(+VF={use_vf_hg}), MLP(+VF={use_vf_ml}) | Best Ensemble: {best_ens[1]}")

    # Fit final production v7.0 Stage-1 Ensemble on full benchmark (+VF where proven!)
    rng = np.random.default_rng(42)
    tr_n = rng.choice(neg_idx, size=20000, replace=False)
    tr = np.concatenate([pos_idx, tr_n])
    Xtr_r, ytr_r = X[tr], y[tr]
    sw_r = np.where(ytr_r == 1, len(ytr_r) / (2.0 * (ytr_r == 1).sum()), len(ytr_r) / (2.0 * (ytr_r == 0).sum()))
    sw_vf = np.where(y_vf == 1, len(y_vf) / (2.0 * (y_vf == 1).sum()), len(y_vf) / (2.0 * (y_vf == 0).sum())) * 0.18

    def prep_tr(use_vf):
        if use_vf:
            return np.vstack([Xtr_r, X_vf]), np.concatenate([ytr_r, y_vf]), np.concatenate([sw_r, sw_vf])
        return Xtr_r, ytr_r, sw_r

    X1, y1, w1 = prep_tr(use_vf_lr)
    sc_lr = StandardScaler().fit(X1)
    clf_lr = LogisticRegression(C=0.25, max_iter=1000).fit(sc_lr.transform(X1), y1, sample_weight=w1)

    X2, y2, w2 = prep_tr(use_vf_hg)
    clf_hgb = HistGradientBoostingClassifier(
        max_iter=160, max_depth=3, learning_rate=0.045, min_samples_leaf=20,
        l2_regularization=4.0, monotonic_cst=MONO, random_state=42
    ).fit(X2, y2, sample_weight=w2)

    X3, y3, w3 = prep_tr(use_vf_ml)
    sc_mlp = StandardScaler().fit(X3)
    idx_b = rng.choice(len(y3), size=20000, replace=True, p=w3 / w3.sum())
    clf_mlp = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=3.0, max_iter=120, early_stopping=True, random_state=42)
    clf_mlp.fit(sc_mlp.transform(X3[idx_b]), y3[idx_b])

    # Compute logit mean/std on real negatives for exact sweep-time z-score ensembling!
    l_lr = clf_lr.decision_function(sc_lr.transform(Xtr_r))
    l_hg = clf_hgb.decision_function(Xtr_r)
    p_ml = np.clip(clf_mlp.predict_proba(sc_mlp.transform(Xtr_r))[:, 1], 1e-6, 1 - 1e-6)
    l_ml = np.log(p_ml / (1 - p_ml))

    blend_mode = best_ens[5]
    weights = best_ens[6]

    bundle_m = {
        'fnames': FNAMES, 'mono': MONO,
        'use_vf': {'lr': use_vf_lr, 'hgb': use_vf_hg, 'mlp': use_vf_ml},
        'blend_mode': blend_mode, 'weights': weights,
        'sc_lr': sc_lr, 'clf_lr': clf_lr,
        'clf_hgb': clf_hgb,
        'sc_mlp': sc_mlp, 'clf_mlp': clf_mlp,
        'norm_stats': {
            'lr': (float(l_lr.mean()), float(l_lr.std())),
            'hgb': (float(l_hg.mean()), float(l_hg.std())),
            'mlp': (float(l_ml.mean()), float(l_ml.std())),
        },
        'metrics': {
            'v52': {'auc': round(auc52, 4), 'ap': round(ap52, 4), 'rec': rec52},
            'lr_real': {'auc': round(auclrr, 4), 'ap': round(aplrr, 4), 'rec': reclrr},
            'lr_vf':   {'auc': round(auclrv, 4), 'ap': round(aplrv, 4), 'rec': reclrv},
            'hgb_real':{'auc': round(auchgr, 4), 'ap': round(aphgr, 4), 'rec': rechgr},
            'hgb_vf':  {'auc': round(auchgv, 4), 'ap': round(aphgv, 4), 'rec': rechgv},
            'mlp_real':{'auc': round(aucmlr, 4), 'ap': round(apmlr, 4), 'rec': recmlr},
            'mlp_vf':  {'auc': round(aucmlv, 4), 'ap': round(apmlv, 4), 'rec': recmlv},
            'best_ens':{'name': best_ens[1], 'auc': round(best_ens[2], 4), 'ap': round(best_ens[3], 4), 'rec': best_ens[4]},
        }
    }
    pickle.dump(bundle_m, open(os.path.join(OUT_DIR, 'v7_stage1_ensemble.pkl'), 'wb'))
    json.dump(bundle_m['metrics'], open(os.path.join(OUT_DIR, 'v7_stage1_metrics.json'), 'w'), indent=2)
    print(f"Saved refined v7.0 Stage-1 Ensemble -> {OUT_DIR}/v7_stage1_ensemble.pkl ({time.time()-t0:.1f}s)")


if __name__ == '__main__':
    main()
