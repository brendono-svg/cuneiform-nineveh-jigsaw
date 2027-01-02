#!/usr/bin/env python3
"""
Join search from text alone: candidates from broken_lines.py, placement.py and similar-text neighbours, re-ranked
by a small model. No photographs, no edge fitting, no museum numbers.

  python engine/text_joins/rank_joins.py --test    only the test, nothing saved (~2 min)
  ... --test --neural                              also test the scores from neural.py (they have not helped so far)
  python engine/text_joins/rank_joins.py    -> results/text_joins/join_metrics.json, join_shortlist.json

Test: eBL's known touching joins, five folds split by whole tablet. A candidate counts as wrong if eBL does not
list it, so a real but undiscovered join would be scored as an error.
"""
import functools
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jigsaw_paths import RESULTS_DIR, WORK_DIR  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
import broken_lines as B  # noqa: E402
import checks  # noqa: E402
from placement import PLACE_F  # noqa: E402

OUT = os.path.join(RESULTS_DIR, 'text_joins')
K_LINES, K_TEXT = 30, 20
LINE_F = ['raw', 'margin', 'distinct', 'strong', 'against', 'best_line', 'split_sign', 'rule_yes', 'rule_no', 'conflict', 'n_aligned', 'distinct_strong', 'echo', 'overlap']
TEXT_F = ['cos1', 'cos3', 'len_min', 'len_max', 'run', 'common3']
RANK_F = ['line_rank_best', 'line_rank_worst', 'text_rank_best', 'text_rank_worst']
THIRD_F = ['third_lines', 'third_weight', 'third_any']      # does one other tablet preserve these lines straight across the break?
NEURAL_F = ['n_line', 'n_line_back', 'n_same', 'n_margin', 'n_rank_best', 'n_rank_worst', 'n_same_rank_best', 'n_same_rank_worst']
FEATS = LINE_F + TEXT_F + RANK_F + THIRD_F + PLACE_F + ['p_rank']
K_NEURAL, K_PLACE, N_TREES = 15, 20, 5
MAX_GAP = 12
S = {}


@functools.lru_cache(maxsize=400000)
def llr(t2, t1, h):
    G = B.G
    lo, hi = G['C2'].indptr[t1], G['C2'].indptr[t1 + 1]
    row, val = G['C2'].indices[lo:hi], G['C2'].data[lo:hi]
    c = float(val[row == h].sum())
    p = (c + B.K2 * G['P1'][h]) / (float(val.sum()) + B.K2)
    tri = G['T'].get((t2, t1))
    if tri:
        p = (sum(m for k, m in tri if k == h) + B.K3 * p) / (sum(m for _, m in tri) + B.K3)
    return min(B.CLIP[1], max(B.CLIP[0], math.log(p / G['P1'][h])))


def ends(f):
    """Per segment: (tail, head, ruling) of every line, as vocabulary numbers."""
    v, out = B.G['vocab'], []
    for k in S['seg_of'].get(f, ()):
        seg = []
        for ln in B.G['segs'][k]:
            s = ln['signs']
            if not s:
                seg.append((None, None, ln['rule'], ()))
                continue
            t = (v.get(s[-2][0], -1) if len(s) > 1 and s[-2][1] != 'x' else -1, v.get(s[-1][0], -1) if s[-1][1] != 'x' else -1,
                 ln['right'], ln['cut_right'], s[-1][1] == 'part')
            h = (v.get(s[0][0], -1) if s[0][1] != 'x' else -1, ln['left'], ln['cut_left'], s[0][1] == 'part')
            seg.append((t, h, ln['rule'], tuple(v.get(q[0], -1) for q in s if q[1] != 'x')))
        out.append(seg)
    return out


def align(a, b):
    """Evidence at the best offset with a on the left. None if no two lines can be compared."""
    best = None
    for sa in S['ends'][a]:
        for sb in S['ends'][b]:
            for d in range(-len(sa) + 2, len(sb) - 1):
                tot, seen = 0.0, {}
                strong = against = split = ry = rn = conflict = n = echo = over = 0
                for i, (t, _, ra, wa) in enumerate(sa):
                    if not 0 <= i + d < len(sb):
                        continue
                    _, h, rb, wb = sb[i + d]
                    if ra or rb:
                        ry, rn = ry + (ra and rb), rn + (ra != rb)
                    if not t or not h or h[0] < 0:
                        continue
                    if not t[2] or not h[1]:
                        conflict += 1
                        continue
                    if t[1] < 0:
                        continue
                    n += 1
                    # the right piece starts with signs the left piece already has: the same text twice, not its continuation
                    echo += len(wb) > 1 and wb[:2] in set(zip(wa, wa[1:]))
                    if t[4] and h[3] and t[1] == h[0]:
                        x, split = min(B.CLIP[1], math.log(.5 / B.G['P1'][h[0]])), split + 1
                    else:
                        x = llr(t[0], t[1], h[0]) + (.4 if t[3] == h[2] else -.8)
                    # both pieces preserve the same two or more signs at the break: two copies, not two halves
                    over += any(wa[-k:] == wb[:k] for k in range(2, min(len(wa), len(wb), 6) + 1))
                    tot += x
                    strong, against = strong + (x > 1.5), against + (x < -.5)
                    seen[(t[1], h[0])] = max(x, seen.get((t[1], h[0]), -9))
                score = tot + 1.2 * ry - rn - 2 * conflict
                if n >= 2 and (best is None or score > best[0]):
                    best = (score, sum(seen.values()), strong, against, max(seen.values()), split, ry, rn, conflict, n,
                            sum(v > 1.5 for v in seen.values()), echo, over, (sa, sb), d)
    return best


def index_passages(docs, group):
    """Where every pair of neighbouring signs occurs, so a third tablet can be looked up. S['where'][(sign, sign)] -> [(tablet, line, place)]"""
    v, S['rows'], S['where'] = B.G['vocab'], [], {}
    for f, lines in docs.items():
        for ln in lines:
            if not ln or len(ln['signs']) < 3:
                continue
            row = [v.get(t[0], -1) if t[1] != 'x' else -1 for t in ln['signs']]
            for i, key in enumerate(zip(row, row[1:])):
                if min(key) >= 0:
                    S['where'].setdefault(key, []).append((group.get(f, f), len(S['rows']), i))
            S['rows'].append(row)
    S['n_tablets'] = len({group.get(f, f) for f in docs})
    S['tablet_of'] = group


@functools.lru_cache(maxsize=400000)
def tablets_reading(t2, t1, h1, h2, shared):
    """Tablets that preserve the end of the left line and, soon after, the start of the right line."""
    found = set()
    for tab, k, i in S['where'].get((t2, t1), ()):
        if tab in found:
            continue
        row = S['rows'][k]
        for j in ((i + 1,) if shared else range(i + 2, min(i + 3 + MAX_GAP, len(row) - 1))):
            if row[j:j + 2] == [h1, h2]:
                found.add(tab)
                break
            if row[j] < 0:
                break
    return frozenset(found)


def third_tablet(a, b, d, sa, sb):
    """-> most different lines bridged by one other tablet, their summed rarity, and how many lines any tablet bridges."""
    own, per, done = {S['tablet_of'].get(a, a), S['tablet_of'].get(b, b)}, {}, set()
    for i, (t, _, _, _) in enumerate(sa):
        if not 0 <= i + d < len(sb):
            continue
        _, h, _, wb = sb[i + d]
        if not t or not h or min(t[0], t[1], h[0]) < 0 or len(wb) < 2 or not t[2] or not h[1]:
            continue
        key = (t[0], t[1], h[0], wb[1], t[1] == h[0] and t[4] and h[3])
        if key in done:
            continue
        done.add(key)
        tabs = tablets_reading(*key) - own
        for tab in tabs:
            per.setdefault(tab, []).append(math.log(S['n_tablets'] / len(tabs)))
    if not per:
        return 0, 0.0, 0
    top = max(per.values(), key=sum)
    return len(top), sum(top), len({k for k in done if tablets_reading(*k) - own})


class Neural:
    """Scores from neural.py for any pair: do the lines run on, and do the pieces read like one tablet?"""

    def __init__(self, ids):
        info = json.load(open(os.path.join(WORK_DIR, 'neural_ids.json')))
        assert info['ids'] == ids, 'run neural.py search again'
        self.M = np.load(os.path.join(WORK_DIR, 'neural_lines.npy'))
        self.Z = np.load(os.path.join(WORK_DIR, 'neural_topic.npy')).astype(np.float32)
        n, k, w = len(ids), 200, info['topic_scale']
        self.row, self.col, self.top = {}, {}, {}
        self.floor = np.zeros(n, np.float32)
        col_v, col_i = np.full((k, n), -1e9, np.float32), np.zeros((k, n), np.int32)
        for lo in range(0, n, 1000):
            C = self.Z[lo:lo + 1000] @ self.Z.T
            at = np.arange(len(C))
            C[at, at + lo] = -9
            F = self.M[lo:lo + 1000].astype(np.float32) + w * C
            for D, out in ((F, self.row), (C, self.top)):
                j = np.argpartition(-D, k, axis=1)[:, :k]
                j = np.take_along_axis(j, np.argsort(-np.take_along_axis(D, j, 1), 1), 1)
                out.update({(lo + i, int(x)): r for i in at for r, x in enumerate(j[i])})
                if out is self.row:
                    self.floor[lo:lo + 1000] = D[at, j[:, 50]]
            V, I = np.vstack([col_v, F]), np.vstack([col_i, np.repeat((at + lo)[:, None], n, 1).astype(np.int32)])
            j = np.argpartition(-V, k, axis=0)[:k]
            col_v, col_i = np.take_along_axis(V, j, 0), np.take_along_axis(I, j, 0)
        o = np.argsort(-col_v, 0)
        col_i = np.take_along_axis(col_i, o, 0)
        self.col = {(int(col_i[r, c]), c): r for r in range(k) for c in range(n)}
        self.w = w

    def candidates(self):
        return {(min(p), max(p)) for d, k in ((self.row, K_NEURAL), (self.col, K_NEURAL), (self.top, K_TEXT)) for p, r in d.items() if r < k and p[0] != p[1]}

    def features(self, a, b):
        c = float(self.Z[a] @ self.Z[b])
        u, v = float(self.M[a, b]), float(self.M[b, a])
        x, y = (a, b) if u >= v else (b, a)
        f = lambda d, p: math.log1p(d.get(p, 400))                                            # noqa: E731
        return (max(u, v, -12), max(min(u, v), -12), c, max(-15, max(u, v) + self.w * c - float(self.floor[x])), *sorted((f(self.row, (x, y)), f(self.col, (x, y)))),
                *sorted((f(self.top, (a, b)), f(self.top, (b, a)))))


def placements():
    """Evidence from placement.py by pair, each with its best rank among the fragment's own placements."""
    place = {tuple(k.split('|')): v for k, v in json.load(open(os.path.join(WORK_DIR, 'placement.json'))).items()}
    per, rank = {}, {}
    for (a, b), (side, sure, over, gap, _) in place.items():
        v = sure * (1 + .5 * side) - 8 * over - (.3 * min(gap, 60) if side < 2 else 0)
        per.setdefault(a, []).append((v, (a, b)))
        per.setdefault(b, []).append((v, (a, b)))
    for c in per.values():
        for k, (_, p) in enumerate(sorted(c, reverse=True)):
            rank[p] = min(k, rank.get(p, 999))
    return {p: (*v, math.log1p(rank[p])) for p, v in place.items()}


def longest_run(x, y):
    """Longest run of signs preserved on both: copies of one text share long runs, joining pieces do not."""
    best, prev = 0, {}
    pos = {}
    for j, t in enumerate(y):
        pos.setdefault(t, []).append(j)
    for t in x:
        cur = {}
        for j in pos.get(t, ()):
            cur[j] = prev.get(j - 1, 0) + 1
            best = max(best, cur[j])
        prev = cur
    return best


def features(pair):
    a, b = pair
    row = []
    opts = []
    for x, y in ((a, b), (b, a)):
        e = align(x, y)
        if e:
            opts.append((e[0], x, e))
    if opts:
        _, left, e = max(opts, key=lambda o: o[0])
        raw = S['raw'].get((left, b if left == a else a), 0.0)
        row = [raw, raw - S['floor'][left], *e[1:13]]
        third = third_tablet(left, b if left == a else a, e[-1], *e[-2])
    else:
        left, row, third = None, [0.0] * len(LINE_F), (0, 0.0, 0)
    sa, sb = S['signs'][a], S['signs'][b]
    ta, tb = set(zip(sa, sa[1:], sa[2:])), set(zip(sb, sb[1:], sb[2:]))
    row += [S['cos'][pair][0], S['cos'][pair][1], math.log1p(min(len(sa), len(sb))), math.log1p(max(len(sa), len(sb))),
            longest_run(sa[:400], sb[:400]), len(ta & tb) / (1 + min(len(ta), len(tb)))]
    return row, left, third


def fit(X, y):
    w = np.where(y == 1, 0.5 * len(y) / max(1, y.sum()), 1.0)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    lr.fit(X, y, logisticregression__sample_weight=np.sqrt(w))
    trees = []
    rng = np.random.default_rng(0)
    for k in range(N_TREES):            # a few hundred known joins leave a single model noisy, so average several
        use = (y == 1) | (rng.random(len(y)) < .5)
        trees.append(HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=.05, min_samples_leaf=30, l2_regularization=5, max_features=.5, random_state=k)
                     .fit(X[use], y[use], sample_weight=np.sqrt(w[use])))
    return [lr], trees


def predict(m, X):
    logit = lambda k: (lambda p: np.log(p / (1 - p)))(np.clip(k.predict_proba(X)[:, 1], 1e-7, 1 - 1e-7))      # noqa: E731
    return sum(np.mean([logit(k) for k in part], 0) for part in m) / 2


def evaluate(name, P, y, s, pairs, group):
    """Two questions: how pure is the top of the list, and where does each fragment's true partner rank?"""
    o = np.argsort(-s)
    hit = y[o] == 1
    per = {}
    for (a, b), v, t in zip(P, s, y):
        for f in (a, b):
            if f in group:
                per.setdefault(f, []).append((v, t))
    first = sum(max(v)[1] for v in per.values())
    top10 = sum(any(t for _, t in sorted(v, reverse=True)[:10]) for v in per.values())
    r = {'joins_among_candidates': int(y.sum()), 'joins_known': len(pairs), 'correct_in_top': {str(k): int(hit[:k].sum()) for k in (10, 20, 50, 100, 200)},
         'fragments_tested': len(per), 'fragments_with_partner_first': int(first), 'fragments_with_partner_in_top10': int(top10)}
    print(f'  {name:22s}', json.dumps(r), flush=True)
    return r


def main():
    docs = B.load_corpus()
    C = json.load(open(os.path.join(WORK_DIR, 'broken_lines_candidates.json')))
    pairs, group = {tuple(p) for p in C['pairs']}, C['group']
    B.build(docs, exclude=set(group))
    ids = list(docs)
    S['signs'] = {f: [t[0] for ln in d if ln for t in ln['signs'] if t[1] != 'x'] for f, d in docs.items()}
    S['seg_of'] = {}
    for k, f in enumerate(B.G['owner']):
        S['seg_of'].setdefault(str(f), []).append(k)
    S['ends'] = {f: ends(f) for f in ids}
    index_passages(docs, group)
    S['raw'] = {(a, b): s for a, c in C['candidates'].items() for b, s in c}
    S['floor'] = {a: (c[-1][1] if c else 0.0) for a, c in C['candidates'].items()}
    texts = [' '.join(S['signs'][f]) for f in ids]
    X1, X3 = (TfidfVectorizer(token_pattern=r'\S+', ngram_range=r, min_df=2, max_df=.2, sublinear_tf=True, lowercase=False, dtype=np.float32)
              .fit_transform(texts) for r in ((1, 2), (3, 3)))
    line_rank, text_rank = {}, {}
    for a, c in C['candidates'].items():
        for k, (b, _) in enumerate(c):
            line_rank[a, b] = k
    cand = {tuple(sorted((a, b))) for a, c in C['candidates'].items() for b, _ in c[:K_LINES]}
    for lo in range(0, len(ids), 1000):
        D = np.asarray((X1[lo:lo + 1000] @ X1.T).todense())
        D[np.arange(len(D)), np.arange(lo, lo + len(D))] = 0
        for i, js in enumerate(np.argpartition(-D, 100, axis=1)[:, :100]):
            js = [j for j in js[np.argsort(-D[i, js])] if D[i, j] > .05]
            text_rank.update({(ids[lo + i], ids[j]): k for k, j in enumerate(js)})
            cand |= {tuple(sorted((ids[lo + i], ids[j]))) for j in js[:K_TEXT]}
    print(f'{len(cand)} candidate pairs from broken lines and similar text', flush=True)
    use_neural = '--neural' in sys.argv
    N = Neural(ids) if use_neural else None
    cand |= {tuple(sorted((ids[a], ids[b]))) for a, b in (N.candidates() if N else ())}
    placed = placements()
    cand |= {p for p, v in placed.items() if v[-1] < math.log1p(K_PLACE)}
    # different members of one joined tablet that are not listed as touching are neither right nor wrong
    P = sorted(p for p in cand if p in pairs or group.get(p[0], p[0]) != group.get(p[1], p[1]))
    if '--test' in sys.argv:                  # only the pairs that touch a known joined tablet: quick comparison of models
        P = [p for p in P if p[0] in group or p[1] in group]
    at = {f: i for i, f in enumerate(ids)}
    ia, ib = np.array([at[a] for a, _ in P]), np.array([at[b] for _, b in P])
    cos = np.stack([np.concatenate([np.asarray(X[ia[k:k + 50000]].multiply(X[ib[k:k + 50000]]).sum(1)).ravel() for k in range(0, len(P), 50000)])
                    for X in (X1, X3)], 1)
    S['cos'] = {p: c for p, c in zip(P, cos)}
    print(f'{len(P)} candidate pairs', flush=True)
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(features, P, chunksize=2000))
    ranks = np.array([[*sorted((math.log1p(line_rank.get((a, b), 200)), math.log1p(line_rank.get((b, a), 200)))),
                       *sorted((math.log1p(text_rank.get((a, b), 200)), math.log1p(text_rank.get((b, a), 200))))] for a, b in P])
    neural = [np.array([N.features(i, j) for i, j in zip(ia, ib)])] if N else []
    none = (0, 0, 0, 99, 0, math.log1p(999))
    X, left = np.hstack([np.array([r[0] for r in R]), ranks, np.array([r[2] for r in R]), np.array([placed.get(p, none) for p in P]), *neural]).astype(np.float32), [r[1] for r in R]
    y = np.array([p in pairs for p in P], int)
    test = np.array([p[0] in group or p[1] in group for p in P])
    print(f'{int(test.sum())} involve a known joined tablet, {y.sum()} of them real', flush=True)
    Pt, Xt, yt = [p for p, t in zip(P, test) if t], X[test], y[test]
    g = np.array([group.get(a) or group.get(b) for a, b in Pt])
    at_f = {f: k for k, f in enumerate(FEATS + (NEURAL_F if N else []))}
    sets = {'similar text only': TEXT_F + RANK_F[2:], 'broken lines only': LINE_F + ['len_min', 'len_max'] + RANK_F[:2], 'lines, text, third tablet': LINE_F + TEXT_F + RANK_F + THIRD_F, 'placement only': PLACE_F + ['p_rank', 'len_min', 'len_max'],
            'everything (the model)': FEATS}
    if '--test' in sys.argv:
        np.savez(os.path.join(WORK_DIR, 'rank_test.npz'), X=Xt, y=yt, g=g, P=np.array(Pt), feats=FEATS)
    if N:
        sets['everything + neural'] = FEATS + NEURAL_F
    out, oof = {}, {}
    for name, cols in sets.items():
        cols = [at_f[c] for c in cols]
        s = np.zeros(len(yt))
        for tr, te in GroupKFold(5).split(Xt, groups=g):
            s[te] = predict(fit(Xt[tr][:, cols], yt[tr]), Xt[te][:, cols])
        oof[name], out[name] = s, evaluate(name, Pt, yt, s, pairs, group)
    if '--test' in sys.argv:
        return
    s = oof['everything (the model)']
    final = predict(fit(Xt, yt), X[~test])
    Pn = [p for p, t in zip(P, test) if not t]
    Ln = [v for v, t in zip(left, test) if not t]
    Xn = X[~test]
    # The two rankings find different joins, so the shortlist takes the best 300 of each.
    plain = [at_f[c] for c in sets['lines, text, third tablet']]
    s2, final2 = oof['lines, text, third tablet'], predict(fit(Xt[:, plain], yt), X[~test][:, plain])
    floor, floor2 = np.sort(final)[-300], np.sort(final2)[-300]
    o = [i for i in np.argsort(-final) if final[i] >= floor or final2[i] >= floor2]
    short = []
    by_left = {}
    for p, l, v in zip(P, left, X):
        if l:
            by_left.setdefault(l, []).append((float(v[0]), p[1] if l == p[0] else p[0]))
            by_left.setdefault(p[1] if l == p[0] else p[0], [])
    by_right = {}
    for l, c in by_left.items():
        for v, b in c:
            by_right.setdefault(b, []).append((v, l))

    def rivals(l, b, v):
        """Other partners on the same side that fit nearly as well. If there are any, at most one can be right."""
        return sorted({x for u, x in by_left[l] if u >= .85 * v and x != b} | {x for u, x in by_right[b] if u >= .85 * v and x != l}) if v > 0 else []
    for i in o:
        above = s >= final[i]
        e = dict(zip(FEATS, (round(float(v), 2) for v in Xn[i])))
        short.append({'a': Pn[i][0], 'b': Pn[i][1], 'left': Ln[i], 'rivals': rivals(Ln[i], Pn[i][1] if Ln[i] == Pn[i][0] else Pn[i][0], float(Xn[i][0])) if Ln[i] else [], 'score': round(float(final[i]), 2),
                      'known_joins_scoring_higher': int(yt[above].sum()), 'wrong_pairs_scoring_higher': int((1 - yt[above]).sum()), 'evidence': e})
    # How often is a pair like the ones we would publish a real join? Same score floor, same filter, on tablets with known joins.
    ok = lambda M: np.array([bool(checks.worth_reading(dict(zip(FEATS, r)))) for r in M])      # noqa: E731
    high = np.where((s >= floor) | (s2 >= floor2))[0]
    sound = [i for i, k in zip(high, ok(Xt[high])) if k and checks.problem(*Pt[i]) is None]
    short_ok = [bool(k) and checks.problem(*Pn[i]) is None for i, k in zip(o, ok(Xn[o]))]
    known = [p for p in pairs if p[0] in docs and p[1] in docs]
    failed = [checks.problem(*p) for p in known]
    standard = {'rule': checks.RULE, 'min_score': round(float(floor), 2),
                'known_tablets_pairs': len(sound), 'known_tablets_real': int(yt[sound].sum()), 'shortlist_pairs': sum(short_ok),
                'known_joins_checked': len(known), 'known_joins_wrongly_dropped': {r: failed.count(r) for r in ('different script', 'different kind of text')}}
    print('  lead standard', standard)
    os.makedirs(OUT, exist_ok=True)
    json.dump({'n_fragments': len(ids), 'n_candidates': len(P), 'n_tablets_tested': len(set(g)), 'models': out, 'lead_standard': standard}, open(os.path.join(OUT, 'join_metrics.json'), 'w'), indent=1)
    json.dump(short, open(os.path.join(OUT, 'join_shortlist.json'), 'w'), ensure_ascii=False, indent=0)
    for r in short[:15]:
        print(r['a'], r['b'], r['score'], r['known_joins_scoring_higher'], r['wrong_pairs_scoring_higher'], r['evidence'])


if __name__ == '__main__':
    main()
