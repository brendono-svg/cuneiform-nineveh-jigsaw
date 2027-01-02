#!/usr/bin/env python3
"""
Find fragments that sit side by side, from text alone.

If A is the left piece and B the right piece, each broken line of A should run on into a line of B at one
constant offset. For every offset we add up, line by line, how much more likely B's first sign is after A's
last two signs than it is by chance, using sign sequences preserved elsewhere in the corpus. A sign split by
the break itself (K.4497 nu-bar-r[e / K.15968 r]e-da) is the strongest case.

  python engine/text_joins/broken_lines.py      every fragment -> work/broken_lines_candidates.json
  python engine/text_joins/rank_joins.py        re-rank, test on known joins -> results/text_joins/

Blind to pieces that sit one above the other: they share no line.
"""
import json
import os
import sqlite3
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jigsaw_paths import DATA_DIR, WORK_DIR  # noqa: E402
import numpy as np  # noqa: E402
from scipy import sparse  # noqa: E402
from common import load_ebl_cache  # noqa: E402
from lines import parse_atf  # noqa: E402

PAD = 24                 # lines per segment are cut to this, so neighbouring segments never mix
K2, K3 = 4.0, 2.0        # back-off strength: bigram -> unigram, trigram -> bigram
CLIP = (-1.2, 7.0)
G = {}


def load_corpus():
    c = sqlite3.connect(os.path.join(DATA_DIR, 'kuyunjik.sqlite'))
    return {f: parse_atf(a) for f, a in c.execute('SELECT id, atf FROM fragments')}


def known_joins(docs, ebl=None):
    """Touching pairs from eBL's join lists where both pieces have their own text; drops records that repeat the whole tablet."""
    words = {}

    def signs(f):
        if f not in words:
            words[f] = Counter(' '.join(t[0] for t in ln['signs']) for ln in docs[f] if ln and len(ln['signs']) >= 3)
        return words[f]
    pairs, group = set(), {}
    for r in (ebl or load_ebl_cache()).values():
        for g in r.get('joins', []):
            m = sorted(x for x in g if x in docs)
            for i, a in enumerate(m):
                group[a] = m[0]
                for b in m[i + 1:]:
                    if sum((signs(a) & signs(b)).values()) < 2:
                        pairs.add((a, b))
    return sorted(pairs), group


def build(docs, exclude=()):
    """Sign statistics (without `exclude`) and a flat array of every line in the corpus."""
    vocab = Counter(t[0] for d in docs.values() for ln in d if ln for t in ln['signs'] if t[1] != 'x')
    vocab = {s: i for i, (s, n) in enumerate(x for x in vocab.most_common() if x[1] >= 3)}
    V = len(vocab)
    uni, bi, tri = np.ones(V), Counter(), Counter()
    for f, d in docs.items():
        if f in exclude:
            continue
        seen = set()
        for ln in d:
            if not ln:
                continue
            s = [vocab.get(t[0], -1) if t[1] == 'full' else -1 for t in ln['signs']]
            for i, v in enumerate(s):
                if v >= 0:
                    uni[v] += 1
                    if i and s[i - 1] >= 0:
                        seen.add((s[i - 1], v))
                        if i > 1 and s[i - 2] >= 0:
                            seen.add((s[i - 2], s[i - 1], v))
        for k in seen:                                   # count fragments, not repeats inside one
            (bi if len(k) == 2 else tri)[k] += 1
    P1 = uni / uni.sum()
    k = np.array(list(bi)); v = np.array(list(bi.values()), float)
    C2 = sparse.csr_matrix((v, (k[:, 0], k[:, 1])), shape=(V, V))
    T = {}
    for (a, b, c), n in tri.items():
        T.setdefault((a, b), []).append((c, n))
    segs, owner = [], []
    for f, d in docs.items():
        seg = []
        for ln in d + [None]:
            if ln is not None:
                seg.append(ln)
            elif seg:
                segs += [seg[i:i + PAD] for i in range(0, len(seg), PAD)]
                owner += [f] * (1 + (len(seg) - 1) // PAD)
                seg = []
    size = sum(len(s) + PAD for s in segs)
    head, part, cut, open_l, rule, real = (np.zeros(size, t) for t in (np.int32, bool, bool, bool, bool, bool))
    head[:] = V
    start, p = [], 0
    for s in segs:
        start.append(p)
        for i, ln in enumerate(s):
            real[p + i], rule[p + i], open_l[p + i] = True, ln['rule'], ln['left']
            if ln['signs'] and ln['signs'][0][1] != 'x':
                head[p + i] = vocab.get(ln['signs'][0][0], V)
                part[p + i], cut[p + i] = ln['signs'][0][1] == 'part', ln['cut_left']
        p += len(s) + PAD
    G.update(vocab=vocab, V=V, P1=P1, C2=C2, T=T, segs=segs, owner=np.array(owner), start=np.array(start), size=size,
             head=head, part=part, cut=cut, open_l=open_l, rule=rule, real=real,
             rule_rate=float(rule.sum() / real.sum()), ids=list(docs))


def score_left(seg):
    """Best total over offsets for every segment B, with `seg` on the left. -> (score, offset, n informative lines)"""
    V, n = G['V'], len(seg)
    S = np.zeros(G['size'] + n, np.float32)
    N = np.zeros(G['size'] + n, np.int16)
    r = G['rule_rate']
    for i, ln in enumerate(seg):
        row = np.zeros(G['size'], np.float32)
        s = ln['signs']
        t1 = G['vocab'].get(s[-1][0], -1) if s and s[-1][1] != 'x' else -1
        if t1 >= 0 and ln['right']:
            c = np.asarray(G['C2'][t1].todense()).ravel()
            p = (c + K2 * G['P1']) / (c.sum() + K2)
            t2 = G['vocab'].get(s[-2][0], -1) if len(s) > 1 and s[-2][1] != 'x' else -1
            tri = G['T'].get((t2, t1))
            if tri:
                q = K3 * p
                for k, m in tri:
                    q[k] += m
                p = q / (sum(m for _, m in tri) + K3)
            llr = np.append(np.clip(np.log(p / G['P1']), *CLIP), 0).astype(np.float32)
            known = (G['head'] < V) & G['open_l']
            row = np.where(known, llr[G['head']], 0)
            row += np.where(known, np.where(G['cut'] == ln['cut_right'], 0.4, -0.8), 0)
            if s[-1][1] == 'part':
                same = G['part'] & (G['head'] == t1)
                row[same] = min(CLIP[1], np.log(0.5 / G['P1'][t1]))
            N[n - 1 - i:n - 1 - i + G['size']] += known
        elif s and not ln['right']:
            row[G['head'] < V] = -2.0                  # A's line is complete, yet B has text there
        row += np.where(G['real'], np.where(G['rule'] == ln['rule'], np.log((1 - r) / (r * r + (1 - r) ** 2)) * 0.5
                                            if not ln['rule'] else np.log(0.7 / r), -1.0), 0)
        S[n - 1 - i:n - 1 - i + G['size']] += row
    S[N < 2] = -99
    st = G['start']
    # offsets for segment k live in [start, start + len + n - 1); PAD keeps the next segment out
    best = np.maximum.reduceat(S, np.minimum(st, len(S) - 1))
    return best


def score_fragment(f):
    """Best score of f as the LEFT piece against every fragment as the right piece."""
    out = np.full(len(G['ids']), -99, np.float32)
    for k in np.where(G['owner'] == f)[0]:
        seg = G['segs'][k]
        if sum(bool(ln['signs']) for ln in seg) >= 2:
            np.maximum.at(out, G['own_idx'], score_left(seg) - np.log(len(seg)) * 0.5)
    return f, out


def top_candidates(f, k=100):
    """The k best right-hand partners of f, with f's own 100th-best score as its background level."""
    _, row = score_fragment(f)
    row[G['idx'][f]] = -99
    j = np.argpartition(-row, k)[:k]
    j = j[np.argsort(-row[j])]
    return f, [(G['ids'][x], round(float(row[x]), 2)) for x in j if row[x] > 3]


def main():
    docs = load_corpus()
    pairs, group = known_joins(docs)
    print(f'{len(docs)} fragments; {len(pairs)} known touching pairs in {len(set(group[a] for a, _ in pairs))} tablets', flush=True)
    build(docs, exclude=set(group))             # sign statistics never see a known joined tablet
    G['idx'] = {f: i for i, f in enumerate(G['ids'])}
    G['own_idx'] = np.array([G['idx'][f] for f in G['owner']])
    out = {}
    with ProcessPoolExecutor(4) as ex:
        for n, (f, c) in enumerate(ex.map(top_candidates, G['ids'], chunksize=16)):
            out[f] = c
            if n % 3000 == 0:
                print(n, flush=True)
    os.makedirs(WORK_DIR, exist_ok=True)
    json.dump({'candidates': out, 'pairs': pairs, 'group': group}, open(os.path.join(WORK_DIR, 'broken_lines_candidates.json'), 'w'))


if __name__ == '__main__':
    main()
