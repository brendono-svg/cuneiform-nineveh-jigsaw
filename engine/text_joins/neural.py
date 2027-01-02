#!/usr/bin/env python3
"""
Neural join search. A small transformer reads a piece and gives every line two vectors: what should come after
its right end, and what should come before its left end. Two pieces fit when those vectors agree line after line
at one constant offset. A third vector, for the whole piece, says whether two pieces read like one tablet.

It learns from artificial breaks: intact lines are cut down a wandering edge, a few signs at the cut are lost,
and the model must find the other half among look-alikes. Tablets with a known join are never used for training,
so eBL's joins remain a fair test.

  python engine/text_joins/neural.py train [minutes] [seed]     -> work/neural_<seed>.pt
  python engine/text_joins/neural.py search [seed ...]          -> work/neural_lines.npy, neural_topic.npy

It does well on artificial breaks and adds almost nothing on real joins (results/text_joins/neural_test.json), so the
ranking leaves it out. `rank_joins.py --neural --test` repeats the test.

Needs PyTorch (requirements-neural.txt). CPU is enough.
"""
import json
import os
import random
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jigsaw_paths import DATA_DIR, WORK_DIR  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402
import broken_lines as B  # noqa: E402
from lines import parse_atf  # noqa: E402

PAD, UNK, MASK, LEDGE, REDGE, X = range(6)
SPECIAL = 6
MAX_LINES, MAX_SIGNS, MAX_TOK = 24, 22, 320
DAMAGE = .32                                          # chance that a break leaves the sign beside it damaged
FULL, PART = 0, 1                                     # state of a sign
CLOSED, OPEN, CUT = 2, 3, 4                           # state of a line's edge: margin, broken, broken inside a word


def simple(ln):
    """-> (signs, states, word numbers, left edge, right edge, ruling)"""
    s = ln['signs']
    edge = lambda broken, cut: CUT if broken and cut else OPEN if broken else CLOSED      # noqa: E731
    return ([t[0] for t in s], [t[1] for t in s], [t[2] for t in s],
            edge(ln['left'], ln.get('cut_left')), edge(ln['right'], ln.get('cut_right')), ln['rule'])


def segments(doc):
    """One face or column at a time, in blocks of at most MAX_LINES."""
    out, seg = [], []
    for ln in doc + [None]:
        if ln is not None:
            seg.append(simple(ln))
        elif seg:
            out += [seg[i:i + MAX_LINES] for i in range(0, len(seg), MAX_LINES)]
            seg = []
    return [s for s in out if any(ln[0] for ln in s)]


def load_other_collections(skip):
    """Texts from the rest of eBL's 2023 snapshot, for training only."""
    with open(os.path.join(DATA_DIR, 'ebl_fragments.json'), encoding='utf-8') as f:
        return {r['_id']: parse_atf(r['atf']) for r in json.load(f) if r['atf'] and r['_id'] not in skip}


def encode(piece, vocab, keep):
    """Piece -> token rows (sign, state, line, place from the left, place from the right, ruling).
    Long lines keep the signs nearest the side named in `keep`; 'both' keeps the two ends."""
    rows = []
    for n, (sg, st, _, le, re, rule) in enumerate(piece):
        ids = [X if t == 'x' else vocab.get(s, UNK) for s, t in zip(sg, st)]
        st = [PART if t == 'part' else FULL for t in st]
        m = len(ids)
        k = range(m)
        if m > MAX_SIGNS:
            k = list(k)
            k = k[-MAX_SIGNS:] if keep == 'right' else k[:MAX_SIGNS] if keep == 'left' else k[:MAX_SIGNS // 2] + k[-MAX_SIGNS // 2:]
        rows.append((LEDGE, le, n, 0, min(m + 1, 31), rule))
        rows += [(ids[i], st[i], n, min(i + 1, 31), min(m - i, 31), rule) for i in k]
        rows.append((REDGE, re, n, min(m + 1, 31), 0, rule))
    return rows


def collate(pieces, vocab, keep='both'):
    rows = [encode(p, vocab, keep) for p in pieces]
    n = max(map(len, rows))
    T = torch.zeros(len(rows), n, 6, dtype=torch.long)
    for i, r in enumerate(rows):
        T[i, :len(r)] = torch.tensor(r)
    return T


class Encoder(nn.Module):
    def __init__(self, V, d=192, layers=4, heads=6, out=96):
        super().__init__()
        self.sign, self.state = nn.Embedding(V, d, padding_idx=0), nn.Embedding(5, d)
        self.line, self.fl, self.fr, self.rule = nn.Embedding(MAX_LINES, d), nn.Embedding(32, d), nn.Embedding(32, d), nn.Embedding(2, d)
        for e in (self.sign, self.state, self.line, self.fl, self.fr, self.rule):
            nn.init.normal_(e.weight, std=.02)
        self.inp = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, heads, 3 * d, .1, 'gelu', batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.after, self.before, self.topic = nn.Linear(d, out), nn.Linear(d, out), nn.Linear(d, out)
        self.bias_a, self.bias_b = nn.Linear(d, 1), nn.Linear(d, 1)
        self.lm = nn.Linear(d, d)
        self.lm_bias = nn.Parameter(torch.zeros(V))
        self.scale = nn.Parameter(torch.tensor([.0, 2.5, 2.5]))         # line weight, topic weight beside lines, topic alone

    def forward(self, T):
        h = self.inp(self.sign(T[..., 0]) + self.state(T[..., 1]) + self.line(T[..., 2]) + self.fl(T[..., 3]) + self.fr(T[..., 4]) + self.rule(T[..., 5]))
        pad = T[..., 0] == PAD
        h = self.norm(self.tr(h, src_key_padding_mask=pad))
        mean = (h * ~pad[..., None]).sum(1) / (~pad).sum(1, keepdim=True)
        return h, F.normalize(self.topic(mean), dim=-1)

    def edges(self, T, h):
        """-> per line: (piece, line, text present?), vector and bias for 'what follows', vector and bias for 'what precedes'"""
        r, l = T[..., 0] == REDGE, T[..., 0] == LEDGE
        k = r.nonzero()
        d = self.after.out_features ** .5
        return (k[:, 0], T[..., 2][r], T[..., 3][r] > 1,
                self.after(h[r]) / d ** .5, self.bias_a(h[r])[:, 0], self.before(h[l]) / d ** .5, self.bias_b(h[l])[:, 0])


def pair_scores(m, e, topic):
    """Score of every ordered pair (left piece, right piece) in the batch, best offset soft-chosen."""
    p, ln, has, a, ba, b, bb = e
    n = len(topic)
    S = (a @ b.T + ba[:, None] + bb[None]) * (has[:, None] & has[None])
    off = ln[None] - ln[:, None] + MAX_LINES
    O = 2 * MAX_LINES
    idx = (p[:, None] * n + p[None]) * O + off
    tot = torch.zeros(n * n * O).index_add(0, idx.ravel(), S.ravel())
    cnt = torch.zeros(n * n * O).index_add(0, idx.ravel(), (has[:, None] & has[None]).float().ravel())
    tot = tot.masked_fill(cnt < 2, -1e4).view(n, n, O) * m.scale[0].exp()
    return tot, torch.logsumexp(tot, 2) - np.log(8) + m.scale[1].exp() * topic @ topic.T


# ---- artificial breaks ------------------------------------------------------------------------------------------

def crop(ln, i, j, le, re, part_l=False, part_r=False):
    sg, st, w, a, b, rule = ln
    st = list(st[i:j])
    if st and part_l and i > 0:
        st[0] = 'part'
    if st and part_r and j < len(sg):
        st[-1] = 'part'
    return (sg[i:j], st, w[i:j], a if i == 0 else le, b if j == len(ln[0]) else re, rule)


def side_cut(seg, rng):
    """Split a stretch of lines down a wandering edge -> (left piece, right piece) or None.
    Real joins are mostly a small chip against a big piece that keeps its margin and long lines, so these are too."""
    n = len(seg)
    h = min(n, rng.choice((4, 6, 8, 12, 16, 24, 24)))
    top = rng.randint(0, n - h)
    seg = seg[top:top + h]
    frac, step, slope = rng.uniform(.12, .88), rng.uniform(0, 1.2), rng.uniform(-.6, .6)
    width = float(np.median([len(ln[0]) for ln in seg if ln[0]] or [0]))
    if width < 5:
        return None
    lost = rng.choice((0, 0, 0, 0, 1, 1, 2, 3))
    wl, wr = rng.choice((3, 6, 12, 99, 99)), rng.choice((3, 6, 12, 99, 99))
    c, L, R = frac * width, [], []
    for ln in seg:
        m = len(ln[0])
        c += slope + rng.gauss(0, step)
        i = int(round(c))
        j = i + max(0, lost + rng.choice((-1, 0, 0, 0, 1)))
        i, j = min(max(i, 0), m), min(max(j, 0), m)
        split = i == j and 0 < i < m and rng.random() < .25                    # the break runs through a sign
        inside = lambda k: 0 < k < m and ln[2][k - 1] == ln[2][k]                             # noqa: E731
        a = max(0, i - wl - rng.randint(0, 2))
        z = min(m, j + wr + rng.randint(0, 2))
        # A real break usually damages the last sign on one side only, whatever happened on the other side.
        # Without this the model learns that one-sided damage rules a join out (it is 41% of lines in real joins).
        hurt_l, hurt_r = split or rng.random() < DAMAGE, split or rng.random() < DAMAGE
        L.append(crop(ln, a, i + split, CUT if inside(a) else OPEN, CUT if hurt_l or inside(i) else OPEN, part_r=hurt_l))
        R.append(crop(ln, j, z, CUT if hurt_r or inside(j) else OPEN, CUT if inside(z) else OPEN, part_l=hurt_r))
    # one piece, either one, usually covers only some of the other's lines
    small = [rng.choice((3, 4, 5, 6, 8, 12)) if rng.random() < .7 else h, h]
    rng.shuffle(small)
    (t1, b1), (t2, b2) = ((lambda t, k: (t, h - t - k))(rng.randint(0, h - min(h, k)), min(h, k)) for k in small)
    L2, R2 = L[t1:h - b1], R[t2:h - b2]
    good = sum(bool(L[k][0]) and bool(R[k][0]) for k in range(max(t1, t2), h - max(b1, b2)))
    signs = lambda P: sum(t != 'x' for ln in P for t in ln[1])                                # noqa: E731
    return (L2, R2, t1 - t2) if good >= 2 and signs(L2) >= 6 and signs(R2) >= 6 else None


def stack_cut(seg, rng):
    """Upper and lower piece, with up to three lines lost between them."""
    n = len(seg)
    if n < 6:
        return None
    c = rng.randint(3, n - 3)
    d = min(n - 2, c + rng.choice((0, 1, 2, 3)))
    a, b = seg[max(0, c - rng.randint(3, 12)):c], seg[d:d + rng.randint(3, 12)]
    w = rng.choice((5, 9, 30))

    def trim(P):
        k = rng.random()
        return [crop(ln, int(k * max(0, len(ln[0]) - w)), int(k * max(0, len(ln[0]) - w)) + w, OPEN, OPEN) for ln in P]
    a, b = trim(a), trim(b)
    signs = lambda P: sum(t != 'x' for ln in P for t in ln[1])                                # noqa: E731
    return (a, b) if signs(a) >= 6 and signs(b) >= 6 else None


class Breaks:
    """Batches of broken pieces; half of each batch are look-alikes of one another."""

    def __init__(self, docs, seed):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.rng = random.Random(seed)
        self.segs = [(f, s) for f, d in docs.items() for s in segments(d) if sum(len(ln[0]) >= 5 for ln in s) >= 3]
        self.w = np.cumsum([sum(len(ln[0]) for ln in s) for _, s in self.segs])         # mostly big, well-preserved tablets
        X = TfidfVectorizer(token_pattern=r'\S+', ngram_range=(1, 2), min_df=3, max_df=.1, sublinear_tf=True, lowercase=False, dtype=np.float32
                            ).fit_transform(' '.join(t for ln in s for t in ln[0]) for _, s in self.segs)
        self.near = []
        for lo in range(0, X.shape[0], 1000):
            D = np.asarray((X[lo:lo + 1000] @ X.T).todense())
            self.near += list(np.argpartition(-D, 24, axis=1)[:, :24])
        print(f'{len(self.segs)} stretches of text to break', flush=True)

    def pick(self):
        return int(np.searchsorted(self.w, self.rng.random() * self.w[-1]))

    def batch(self, n_side, n_stack):
        side, stack, used = [], [], set()

        def add(k, out, cut):
            f, s = self.segs[k]
            r = None if f in used else cut(s, self.rng)
            if r:
                used.add(f)
                out.append(r)
        while len(side) < n_side:
            k = self.pick()
            add(k, side, side_cut)
            for j in self.rng.sample(list(self.near[k]), 5):
                if len(side) < n_side and self.rng.random() < .6:
                    add(j, side, side_cut)
        while len(stack) < n_stack:
            k = self.pick()
            add(k, stack, stack_cut)
            for j in self.rng.sample(list(self.near[k]), 3):
                if len(stack) < n_stack:
                    add(j, stack, stack_cut)
        return side, stack


def losses(m, data, vocab, n_side=36, n_stack=12):
    side, stack = data.batch(n_side, n_stack)
    P = [s[0] for s in side] + [s[1] for s in side] + [s[0] for s in stack] + [s[1] for s in stack]
    ns, k = 2 * n_side, torch.arange(n_side)
    size = [sum(len(ln[0]) + 2 for ln in p) for p in P]
    order = sorted(range(len(P)), key=size.__getitem__)
    topic, edges, lm = [None] * len(P), [], []
    for lo in range(0, len(P), 16):                                         # pieces of similar length together: little padding
        ids = order[lo:lo + 16]
        T = collate([P[i] for i in ids], vocab)
        target = T[..., 0]
        hide = (torch.rand(target.shape) < .12) & (target >= SPECIAL)
        U = T.clone()
        U[..., 0][hide] = MASK
        h, z = m(U)
        for i, v in zip(ids, z):
            topic[i] = v
        lm.append(F.cross_entropy(m.lm(h[hide]) @ m.sign.weight.T + m.lm_bias, target[hide], reduction='none'))
        e = m.edges(T, h)
        who = torch.tensor(ids)[e[0]]
        on = who < ns
        edges.append([v[on] for v in (who, *e[1:])])
    lm, topic = torch.cat(lm).mean(), torch.stack(topic)
    edges = [torch.cat(v) for v in zip(*edges)]
    tot, S = pair_scores(m, edges, topic[:ns])
    S = S.masked_fill(torch.eye(ns, dtype=bool), -1e4)
    fit = (F.cross_entropy(S[:n_side], k + n_side) + F.cross_entropy(S.T[n_side:], k)) / 2
    shift = torch.tensor([s[2] for s in side]) + MAX_LINES
    place = F.cross_entropy(tot[k, k + n_side], shift)                     # and at the right offset
    Z = m.scale[2].exp() * topic @ topic.T
    Z = Z.masked_fill(torch.eye(len(P), dtype=bool), -1e4)
    other = torch.cat([k + n_side, k, torch.arange(n_stack) + ns + n_stack, torch.arange(n_stack) + ns])
    same = F.cross_entropy(Z, other)
    with torch.no_grad():
        acc = (S[:n_side].argmax(1) == k + n_side).float().mean().item(), (Z.argmax(1) == other).float().mean().item()
    return fit + .3 * place + .5 * same + .5 * lm, (fit.item(), place.item(), same.item(), lm.item(), *acc)


def train(minutes=30.0, seed=0):
    torch.manual_seed(seed)
    docs = B.load_corpus()
    _, group = B.known_joins(docs)
    docs = {f: d for f, d in docs.items() if f not in group}
    docs.update(load_other_collections(set(B.load_corpus())))
    count = Counter(t[0] for d in docs.values() for ln in d if ln for t in ln['signs'] if t[1] != 'x')
    vocab = {s: i + SPECIAL for i, (s, n) in enumerate(x for x in count.most_common() if x[1] >= 4)}
    data = Breaks(docs, seed)
    m = Encoder(len(vocab) + SPECIAL)
    print(f'{len(docs)} texts, {len(vocab)} signs, {sum(p.numel() for p in m.parameters()) / 1e6:.1f} M weights', flush=True)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.02)
    t0, step, log = time.time(), 0, []
    while (done := (time.time() - t0) / 60 / minutes) < 1:
        for g in opt.param_groups:
            g['lr'] = 1e-3 * min(1, (step + 1) / 300) * (.5 + .5 * np.cos(np.pi * done)) + 1e-5
        loss, info = losses(m, data, vocab)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        step += 1
        log.append(info)
        if step % 200 == 0:
            print(step, f'{(time.time() - t0) / 60:.1f} min', 'fit %.2f place %.2f same %.2f lm %.2f | other half first %.2f same tablet first %.2f'
                  % tuple(np.mean(log[-200:], 0)), flush=True)
    torch.save({'model': m.state_dict(), 'vocab': vocab, 'steps': step}, os.path.join(WORK_DIR, f'neural_{seed}.pt'))


# ---- searching the collection -----------------------------------------------------------------------------------

def load(seed):
    k = torch.load(os.path.join(WORK_DIR, f'neural_{seed}.pt'), weights_only=True)
    m = Encoder(len(k['vocab']) + SPECIAL)
    m.load_state_dict(k['model'])
    return m.eval(), k['vocab']


@torch.no_grad()
def embed(m, vocab, docs):
    """Every line and every piece of the collection as vectors, in reading order."""
    ids, P, who = list(docs), [], []
    for n, f in enumerate(ids):
        for s in segments(docs[f]):
            P.append(s)
            who.append(n)
    order = sorted(range(len(P)), key=lambda i: sum(len(ln[0]) for ln in P[i]))
    got, topic = [None] * len(P), torch.zeros(len(P), m.topic.out_features)
    for lo in range(0, len(P), 64):
        k = order[lo:lo + 64]
        T = collate([P[i] for i in k], vocab)
        h, z = m(T)
        topic[k] = z
        p, ln, *e = m.edges(T, h)
        for j, i in enumerate(k):
            on = p == j
            got[i] = (ln[on], *(v[on] for v in e))
    who = torch.tensor(who)
    size = torch.tensor([sum(len(ln[0]) for ln in p) for p in P], dtype=torch.float)
    whole = F.normalize(torch.zeros(len(ids), topic.shape[1]).index_add(0, who, topic * size[:, None].sqrt()), dim=1)
    seg = torch.cat([torch.full((len(g[0]),), i) for i, g in enumerate(got)])
    line, has, a, ba, b, bb = (torch.cat([g[i] for g in got]) for i in range(6))
    return dict(ids=ids, who=who, seg=seg, line=line, has=has, a=a, ba=ba, b=b, bb=bb, topic=whole, scale=m.scale.exp())


@torch.no_grad()
def score_left(E, f):
    """Fragment number f as the LEFT piece against the whole collection, from line ends alone."""
    n_seg = len(E['who'])
    best = torch.full((len(E['ids']),), -50.)
    slot = E['seg'] * (2 * MAX_LINES) + E['line'] + MAX_LINES       # one slot for every (right-hand segment, offset)
    has = E['has'].float()
    for s in (E['who'] == f).nonzero()[:, 0].tolist():
        rows = ((E['seg'] == s) & E['has']).nonzero()[:, 0]
        if len(rows) < 2:
            continue
        L = (E['a'][rows] @ E['b'].T + E['ba'][rows][:, None] + E['bb']) * has
        tot, cnt = torch.zeros(n_seg * 2 * MAX_LINES), torch.zeros(n_seg * 2 * MAX_LINES)
        for r, ln in zip(L, E['line'][rows].tolist()):
            tot.index_add_(0, slot - ln, r)
            cnt.index_add_(0, slot - ln, has)
        tot = (tot * E['scale'][0]).masked_fill(cnt < 2, -50.).view(n_seg, -1)
        best = best.scatter_reduce(0, E['who'], torch.logsumexp(tot, 1) - np.log(8), 'amax')
    return best


def _row(f):
    torch.set_num_threads(1)
    return score_left(SHARED, f).numpy().astype(np.float16)


SHARED = {}


def search(seeds):
    """-> work/neural_lines.npy: [left, right] score; work/neural_topic.npy: piece vectors. Averaged over the trained models."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    docs = B.load_corpus()
    M, Z, scale = None, [], []
    for seed in seeds:
        m, vocab = load(seed)
        SHARED.clear()
        SHARED.update(embed(m, vocab, docs))
        n = len(SHARED['ids'])
        M = np.zeros((n, n), np.float32) if M is None else M
        torch.set_num_threads(1)
        with ProcessPoolExecutor(4, mp_context=mp.get_context('fork')) as ex:
            for i, r in enumerate(ex.map(_row, range(n), chunksize=32)):
                M[i] += r.astype(np.float32) / len(seeds)
                if i % 3000 == 0:
                    print(seed, i, flush=True)
        torch.set_num_threads(4)
        Z.append(SHARED['topic'].numpy())
        scale.append(float(SHARED['scale'][1]))
    np.save(os.path.join(WORK_DIR, 'neural_lines.npy'), M.astype(np.float16))
    np.save(os.path.join(WORK_DIR, 'neural_topic.npy'), np.hstack(Z) / len(Z) ** .5)
    json.dump({'ids': list(docs), 'seeds': seeds, 'topic_scale': float(np.mean(scale))}, open(os.path.join(WORK_DIR, 'neural_ids.json'), 'w'))


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        train(*(float(x) if i == 0 else int(x) for i, x in enumerate(sys.argv[2:4])))
    else:
        search([int(x) for x in sys.argv[2:]] or [0])
