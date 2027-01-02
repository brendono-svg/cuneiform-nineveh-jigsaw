#!/usr/bin/env python3
"""
Place every fragment inside better preserved copies of its text, then ask whether two fragments cover neighbouring
parts of the same copy without repeating each other. Finds pieces side by side and pieces one above the other.

Two pieces placed next to each other may still come from two different copies: this shows they could belong
together, never that they do.

  python engine/text_joins/placement.py     -> work/placement.json   {"a|b": [features, as in PLACE_F]}
"""
import json
import math
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jigsaw_paths import WORK_DIR  # noqa: E402
import broken_lines as B  # noqa: E402

# lines that run on at one offset, how sure both placements are, lines that repeat each other, signs between upper and lower piece (99 = no)
PLACE_F = ['p_side', 'p_sure', 'p_overlap', 'p_stack_gap', 'p_copies']
MIN_COPY = 50                # signs a tablet needs before it can serve as the better copy
MAX_TABLETS = 60             # a pair of signs found on more tablets than this places nothing
MAX_GAP, MAX_STACK = 12, 45
G = {}


def lines_of(doc):
    """Lines with a running number; a new face or column leaves a large gap in the numbering."""
    n, out = 0, []
    for ln in doc:
        if ln is None:
            n += 1000
            continue
        out.append((n, [t[0] if t[1] != 'x' else None for t in ln['signs']]))
        n += 1
    return out


def chain(hits):
    """Best run of matches that moves forward in both texts. hits: [(line, place in line, place in copy, weight)]"""
    hits = sorted(hits)
    best, back = [], []
    for k, (i, q, p, w) in enumerate(hits):
        b, bk = w, -1
        for m in range(max(0, k - 40), k):
            i2, q2, p2, _ = hits[m]
            if p2 >= p or best[m] + w <= b:
                continue
            if i2 == i:
                if q2 < q and abs((p - p2) - (q - q2)) <= 2:
                    b, bk = best[m] + w, m
            elif p - p2 <= 40 * (i - i2) and i - i2 <= 6:
                b, bk = best[m] + w, m
        best.append(b)
        back.append(bk)
    k = max(range(len(hits)), key=best.__getitem__)
    score, spans = best[k], {}
    while k >= 0:
        i, q, p, _ = hits[k]
        lo, hi = spans.get(i, (p, p + 1))
        spans[i] = (min(lo, p), max(hi, p + 1))
        k = back[k]
    return score, spans


def place(f):
    """-> [(copy, score, {line: (first, last place in the copy)})], best first"""
    per, own = defaultdict(list), G['group'].get(f, f)
    for i, row in G['rows'][f]:
        for q, key in enumerate(zip(row, row[1:])):
            for w, p in G['at'].get(key, ()):
                if G['group'].get(w, w) != own:
                    per[w].append((i, q, p, G['idf'][key]))
    out = []
    for w, hits in per.items():
        if len({h[0] for h in hits}) < 2 or sum(h[3] for h in hits) < 9 or len(hits) > 3000:
            continue
        s, spans = chain(hits)
        if len(spans) >= 2 and s >= 9:
            out.append((w, round(s, 1), spans))
    return f, sorted(out, key=lambda t: -t[1])[:25]


def compare(a, b, sa, sb):
    """a, b: {line: span} in one copy. -> (lines running on with a on the left, with b on the left, overlapping lines, gap if stacked)"""
    sides = []
    for x, y in ((a, b), (b, a)):
        n = Counter()
        for i, (_, e) in x.items():
            for j, (s, _) in y.items():
                if -1 <= s - e <= MAX_GAP:
                    n[j - i] += 1
        sides.append(max(n.values(), default=0))
    over = sum(min(e, f) - max(s, t) >= 2 for s, e in a.values() for t, f in b.values())
    lo = lambda d: min(s for s, _ in d.values())                       # noqa: E731
    hi = lambda d: max(e for _, e in d.values())                       # noqa: E731
    gap = min((g for g in (lo(b) - hi(a), lo(a) - hi(b)) if g >= -1), default=99)
    return sides, over, gap if gap <= MAX_STACK else 99


def prepare(docs, group):
    rows = {f: lines_of(d) for f, d in docs.items()}
    at, df = defaultdict(list), defaultdict(set)
    for f, ls in rows.items():
        p, big = 0, sum(len(r) for _, r in ls) >= MIN_COPY
        for _, r in ls:
            for q, key in enumerate(zip(r, r[1:])):
                if None not in key:
                    df[key].add(group.get(f, f))
                    if big:
                        at[key].append((f, p + q))
            p += len(r)
    n = len({group.get(f, f) for f in docs})
    at = {k: v for k, v in at.items() if len(df[k]) <= MAX_TABLETS}
    G.update(rows=rows, at=at, idf={k: math.log(n / len(df[k])) for k in at}, group=group)


def main():
    docs = B.load_corpus()
    C = json.load(open(os.path.join(WORK_DIR, 'broken_lines_candidates.json')))
    group = C['group']
    prepare(docs, group)
    on = defaultdict(list)
    with ProcessPoolExecutor(3) as ex:
        for f, pl in ex.map(place, list(docs), chunksize=64):
            for w, s, spans in pl:
                on[w].append((f, s, spans))
    print(f'{len(on)} copies, {sum(map(len, on.values()))} placements', flush=True)
    out = {}
    for w, fs in on.items():
        for x in range(len(fs)):
            a, s1, p1 = fs[x]
            for b, s2, p2 in fs[x + 1:]:
                if group.get(b, b) == group.get(w, w) or group.get(a, a) == group.get(w, w):
                    continue
                sides, over, gap = compare(p1, p2, s1, s2)
                side = max(sides)
                if side < 2 and (gap == 99 or over):
                    continue
                k = '|'.join(sorted((a, b)))
                new = [side, min(s1, s2), over, gap, 1]
                old = out.get(k)
                if old:
                    n = old[4] + 1
                    new = max(old[:4], new[:4], key=lambda v: (v[0] - v[2], v[1])) + [n]
                out[k] = new
    json.dump(out, open(os.path.join(WORK_DIR, 'placement.json'), 'w'))
    pairs = ['|'.join(sorted(p)) for p in C['pairs']]
    print(f'{len(out)} pairs placed side by side or one above the other; {sum(p in out for p in pairs)} of {len(pairs)} known joins among them')


if __name__ == '__main__':
    main()
