#!/usr/bin/env python3
"""
Suggest a text type for fragments eBL has not classified.

  python engine/text_joins/identify.py     -> results/text_joins/identified.json, identify_metrics.json

Test: hide the labels of classified fragments (whole join groups at a time) and predict them. Unclassified
fragments are shorter than classified ones, so accuracy is also reported re-weighted to their length. The
museum's own one-line description, never shown to the model, gives a second, independent check.
"""
import json
import os
import re
import sqlite3
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jigsaw_paths import DATA_DIR, RESULTS_DIR  # noqa: E402
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402
from common import load_ebl_cache  # noqa: E402
from lines import parse_atf  # noqa: E402

OUT = os.path.join(RESULTS_DIR, 'text_joins')
VAGUE = {'CANONICAL', 'CANONICAL > Divination', 'CANONICAL > Literature', 'CANONICAL > Technical', 'ARCHIVAL', 'MONUMENTAL', 'OTHER', 'OTHER > Uncertain'}
# museum description wording -> label prefix it should agree with
DESC = [(r'astrolog|eclipse|celestial', 'CANONICAL > Divination > Celestial'), (r'extispic|liver|entrails', 'CANONICAL > Divination > Extispicy'),
        (r'\bomens?\b', 'CANONICAL > Divination'), (r'\bletter\b', 'ARCHIVAL > Letter'),
        (r'medical|prescription', 'CANONICAL > Technical > Medicine'), (r'\bcontract|\blegal', 'ARCHIVAL > Legal'),
        (r'syllabar|lexic|list of', 'CANONICAL > Lexicography')]


def label(genres):
    """First genre, cut to three levels."""
    g = ' > '.join((genres or '').split(';')[0].strip().split(' > ')[:3])
    return None if not g or g in VAGUE else g


def text_of(atf):
    out = []
    for ln in parse_atf(atf):
        if ln:
            s = [t[0] if t[1] != 'x' else '_' for t in ln['signs']]
            out.append(' '.join(s) + (' RULE' if ln['rule'] else ''))
    return ' | '.join(out)


def fit_predict(Xtr, ytr, Xte):
    """-> class names, best class index, margin over the runner-up."""
    m = LinearSVC(C=0.5, class_weight='balanced').fit(Xtr, ytr)
    d = m.decision_function(Xte)
    t = np.sort(d, axis=1)
    return m.classes_, d.argmax(1), t[:, -1] - t[:, -2]


def main():
    rows = list(sqlite3.connect(os.path.join(DATA_DIR, 'kuyunjik.sqlite')).execute('SELECT id, atf, genres, description FROM fragments'))
    ids = [r[0] for r in rows]
    texts = [text_of(r[1]) for r in rows]
    n = np.array([sum(w not in ('|', '_', 'RULE') for w in t.split()) for t in texts])
    y = [label(r[2]) for r in rows]
    common = {g for g, c in Counter(v for v in y if v).items() if c >= 25}
    y = np.array([v if v in common else '' for v in y])
    lab = np.where((y != '') & (n >= 4))[0]
    unl = np.array([i for i, r in enumerate(rows) if not (r[2] or '').strip() and n[i] >= 4])
    X = TfidfVectorizer(token_pattern=r'\S+', ngram_range=(1, 3), min_df=2, sublinear_tf=True, lowercase=False).fit_transform(texts)
    group = {}
    for r in load_ebl_cache().values():
        for g in r.get('joins', []):
            for f in g:
                group[f] = min(g)
    g = np.array([group.get(ids[i], ids[i]) for i in lab])
    print(f'{len(lab)} labelled in {len(common)} types, {len(unl)} unlabelled; median signs {np.median(n[lab]):.0f} vs {np.median(n[unl]):.0f}', flush=True)
    folds = list(GroupKFold(5).split(lab, groups=g))
    res = Parallel(4)(delayed(fit_predict)(X[lab[tr]], y[lab[tr]], X[lab[te]]) for tr, te in folds)
    pred, conf = np.empty(len(lab), object), np.zeros(len(lab))
    for (tr, te), (cls, k, m) in zip(folds, res):
        pred[te], conf[te] = cls[k], m
    ok = pred == y[lab]
    bins = [4, 8, 16, 32, 64, 10 ** 6]
    w = np.zeros(len(lab))
    for lo, hi in zip(bins, bins[1:]):
        m = (n[lab] >= lo) & (n[lab] < hi)
        w[m] = ((n[unl] >= lo) & (n[unl] < hi)).mean() / max(1, m.sum())
    cls, k, um = fit_predict(X[lab], y[lab], X[unl])
    # Turn the margin into an expected accuracy, weighting the test fragments to the length of the unclassified ones.
    # Cross-fitted by join group, so no fragment sets its own confidence.
    def curve(i):
        return IsotonicRegression(out_of_bounds='clip', y_max=0.97).fit(conf[i], ok[i], sample_weight=w[i] + 1e-9)
    cal = np.zeros(len(lab))
    for tr, te in folds:
        cal[te] = curve(tr).predict(conf[te])
    up, uc = cls[k], curve(np.arange(len(lab))).predict(um)
    conf = cal
    table = []
    for th in (0, .3, .5, .7, .8, .9):
        m, u = conf >= th, uc >= th
        d_ok = d_n = 0
        for i in np.where(u)[0]:
            want = next((v for k, v in DESC if re.search(k, rows[unl[i]][3] or '', re.I)), None)
            if want:
                d_n += 1
                d_ok += up[i].startswith(want)
        table.append({'min_confidence': th, 'labelled_kept': int(m.sum()), 'accuracy': round(float(ok[m].mean()), 3),
                      'accuracy_at_unlabelled_length': round(float((ok * w)[m].sum() / w[m].sum()), 3), 'unlabelled_kept': int(u.sum()),
                      'description_checked': d_n, 'description_agrees': d_ok})
        print(table[-1], flush=True)
    top = Counter(y[lab]).most_common(1)[0]
    os.makedirs(OUT, exist_ok=True)
    json.dump({'n_labelled': len(lab), 'n_types': len(common), 'n_unlabelled': len(unl), 'most_common_type_share': round(top[1] / len(lab), 3),
               'by_confidence': table}, open(os.path.join(OUT, 'identify_metrics.json'), 'w'), indent=1)
    o = np.argsort(-uc)
    json.dump([{'id': ids[unl[i]], 'suggested': up[i], 'confidence': round(float(uc[i]), 3), 'signs': int(n[unl[i]]), 'museum_description': rows[unl[i]][3]}
               for i in o if uc[i] >= .5], open(os.path.join(OUT, 'identified.json'), 'w'), ensure_ascii=False, indent=0)
    for i in o[:8]:
        print(ids[unl[i]], up[i], round(float(uc[i]), 2), '|', (rows[unl[i]][3] or '')[:90])


if __name__ == '__main__':
    main()
