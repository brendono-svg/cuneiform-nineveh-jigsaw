"""
Compare the identifier's suggestions with the text types eBL has added since the 2023 snapshot it was trained on.
Uses only eBL records already saved. Writes results/text_joins/identify_live_check.json.
"""
import json
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')]
import common  # noqa: E402
from identify import label  # noqa: E402
from jigsaw_paths import RESULTS_DIR  # noqa: E402

OUT = os.path.join(RESULTS_DIR, 'text_joins')


def agrees(suggested, genres):
    """True if any current eBL type matches as far as both are given ('Divination' agrees with 'Divination > Extispicy')."""
    a = suggested.split(' > ')
    return any(all(x == y for x, y in zip(a, g.split(' > '))) for g in genres)


def main():
    cache, rows, looked_up = common.load_ebl_cache(), [], []
    for x in json.load(open(os.path.join(OUT, 'identified.json'))):
        if x['id'] in cache:
            looked_up.append(x['confidence'])
        genres = [g for g in map(label, (cache.get(x['id']) or {}).get('genres') or []) if g]      # label() is None for types too broad to test
        if genres:
            rows.append({'id': x['id'], 'suggested': x['suggested'], 'confidence': x['confidence'], 'ebl_now': genres, 'agrees': agrees(x['suggested'], genres)})
    res = {f'min_confidence_{c}': {'looked_up': sum(v >= c for v in looked_up), 'labelled_since': sum(r['confidence'] >= c for r in rows), 'agree': sum(r['agrees'] for r in rows if r['confidence'] >= c)}
           for c in (.5, .7, .9)}
    json.dump({'summary': res, 'rows': rows}, open(os.path.join(OUT, 'identify_live_check.json'), 'w'), ensure_ascii=False, indent=1)
    print(res)
    for r in rows:
        if r['confidence'] >= .9 and not r['agrees']:
            print(r)


if __name__ == '__main__':
    main()
