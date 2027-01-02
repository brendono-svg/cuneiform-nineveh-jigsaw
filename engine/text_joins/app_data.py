"""Collect everything the app shows that needs the database or the photos: text lines, eBL status and cut-out pictures.

    python engine/text_joins/app_data.py            # asks eBL for the current record of every fragment shown
    python engine/text_joins/app_data.py --offline  # uses the saved records
"""
import json
import os
import re
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..')]
import common  # noqa: E402
import cutouts  # noqa: E402
import ebl_client  # noqa: E402
import show_leads  # noqa: E402
from jigsaw_paths import DATA_DIR, REPO_ROOT, RESULTS_DIR  # noqa: E402

SEED = os.path.join(REPO_ROOT, 'seed', 'joins.json')
TEXT = os.path.join(RESULTS_DIR, 'text_joins', 'app_pairs.json')
PICTURES = os.path.join(REPO_ROOT, 'viewer', 'cutouts.json')


def with_missing_line(rows, side, before, note):
    """Add a line that the transliteration of one piece (`side`, 'l' or 'r') left out just above the line containing `before`."""
    at = next(i for i, r in enumerate(rows) if before in r.get(side, ''))
    keys = [side, side + '_open', side + '_restored']
    column = [{k: r[k] for k in keys if k in r} for r in rows]
    column.insert(at, {side: '', 'note': note})
    other = [{k: v for k, v in r.items() if k not in keys} for r in rows]
    other.insert(0, {})                                       # the lines above move up by one
    out = []
    for i, (c, o) in enumerate(zip(column, other)):
        if i <= at:
            o = {k: v for k, v in o.items() if k not in ('parallel', 'predicted')}     # was worked out for the old neighbour
        out.append({**o, **c})
    return out


def trusted(rows):
    """Drop words filled in from only one or two tablets when more than one sign is missing: too often they come from another text."""
    for r in rows:
        q = r.get('parallel')
        if q and q['n'] < 3 and len(q['gap'].replace('-', ' ').split()) > 1:
            del r['parallel']
    return rows


def plain_lines(atf, numbers):
    """The chosen lines of one transliteration, without the editing marks that only machines need."""
    out = []
    for line in atf.split('\n'):
        n, _, words = line.partition('. ')
        if n in numbers:
            out.append([n, re.sub(r'\s+', ' ', re.sub(r'\(\$___\$\)|%\w+|[#@]v?', '', words)).strip()])
            numbers = [x for x in numbers if x != n]         # the reverse starts numbering again: keep the first
    if numbers:
        sys.exit(f'no such lines: {numbers}')
    return out


def main():
    pairs = json.load(open(SEED))['pairs']
    ids = sorted({p[k] for p in pairs for k in 'ab'})
    records = common.load_ebl_cache()
    if '--offline' not in sys.argv:
        fresh = {}
        failed = ebl_client.fetch_many(ids, fresh)
        records.update(fresh)
        common.save_catalog(records)
        if failed:
            sys.exit(f'eBL did not answer for {failed}; nothing was written')
    R, _, parallels = show_leads.load_segments()
    R.S['ends'] = {f: R.ends(f) for f in ids}
    table = list(sqlite3.connect(os.path.join(DATA_DIR, 'kuyunjik.sqlite')).execute('SELECT id, cdli, atf FROM fragments'))
    cdli, atf = {r[0]: r[1] for r in table}, {r[0]: r[2] or '' for r in table}
    text, pictures = [], {}
    for p in pairs:
        a, b = p['a'], p['b']
        right = b if p['left'] == a else a
        apart = p.get('lines')                               # no line runs across, so show each text by itself
        rows = [] if apart else show_leads.read_across(p['left'], right, parallels, p.get('shift'))
        gap = p.get('missing_line')
        if gap:
            rows = with_missing_line(rows, 'l' if gap['fragment'] == p['left'] else 'r', gap['before'], gap['note'])
        rows, known = trusted(rows), p.get('known_phrase')
        if known:                                             # a rare phrase found by hand; make sure the named tablet has it
            if known['text'] not in atf[known['tablet']]:
                sys.exit(f"{known['tablet']} does not have {known['text']!r}")
            next(r for r in rows if known['words'] in r.get('l', ''))['parallel'] = {'ids': [known['tablet']], 'n': 1, 'gap': ''}
        text.append({
            'a': a, 'b': b, 'texts': [[f, plain_lines(atf[f], apart[f])] for f in (p['left'], right)] if apart else [], 'status': ebl_client.join_status(a, b, records[a], records[b]), 'rows': rows,
            'notes': {f: records[f]['notes'].strip() for f in (a, b) if (records[f].get('notes') or '').strip()},
            'checked': min((records[f].get('checked_at') or '')[:10] for f in (a, b))})
        for f, v in zip((a, b), p['place']['views']):
            pictures[f'{f}/{v}'] = cutouts.cut(common.img_path_for(f, cdli.get(f) or ''), [v])[0]
        print(a, b, text[-1]['status'], len(rows), 'lines')
    json.dump(text, open(TEXT, 'w'), ensure_ascii=False, indent=1)
    json.dump(pictures, open(PICTURES, 'w'), indent=0)


if __name__ == '__main__':
    main()
