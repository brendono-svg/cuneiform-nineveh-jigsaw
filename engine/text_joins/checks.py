"""Quick reasons why two fragments cannot be one tablet: different script, or a different kind of text."""
import functools
import os
import re
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common  # noqa: E402
from jigsaw_paths import DATA_DIR  # noqa: E402


@functools.lru_cache(maxsize=None)
def records():
    """{museum number: (description, text types, notes)}. Current eBL records win over the 2023 snapshot."""
    live = common.load_ebl_cache()
    out = {}
    for f, desc, genres in sqlite3.connect(os.path.join(DATA_DIR, 'kuyunjik.sqlite')).execute('SELECT id, description, genres FROM fragments'):
        now = live.get(f) or {}
        out[f] = (desc or '', now.get('genres') or [g for g in (genres or '').split(';') if g.strip()], now.get('notes') or '')
    return out


def script(description, notes=''):
    """'Assyrian', 'Babylonian' or None. An eBL editor's note on the script beats the museum's description."""
    if re.search(r'\bBab(\.|ylonian) ?script', notes):
        return 'Babylonian'
    if 'Assyrian' in description:
        return 'Assyrian'
    return 'Babylonian' if re.search(r'\b(Late|Neo-?|Middle|Old) ?Babylonian', description) else None


def types_agree(a, b):
    """True unless both have text types and none of them lies on the same branch."""
    split = [[g.strip().split(' > ') for g in x] for x in (a, b)]
    return not (split[0] and split[1]) or any(all(x == y for x, y in zip(p, q)) for p in split[0] for q in split[1])


def problem(a, b):
    """-> a reason the pair fails, or None."""
    (da, ga, na), (db, gb, nb) = (records().get(f, ('', [], '')) for f in (a, b))
    sa, sb = script(da, na), script(db, nb)
    if sa and sb and sa != sb:
        return 'different script'
    return None if types_agree(ga, gb) else 'different kind of text'


RULE = ('3+ different line breaks run on, or both pieces fit side by side or one above the other in a better preserved copy without overlapping; '
        'fewer than 2 lines repeat the same words, same script, same kind of text')


def worth_reading(e):
    """Does a pair's evidence (see rank_joins.FEATS) make it worth reading by hand? -> 'lines', 'placed' or None"""
    if e['overlap'] >= 2:
        return None
    if e['distinct_strong'] >= 3:
        return 'lines'
    placed = e.get('p_overlap') == 0 and e['p_sure'] >= 15 and (e['p_side'] >= 2 or e['p_stack_gap'] < 99)
    return 'placed' if placed else None
