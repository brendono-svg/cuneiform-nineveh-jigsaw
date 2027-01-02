"""Placing two fragments in a better preserved copy of their text."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'engine', 'text_joins'))
import placement as P  # noqa: E402
from lines import parse_atf  # noqa: E402

COPY = '\n'.join(f"{k}. " + ' '.join(f's{k}{c}' for c in 'abcdefghijklmno') for k in range(1, 9))


def piece(lines, lo, hi):
    return '\n'.join(f"{n}'. [...] " + ' '.join(f's{k}{c}' for c in 'abcdefghijklmno'[lo:hi]) + ' [...]' for n, k in enumerate(lines, 1))


def spans(*texts):
    docs = {'copy': parse_atf(COPY), **{f'p{i}': parse_atf(t) for i, t in enumerate(texts)}}
    P.prepare({**docs, **{f'other{i}': parse_atf('1. ba ba') for i in range(60)}}, {})         # so that rare words count as rare
    out = []
    for i in range(len(texts)):
        got = {w: s for w, _, s in P.place(f'p{i}')[1]}
        out.append(got['copy'])
    return out


def test_side_by_side():
    sides, over, _ = P.compare(*spans(piece((2, 3, 4, 5), 0, 6), piece((2, 3, 4, 5), 7, 13)), 0, 0)
    assert sides[0] == 4 > sides[1] and over == 0     # the reverse order scores a little: a line's end meets the next line's start


def test_two_copies_of_the_same_words_overlap():
    sides, over, gap = P.compare(*spans(piece((2, 3, 4), 2, 9), piece((2, 3, 4), 3, 10)), 0, 0)
    assert over == 3 > max(sides) and gap == 99


def test_one_above_the_other():
    sides, over, gap = P.compare(*spans(piece((1, 2, 3), 2, 9), piece((4, 5, 6), 2, 9)), 0, 0)
    assert over == 0 and gap <= 15


def test_own_tablet_is_never_the_copy():
    docs = {'copy': parse_atf(COPY), 'x': parse_atf(piece((2, 3, 4), 0, 6))}
    P.prepare(docs, {'copy': 't', 'x': 't'})
    assert P.place('x')[1] == []


def test_a_pair_placed_in_a_fuller_copy_is_worth_reading():
    import checks
    e = {'distinct_strong': 0, 'overlap': 0, 'p_overlap': 0, 'p_sure': 20, 'p_side': 2, 'p_stack_gap': 99}
    assert checks.worth_reading(e) == 'placed'
    assert not checks.worth_reading({**e, 'p_overlap': 1})      # both preserve the same words
    assert not checks.worth_reading({**e, 'p_sure': 10})        # uncertain place
    assert not checks.worth_reading({**e, 'p_side': 1})         # one line is not enough
    assert checks.worth_reading({'distinct_strong': 3, 'overlap': 0}) == 'lines'
