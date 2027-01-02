import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'engine', 'text_joins'))
import broken_lines as B  # noqa: E402
import identify  # noqa: E402
import rank_joins as R  # noqa: E402
from lines import parse_atf  # noqa: E402


def signs(line):
    return [(t[0], t[1]) for t in parse_atf("1'. " + line)[0]['signs']]


def test_restored_signs_are_not_preserved_signs():
    assert signs('[gi-gu]n₄#-na i-bi₂ [nu]') == [('gun₄', 'part'), ('na', 'full'), ('i', 'full'), ('bi₂', 'full')]


def test_a_sign_split_by_the_break_is_marked():
    left = parse_atf("10'. %es [gi] i-bi₂ nu-bar-r[e-da ...]")[0]
    right = parse_atf("1'. %es [... nu-bar-r]e-da i-bi₂")[0]
    assert left['signs'][-1][:2] == ('re', 'part') == right['signs'][0][:2]
    assert left['right'] and left['cut_right'] and right['left'] and right['cut_left']


def test_complete_line_is_not_open():
    ln = parse_atf('1. DIŠ 30 AN.GI₆ GAR-ma\n$ single ruling')[0]
    assert not ln['left'] and not ln['right'] and ln['rule']


def test_new_column_breaks_the_line_count():
    assert parse_atf("1'. a-na\n@column 2\n1'. i-na")[1] is None


def test_matcher_prefers_the_piece_that_finishes_the_lines():
    words = [('lugal', 'kur'), ('mu', 'sar'), ('e', 'gal'), ('dingir', 'mah')]
    docs = {f'corpus{k}': parse_atf('\n'.join(f'{i + 1}. x-{a}-{b}-x' for i, (a, b) in enumerate(words))) for k in range(6)}
    docs['left'] = parse_atf('\n'.join(f"{i + 1}'. {a}-[...]" for i, (a, _) in enumerate(words)))
    docs['right'] = parse_atf('\n'.join(f"{i + 1}'. [...]-{b}" for i, (_, b) in enumerate(words)))
    docs['shuffled'] = parse_atf('\n'.join(f"{i + 1}'. [...]-{b}" for i, (_, b) in enumerate(reversed(words))))
    B.build(docs, exclude={'left', 'right', 'shuffled'})
    idx = {f: i for i, f in enumerate(docs)}
    B.G['own_idx'] = B.np.array([idx[f] for f in B.G['owner']])
    _, row = B.score_fragment('left')
    assert row[idx['right']] > row[idx['shuffled']] + 3
    assert row[idx['right']] == max(row[idx[f]] for f in docs if f != 'left')


def test_longest_run():
    assert R.longest_run(list('abcdxyz'), list('qqbcdq')) == 3


def test_labels():
    assert identify.label('CANONICAL > Divination > Celestial > EAE; X') == 'CANONICAL > Divination > Celestial'
    assert identify.label('CANONICAL') is None and identify.label('') is None
