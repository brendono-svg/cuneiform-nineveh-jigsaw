"""Fast offline tests: no photos, no network, no database."""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'engine'))
import jigsaw_paths  # noqa: E402,F401
import common  # noqa: E402
import ebl_client as E  # noqa: E402
import scribe_fingerprint_v9 as S  # noqa: E402


# ---- eBL lookups -------------------------------------------------------------
OK = {'ok': True, 'joins': [], 'notes': ''}
FAILED_OLD = {'ok': False, 'joins': [], 'genres': [], 'err': 'Network is unreachable'}


def test_failed_lookup_is_unknown_not_unjoined():
    assert E.join_status('K.3903', 'K.3912', OK, FAILED_OLD) == 'unknown'
    assert E.join_status('K.3903', 'K.3912', OK, None) == 'unknown'
    assert E.join_status('K.3903', 'K.3912', OK, OK) == 'unjoined'


def test_join_and_note_detection():
    joined = {'ok': True, 'joins': [['K.1', 'K.2'], ['K.3']], 'notes': ''}
    assert E.join_status('K.1+', 'K.3', joined, OK) == 'joined'
    note = {'ok': True, 'joins': [], 'notes': '// K.2870 (4R2 24 n2), probably + K.15968 [EJ]'}
    assert E.join_status('K.4497', 'K.15968', note, OK) == 'noted'
    assert E.join_status('K.4497', 'K.1596', note, OK) == 'unjoined'      # no prefix matching
    assert E.join_status('K.4497', 'K.15968', note, None) == 'noted'


def test_fetch_many_never_caches_failures(monkeypatch):
    monkeypatch.setattr(E, 'fetch_record', lambda f: {'ok': False, 'joins': None, 'err': 'timeout'})
    cache = {'K.1': dict(FAILED_OLD)}
    assert E.fetch_many(['K.1+'], cache) == {'K.1': 'timeout'}
    assert cache == {}


def test_seed_cache_drops_failures():
    cache = common.load_ebl_cache()
    assert cache and all(E.is_usable(v) for v in cache.values())


def test_ids():
    assert E.library_url('K.3912+').endswith('/K.3912')
    assert common.parse_lot('1879,0708.70') == ('1879,0708', 70)
    assert common.parse_lot('K.3912+') == ('K', 3912)
    assert E.is_multi_piece('K.3903', {'joins': [['K.3903', 'K.11554']]})
    assert not E.is_multi_piece('K.24', {'joins': []})
    assert E._mn({'museumNumber': {'prefix': 'K', 'number': '3904', 'suffix': 'A'}}) == 'K.3904.A'


# ---- scale and pitch ---------------------------------------------------------
def test_caliper_override_skips_multi_piece():
    dims = (47.6, 66.6, None)
    assert common.calibrated_mm_per_px(0.1, True, dims, 838, multi_piece=True) == 0.1
    assert common.calibrated_mm_per_px(0.1, True, dims, 838, multi_piece=False) == pytest.approx(66.6 / 838)
    assert common.calibrated_mm_per_px(0.1, True, dims, 680, multi_piece=False) == 0.1    # within tolerance


def test_pitch_clash_is_not_hidden_by_second_estimate():
    a, b = {'vis_pitch': 5.25, 'atf_pitch': 2.8}, {'vis_pitch': 2.25, 'atf_pitch': 2.8}
    r, src = common.pitch_ratio(a, b)
    assert src == 'visual' and r == pytest.approx(5.25 / 2.25)
    assert common.pitch_ratio({'vis_pitch': 0, 'atf_pitch': 0}, b)[0] is None


# ---- ATF parsing -------------------------------------------------------------
def prof(s):
    return S.extract_atf_indirect_profile(s)


def test_month_seven_is_recognised():
    p = prof("1'. DIŠ ina {iti}BARA₂ U₄.14.KAM AN.GI₆\n2'. DIŠ ina {iti}DU₆ U₄.15.KAM AN.GI₆")
    assert p['months'] == [1, 7] and p['month_days'] == [(1, 14), (7, 15)]


def test_unknown_month_does_not_inherit_previous():
    p = prof("1'. DIŠ ina {iti}SIG₄ U₄.14.KAM\n2'. DIŠ ina {iti}x U₄.15.KAM")
    assert p['month_days'] == [(3, 14)]


def test_damage_marks_and_restorations():
    p = prof("1'. DIŠ# ina {iti#}ŠU U₄?#.21.KAM₂\n2'. ina {iti}[NE U₄.20].KAM")
    assert p['month_days'] == [(4, 21)]


@pytest.mark.parametrize('a,b', [('U₄.14.KAM@v', 'UD.14.KAM'), ('{tum₉}1', '{im}1'), ('GUB', 'DU'), ('ME', 'MEŠ')])
def test_graphic_variants_merge(a, b):
    assert S.norm_token(a) == S.norm_token(b)


@pytest.mark.parametrize('a,b', [('ša₂', 'sa'), ('šu₂', 'su'), ('30', '20')])
def test_distinct_signs_do_not_merge(a, b):
    assert S.norm_token(a) != S.norm_token(b)


def test_duplicate_detected_across_spelling():
    a, b = prof("1'. U₄.14.KAM AN.GI₆ GAR-ma LUGAL"), prof("5. UD.14.KAM@v AN.GI₆ GAR-ma LUGAL BA.UG₇")
    assert S.compute_upgraded_dup_score(a, b)[0] == 1


def test_parallel_copy_needs_the_same_words_not_just_the_same_line():
    left = "1'. lugal-e u₄ me-lam₂-bi [...]\n// (Lugal-e 1)"
    right = "1'. [...] nir-gal₂ ur-sag\n// (Lugal-e 1)"
    copy = "5. lugal-e u₄ me-lam₂-bi nir-gal₂\n// (Lugal-e 1a)"
    assert set(S.canonical_lines(left)) == {('Lugal-e', 1)}
    assert not S.is_parallel_copy(left, right)          # two halves of one broken line
    assert S.is_parallel_copy(left, copy)
    assert not S.is_parallel_copy(left, copy.replace('Lugal-e 1a', 'Lugal-e 2'))


# ---- every script at least imports / compiles --------------------------------
def test_no_bootstrap_hidden_in_docstring():
    import ast
    for d, _, fs in os.walk(os.path.join(ROOT, 'engine')):
        for f in fs:
            if f.endswith('.py'):
                tree = ast.parse(open(os.path.join(d, f), encoding='utf-8').read())
                assert 'jigsaw bootstrap' not in (ast.get_docstring(tree) or ''), f
