"""The app's own rules, and the photo helpers it depends on."""
import json
import os
import re
import sys

import numpy as np
import pytest
from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path[:0] = [os.path.join(ROOT, 'engine'), os.path.join(ROOT, 'engine', 'text_joins')]
import app_data  # noqa: E402
import build_app  # noqa: E402
import checks  # noqa: E402
import common  # noqa: E402


def pair(**k):
    return {'a': 'K.1', 'b': 'K.2', 'group': 'new', 'status': 'unjoined', 'credit': '', 'doubts': ['d'], **k}


@pytest.mark.parametrize('bad', [
    pair(status='joined'), pair(status='noted'), pair(status='unknown'), pair(doubts=[]),
    pair(group='possible', status='joined'), pair(group='possible', status='noted'), pair(group='proposed', status='noted'), pair(group='known', status='unjoined', credit='x')])
def test_a_pair_cannot_contradict_ebl_or_hide_credit_or_doubts(bad):
    with pytest.raises(ValueError):
        build_app.check(bad)


def test_an_honest_pair_passes():
    build_app.check(pair())
    build_app.check(pair(group='possible'))
    build_app.check(pair(group='proposed', status='noted', credit='[EJ]'))


def test_the_committed_app_matches_its_data_and_needs_no_network():
    page = build_app.build()
    assert page == open(build_app.OUT, encoding='utf-8').read()
    assert not re.search(r'(?:src|href)="https?://(?!www\.ebl\.lmu\.de)', page) and '/*DATA*/' not in page


def test_every_picture_has_a_true_size():
    for k, p in json.load(open(os.path.join(ROOT, 'viewer', 'cutouts.json'))).items():
        assert p['src'].startswith('data:image/') and 5 < p['w_mm'] < 300 and 5 < p['h_mm'] < 300, k


def test_photo_scale_comes_from_the_file_header(tmp_path):
    for dpi, want in ((600, 25.4 / 600), (72, None)):
        p = str(tmp_path / f'{dpi}.jpg')
        Image.new('RGB', (20, 20)).save(p, dpi=(dpi, dpi))
        got = common.photo_mm_per_px(p)
        assert got is None if want is None else abs(got - want) < 1e-4


def test_scale_bar_is_removed_without_clipping_the_fragment():
    mask = np.zeros((100, 100), np.uint8)
    mask[10:60, 10:60] = 255
    mask[80:90, 20:80] = 255
    bar = np.zeros_like(mask)
    bar[55:95, 10:90] = 255                       # the box also overlaps the foot of the fragment
    out = common.without_bar(mask, bar)
    assert out[59, 30] and not out[85:88, 30:70].any()


def test_script_and_text_type_checks():
    assert checks.script('Babylonian, late Assyrian script') == 'Assyrian'
    assert checks.script('Clay, Neo-Assyrian', 'Bab. script') == 'Babylonian'
    assert checks.script('') is None
    assert checks.types_agree(['CANONICAL > Magic'], ['CANONICAL > Magic > Maqlu']) and checks.types_agree([], ['CANONICAL > Magic'])
    assert not checks.types_agree(['CANONICAL > Magic'], ['CANONICAL > Divination'])


def test_a_line_the_transliteration_left_out_moves_the_lines_above_it():
    rows = [{'l': 'a', 'r': 'b'}, {'l': 'c', 'r': 'd', 'parallel': {'n': 1}}]
    out = app_data.with_missing_line(rows, 'r', 'd', 'left out')
    assert [(r.get('l'), r.get('r')) for r in out] == [(None, 'b'), ('a', ''), ('c', 'd')]
    assert out[1]['note'] == 'left out'


def test_scale_bar_squares_correct_a_wrong_header(tmp_path):
    img = np.zeros((1200, 1200, 3), np.uint8)
    for x in (300, 900):                                  # 1 cm squares 2 cm apart, 30 px to the millimetre
        img[700:950, x:x + 290] = 255
    p = str(tmp_path / 'a.png')
    Image.fromarray(img).save(p, dpi=(600, 600))
    assert abs(common.photo_mm_per_px(p) - 20 / 600) < 5e-4
    assert common.bar_squares_mm_per_px(np.zeros((300, 300, 3), np.uint8)) is None


def test_chosen_lines_are_found_and_missing_ones_stop_the_build():
    atf = "@obverse\n1'. {u₂}a# [b]\n2'. c\n@reverse\n1'. d"
    assert app_data.plain_lines(atf, ["1'"]) == [["1'", '{u₂}a [b]']]
    with pytest.raises(SystemExit):
        app_data.plain_lines(atf, ["9'"])


def test_every_lead_is_shown_once_with_its_verdict():
    lead = {'left': 'K.1', 'ebl_status': 'unjoined', 'why': 'w', 'rivals': [], 'rows': []}
    leads = [{**lead, 'a': 'K.1', 'b': b} for b in ('K.2', 'K.3', 'K.4')] + [{**lead, 'a': 'K.1', 'b': 'K.5', 'ebl_status': 'joined'}]
    out = build_app.other_leads(leads, [pair()], {'K.3 + K.1': 'Two copies.'})
    assert [(x['b'], x['kind'], x['reason']) for x in out] == [('K.3', 'down', 'Two copies.'), ('K.4', 'open', ''), ('K.5', 'joined', '')]
    with pytest.raises(ValueError):
        build_app.other_leads(leads, [pair()], {'K.1 + K.2': 'turned down, yet in the app'})
