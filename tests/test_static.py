"""Undefined names in engine scripts, with `from jigsaw_paths import *` expanded so they can be seen."""
import glob
import os
import re

import pytest
from pyflakes import api, messages, reporter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = sorted(glob.glob(f'{ROOT}/engine/**/*.py', recursive=True) + glob.glob(f'{ROOT}/scripts/*.py'))
NAMES = re.findall(r"'([A-Z0-9_]+)'", open(f'{ROOT}/engine/jigsaw_paths.py').read().split('__all__')[1])


class Collect(reporter.Reporter):
    def __init__(self):
        self.bad = []

    def unexpectedError(self, filename, msg):
        self.bad.append(f'{filename}: {msg}')

    def syntaxError(self, filename, msg, lineno, offset, text):
        self.bad.append(f'{filename}:{lineno}: {msg}')

    def flake(self, m):
        if isinstance(m, (messages.UndefinedName, messages.UndefinedLocal)):
            self.bad.append(str(m))


@pytest.mark.parametrize('path', FILES, ids=lambda p: os.path.relpath(p, ROOT))
def test_no_undefined_names(path):
    src = open(path, encoding='utf-8').read().replace(
        'from jigsaw_paths import *', 'from jigsaw_paths import ' + ', '.join(NAMES))
    c = Collect()
    api.check(src, path, c)
    assert not c.bad, '\n'.join(c.bad)


def test_ebl_is_only_called_through_the_client():
    for p in FILES:
        rel = os.path.relpath(p, ROOT)
        if rel.startswith(('engine/archive', 'engine/early_prototypes')) or rel == 'engine/ebl_client.py':
            continue
        assert 'ebl.lmu.de/api' not in open(p, encoding='utf-8').read(), rel
