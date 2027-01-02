"""
Central path configuration for the Cuneiform Nineveh Jigsaw engines.

Every engine script imports this module (via a two-line bootstrap at its top),
so the repository runs from any checkout location with no hard-coded paths.

Override any location with environment variables:

    JIGSAW_DATA      raw inputs: ebl_fragments.json, kuyunjik.sqlite, CDLI dumps
                     (default: <repo>/data)
    JIGSAW_IMAGES    Nineveh photo cache, <CDLI P-number>.jpg / FID_<id>.jpg
                     (default: <JIGSAW_DATA>/images)
    JIGSAW_IMAGES_V8 cross-museum (Nippur etc.) photo cache for v8
                     (default: <JIGSAW_DATA>/images_v8)
    JIGSAW_WORK      regenerable intermediate state: legacy v5-v7 stores,
                     model pickles, renders, proof plates (default: <repo>/work)
    JIGSAW_ARTIFACTS optional extra copy target for built viewer HTML
                     (default: <JIGSAW_WORK>/artifacts)

Directory layout produced by `scripts/regenerate_v9.sh`:

    data/                      (gitignored except README + seed caches)
      ebl_fragments.json       Zenodo 10.5281/zenodo.10018951 (md5 7153...d3)
      kuyunjik.sqlite          built by scripts/build_kuyunjik_db.py
      images/                  scripts/fetch_photos.py
    work/                      (gitignored)
      nineveh_engine/          legacy v5-v7 state (store_nb, store_epic, v7_model)
      scratch/                 proof plates, debug renders
    results/                   committed, small JSON results only
"""
import os
import sys

ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(ENGINE_DIR)

DATA_DIR = os.path.abspath(os.environ.get('JIGSAW_DATA', os.path.join(REPO_ROOT, 'data')))
IMG_DIR = os.path.abspath(os.environ.get('JIGSAW_IMAGES', os.path.join(DATA_DIR, 'images')))
IMG_V8_DIR = os.path.abspath(os.environ.get('JIGSAW_IMAGES_V8', os.path.join(DATA_DIR, 'images_v8')))
WORK_DIR = os.path.abspath(os.environ.get('JIGSAW_WORK', os.path.join(REPO_ROOT, 'work')))
ARTIFACT_DIR = os.path.abspath(os.environ.get('JIGSAW_ARTIFACTS', os.path.join(WORK_DIR, 'artifacts')))

# Legacy layout of the original v5-v7 engine ("nineveh_joins" tree).
LEGACY_ROOT = WORK_DIR
LEGACY_STATE = os.path.join(WORK_DIR, 'nineveh_engine')
LEGACY_RESULTS = os.path.join(WORK_DIR, 'nineveh_results')
LEGACY_SAMPLES = os.path.join(WORK_DIR, 'samples')
SCRATCH_DIR = os.path.join(WORK_DIR, 'scratch')

RESULTS_DIR = os.path.join(REPO_ROOT, 'results')
V8_RESULTS = RESULTS_DIR          # v8 JSON results live in the committed results/ folder
V9_RESULTS = os.path.join(RESULTS_DIR, 'v9_indirect')
VIEWER_DIR = os.path.join(REPO_ROOT, 'viewer')
SEED_DIR = os.path.join(REPO_ROOT, 'seed')

for _d in (DATA_DIR, IMG_DIR, WORK_DIR, LEGACY_STATE, SCRATCH_DIR, ARTIFACT_DIR, V9_RESULTS):
    os.makedirs(_d, exist_ok=True)

# Make every engine generation importable by bare module name
# (v9 imports helpers from v8 and v7; order matters only for name clashes).
for _sub in ('archive', 'early_prototypes', 'v7_nineveh', 'v8_precision', 'v9_indirect'):
    _p = os.path.join(ENGINE_DIR, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

__all__ = [
    'ENGINE_DIR', 'REPO_ROOT', 'DATA_DIR', 'IMG_DIR', 'IMG_V8_DIR', 'WORK_DIR',
    'ARTIFACT_DIR', 'LEGACY_ROOT', 'LEGACY_STATE', 'LEGACY_RESULTS', 'LEGACY_SAMPLES',
    'SCRATCH_DIR', 'RESULTS_DIR', 'V8_RESULTS', 'V9_RESULTS', 'VIEWER_DIR', 'SEED_DIR',
]
