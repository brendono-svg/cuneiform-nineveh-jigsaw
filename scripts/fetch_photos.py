#!/usr/bin/env python3
"""
Fetch fragment photographs from eBL into the photo cache ($JIGSAW_IMAGES, default data/images).

File names: <CDLI P-number>.jpg, or FID_<museum no.>.jpg for fragments with no CDLI number.

    python scripts/fetch_photos.py --ids K.17448 K.20240
    python scripts/fetch_photos.py --from-results
    python scripts/fetch_photos.py --manifest seed/photo_manifest.txt
    python scripts/fetch_photos.py --all --min-lines 4

Speed: one request every 10 s, the Crawl-delay in eBL's robots.txt. The 2,883-photo manifest
therefore takes about 8 hours and the full corpus about 2 days; runs resume where they stopped.
All photos come from one source on purpose: mixing CDLI and eBL scans lets a model learn the
scanner instead of the clay. The photographs are not covered by this repository's code licence.
"""
import argparse
import glob
import os
import re
import sqlite3
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'engine'))
from jigsaw_paths import DATA_DIR, IMG_DIR, V9_RESULTS  # noqa: E402
from common import img_path_for  # noqa: E402
import ebl_client  # noqa: E402


def ids_from_results():
    pat = re.compile(r'"(?:a|b|id|fid|frag_a|frag_b)"\s*:\s*"([^"]+)"')
    ids = set()
    for p in glob.glob(os.path.join(V9_RESULTS, '*.json')):
        ids |= set(pat.findall(open(p, encoding='utf-8').read()))
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--ids', nargs='+')
    g.add_argument('--from-results', action='store_true')
    g.add_argument('--all', action='store_true')
    g.add_argument('--manifest', help='text file of image file names (e.g. seed/photo_manifest.txt)')
    ap.add_argument('--min-lines', type=int, default=0)
    ap.add_argument('--db', default=os.path.join(DATA_DIR, 'kuyunjik.sqlite'))
    a = ap.parse_args()

    con = sqlite3.connect(a.db)
    rows = {fid: (cdli or '', n or 0) for fid, cdli, n in con.execute('SELECT id, cdli, n_lines FROM fragments')}
    if a.all:
        want = [f for f, (_, n) in rows.items() if n >= a.min_lines]
    elif a.manifest:
        names = {l.strip() for l in open(a.manifest) if l.strip()}
        want = [f for f, (c, _) in rows.items() if os.path.basename(img_path_for(f, c)) in names]
    else:
        raw = a.ids if a.ids else ids_from_results()
        want = []
        for f in raw:
            f2 = f if f in rows else (f + '+' if f + '+' in rows else f.rstrip('+'))
            if f2 in rows:
                want.append(f2)
    items = sorted({(f, rows[f][0]) for f in want})
    print(f'{len(items):,} fragments -> {IMG_DIR}')
    misses = []
    for i, (fid, cdli) in enumerate(items, 1):
        err = ebl_client.fetch_photo(fid, img_path_for(fid, cdli))
        if err:
            misses.append((fid, err))
        if i % 20 == 0 or i == len(items):
            print(f'  {i:,}/{len(items):,}  missing: {len(misses)}', flush=True)
    for fid, err in misses:
        print(f'  no photo: {fid} ({err})')


if __name__ == '__main__':
    main()
