#!/usr/bin/env python3
"""
Fetch fragment photographs into the photo cache ($JIGSAW_IMAGES, default data/images).

Naming convention used by every engine:
    <CDLI P-number>.jpg        from https://cdli.earth/dl/photo/<P>.jpg   (fallback: eBL photo)
    FID_<museum no.>.jpg       from https://www.ebl.lmu.de/api/fragments/<id>/photo
                               (fragments with no CDLI number; non [A-Za-z0-9._-] -> '_')

The full Kuyunjik cache is ~15k photos / ~3.6 GB in the research runs. Most
scripts also download missing photos on demand, so you can start small:

    python scripts/fetch_photos.py --ids K.17448 K.20240          # specific fragments
    python scripts/fetch_photos.py --from-results                  # all fragments named in results/v9_indirect
    python scripts/fetch_photos.py --manifest seed/photo_manifest.txt   # EXACT v9 photo set (2,883 files, ~3.6 GB)
    python scripts/fetch_photos.py --all --min-lines 4             # whole corpus (slow, be polite)

NOTE: the v9.1 expansion only considers fragments that have a cached photo, so
use --manifest to reproduce the published v9.1 numbers exactly.

Re-runs skip files already present. Use --workers to control concurrency (default 4).
"""
import argparse, glob, json, os, re, sqlite3, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'engine'))
from jigsaw_paths import DATA_DIR, IMG_DIR, V9_RESULTS  # noqa: E402

UA = {'User-Agent': 'cuneiform-nineveh-jigsaw/1.0 (research; photo cache)'}


def img_path(fid, cdli):
    key = cdli if cdli else 'FID_' + re.sub(r'[^A-Za-z0-9._-]', '_', fid)
    return os.path.join(IMG_DIR, f'{key}.jpg')


def _get(url):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
            data = r.read()
        return data if len(data) > 4000 and data[:2] == b'\xff\xd8' else None
    except Exception:
        return None


def fetch_one(item):
    fid, cdli = item
    out = img_path(fid, cdli)
    if os.path.exists(out) and os.path.getsize(out) > 4000:
        return 'skip'
    urls = []
    if cdli:
        urls.append(f'https://cdli.earth/dl/photo/{cdli}.jpg')
    urls.append(f'https://www.ebl.lmu.de/api/fragments/{urllib.parse.quote(fid)}/photo')
    for u in urls:
        data = _get(u)
        if data:
            tmp = out + '.part'
            open(tmp, 'wb').write(data)
            os.replace(tmp, out)
            return 'ok'
        time.sleep(0.2)
    return 'miss'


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
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--db', default=os.path.join(DATA_DIR, 'kuyunjik.sqlite'))
    a = ap.parse_args()

    con = sqlite3.connect(a.db)
    rows = {fid: (cdli or '', n or 0) for fid, cdli, n in con.execute('SELECT id, cdli, n_lines FROM fragments')}
    if a.all:
        want = [f for f, (_, n) in rows.items() if n >= a.min_lines]
    elif a.manifest:
        names = {l.strip() for l in open(a.manifest) if l.strip()}
        want = [f for f, (c, _) in rows.items() if os.path.basename(img_path(f, c)) in names]
    else:
        raw = a.ids if a.ids else ids_from_results()
        want = []
        for f in raw:
            f2 = f if f in rows else (f + '+' if f + '+' in rows else f.rstrip('+'))
            if f2 in rows:
                want.append(f2)
    items = sorted({(f, rows[f][0]) for f in want})
    print(f'{len(items):,} fragments -> {IMG_DIR}')
    stats = {'ok': 0, 'skip': 0, 'miss': 0}
    with ThreadPoolExecutor(a.workers) as ex:
        for i, s in enumerate(ex.map(fetch_one, items), 1):
            stats[s] += 1
            if i % 100 == 0 or i == len(items):
                print(f'\r  {i:,}/{len(items):,}  {stats}', end='', flush=True)
    print()


if __name__ == '__main__':
    main()
