#!/usr/bin/env python3
"""
Download the public eBL fragment dump used by every engine.

Source: "Transliterated Fragments of the Electronic Babylonian Literature Project (eBL)"
        Zenodo record 10018951 (doi:10.5281/zenodo.10018951), snapshot 2023-09-01.
        File fragments.json, 73.9 MB, md5 71538e2d86c8ba6d47f499892bb3e5d3
        (this is byte-identical to the file used in all research runs).

Saved as data/ebl_fragments.json (or $JIGSAW_DATA/ebl_fragments.json).
"""
import hashlib, os, sys, urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'engine'))
from jigsaw_paths import DATA_DIR  # noqa: E402

URL = 'https://zenodo.org/records/10018951/files/fragments.json?download=1'
MD5 = '71538e2d86c8ba6d47f499892bb3e5d3'
OUT = os.path.join(DATA_DIR, 'ebl_fragments.json')


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    if os.path.exists(OUT) and md5(OUT) == MD5:
        print(f'OK  {OUT} already present (md5 verified)')
        return
    tmp = OUT + '.part'
    print(f'Downloading {URL}\n         -> {OUT}')
    req = urllib.request.Request(URL, headers={'User-Agent': 'cuneiform-nineveh-jigsaw/1.0'})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, 'wb') as f:
        total = int(r.headers.get('Content-Length') or 0)
        got = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            got += len(b)
            if total:
                print(f'\r  {got / 1e6:6.1f} / {total / 1e6:.1f} MB', end='', flush=True)
    print()
    m = md5(tmp)
    if m != MD5:
        os.remove(tmp)
        sys.exit(f'md5 mismatch ({m} != {MD5}); Zenodo file changed? aborting')
    os.replace(tmp, OUT)
    print(f'OK  {OUT} (md5 verified)')


if __name__ == '__main__':
    main()
