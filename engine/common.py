"""
Shared fragment helpers: IDs, photo paths, calipers, scale policy, line pitch, eBL cache.
v8.2, v9 and the scripts import these instead of keeping private copies that drift apart.
"""
import functools
import glob
import json
import os
import re

import numpy as np

import ebl_client
from jigsaw_paths import DATA_DIR, IMG_DIR, SEED_DIR

CATALOG_CACHE = os.path.join(DATA_DIR, 'ebl_catalog.json')     # fresh lookups (gitignored)


# ---------------------------------------------------------------- IDs and paths
def img_path_for(fid, cdli):
    key = cdli if cdli else 'FID_' + re.sub(r'[^A-Za-z0-9._-]', '_', fid)
    return os.path.join(IMG_DIR, f'{key}.jpg')


def parse_lot(fid):
    """'K.3912' -> ('K', 3912); '1879,0708.70' -> ('1879,0708', 70)."""
    m = re.match(r'^([A-Za-z0-9,-]+?)\.(\d+)', fid)
    return (m.group(1), int(m.group(2))) if m else (fid[:4], -1)


# ---------------------------------------------------------------- eBL records
def load_ebl_cache(*extra_paths):
    """
    Merge every cached eBL lookup, newest source last, DROPPING failed lookups.
    (Old caches stored a network error as joins=[], which later read as "unjoined".)
    Keys are bare museum numbers.
    """
    out = {}
    for p in sorted(glob.glob(os.path.join(SEED_DIR, 'ebl_live_*.json'))) + list(extra_paths) + [CATALOG_CACHE]:
        if not os.path.exists(p):
            continue
        with open(p, encoding='utf-8') as f:
            raw = json.load(f)
        for k, v in raw.items():
            if not ebl_client.is_usable(v):
                continue
            k = ebl_client.bare(k)
            rec = dict(v, joins=ebl_client.parse_join_groups(v.get('joins')))
            old = out.get(k)
            if old:   # keep notes and indirect-group structure if a newer flat cache lacks them
                if not rec.get('notes'):
                    rec['notes'] = old.get('notes', '')
                if len(rec['joins']) == 1 and len(old['joins']) > 1 and \
                        ebl_client.joined_ids(rec) == ebl_client.joined_ids(old):
                    rec['joins'] = old['joins']
            out[k] = rec
    return out


@functools.lru_cache(maxsize=None)
def _records():
    return load_ebl_cache()


def is_multi_piece(fid):
    """From cached eBL records. The '+' suffix alone never appears in the database ids."""
    return ebl_client.is_multi_piece(fid, _records().get(ebl_client.bare(fid)))


def save_catalog(cache):
    tmp = CATALOG_CACHE + '.part'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(cache, f, ensure_ascii=False)
    os.replace(tmp, CATALOG_CACHE)


def split_by_status(pairs, offline=False):
    """
    Look up every fragment in `pairs` and group the pairs by ebl_client.join_status:
    {'joined': [...], 'noted': [...], 'unjoined': [...], 'unknown': [...]}, plus the record cache.
    Only 'unjoined' pairs are candidates. 'unknown' (a lookup failed) is never treated as novel.
    """
    cache = load_ebl_cache()
    failed = {} if offline else ebl_client.fetch_many({p[k] for p in pairs for k in ('a', 'b')}, cache)
    if not offline:
        save_catalog(cache)
    out = {k: [] for k in ('joined', 'noted', 'unjoined', 'unknown')}
    for p in pairs:
        a, b = ebl_client.bare(p['a']), ebl_client.bare(p['b'])
        p['ebl_status'] = ebl_client.join_status(a, b, cache.get(a), cache.get(b))
        out[p['ebl_status']].append(p)
    print('eBL status: ' + ', '.join(f'{len(v)} {k}' for k, v in out.items()) + f'; {len(failed)} lookups failed')
    return out, cache


# ---------------------------------------------------------------- calipers and scale
def load_bm_dims(ebl_json=None):
    """{museum number: (width_mm, length_mm, thickness_mm)} keyed exactly like the database ids."""
    with open(ebl_json or os.path.join(DATA_DIR, 'ebl_fragments.json'), encoding='utf-8') as f:
        raw = json.load(f)

    def mm(v):
        v = v.get('value') if isinstance(v, dict) else v
        return float(v) * 10.0 if v and v > 0 else None
    return {f['_id']: (mm(f.get('width')), mm(f.get('length')), mm(f.get('thickness'))) for f in raw}


def photo_mm_per_px(path):
    """The scale recorded in the photo file. British Museum scans are made at a true 600 or 1500 dpi, which beats reading the
    scale bar: over 160 photos the bar reader was more than 10% out on 19% (it confuses 2 cm and 5 cm bars)."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    dpi = (Image.open(path).info.get('dpi') or (0,))[0]
    return 25.4 / float(dpi) if 590 <= dpi <= 1600 else None


def without_bar(mask, bar_mask, share=0.6):
    """Blank the connected parts of `mask` that lie mostly in the scale bar's box, and keep fragments that only reach into it whole."""
    import cv2
    if (bar_mask > 0).mean() > .45:                      # no scale bar is that big: the detector caught the clay
        return mask
    n, lab = cv2.connectedComponents(mask)
    size, inside = np.bincount(lab.ravel(), minlength=n), np.bincount(lab[bar_mask > 0], minlength=n)
    drop = inside > share * size
    drop[0] = True
    return np.where(drop[lab], 0, mask).astype(np.uint8)


def calibrated_mm_per_px(mm_per_px, has_bar, dims, size_px, multi_piece):
    """
    Use the scale bar. Override it with the catalogue caliper only when the bar is missing or
    0.88-1.14x out, and never for a multi-piece join (its caliper may predate the join).
    """
    if mm_per_px is None:
        mm_per_px = 10.0 / 118.11           # 300 dpi default
    bw, bl = (dims or (None, None))[:2]
    if multi_piece or not (bw and bl and bw > 5 and bl > 5):
        return mm_per_px
    ratio = size_px * mm_per_px / max(bw, bl)
    if not has_bar or ratio < 0.88 or ratio > 1.14:
        return max(bw, bl) / size_px
    return mm_per_px


# ---------------------------------------------------------------- line pitch
def _ratio(x, y, lo):
    return max(x, y) / min(x, y) if x >= lo and y >= lo else None


def pitch_ratio(va, vb):
    """
    Line-pitch ratio of two fragments -> (ratio or None, source).
    The photo autocorrelation is the primary estimate; lines-per-height is only a fallback.
    (v8/v9 took the smaller of the two, so a clash in one was hidden by the other.)
    """
    r = _ratio(va.get('vis_pitch') or 0, vb.get('vis_pitch') or 0, 2.0)
    if r is not None:
        return r, 'visual'
    r = _ratio(va.get('atf_pitch') or 0, vb.get('atf_pitch') or 0, 1.81)
    return (r, 'atf') if r is not None else (None, 'not measured')
