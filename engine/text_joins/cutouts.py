"""Cut each face of a fragment out of its museum photograph, at a known scale, for the light table in the app."""
import base64
import io
import os
import sys

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..'), os.path.join(HERE, '..', 'v7_nineveh'), os.path.join(HERE, '..', 'early_prototypes')]
import common  # noqa: E402

PX_PER_MM, MAX_SIDE = 14.0, 1150


def faces(img, bar_mask):
    """Every view of the fragment in the photo (one, or up to six), largest first, as (picture, mask)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m = (gray > 22).astype(np.uint8) * 255
    k = max(5, max(img.shape[:2]) // 300) | 1
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8)), cv2.MORPH_CLOSE, np.ones((k + 2, k + 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(common.without_bar(m, bar_mask))
    parts = sorted(((int(st[i][4]), i) for i in range(1, n) if st[i][4] > gray.size * .004), reverse=True)
    out = []
    for i in (i for a, i in parts if a > .2 * parts[0][0]):
        x, y, w, h = (int(v) for v in st[i][:4])
        mask = (lab[y:y + h, x:x + w] == i).astype(np.uint8) * 255
        outline, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(mask, outline, -1, 255, -1)            # fill dark signs inside the outline
        out.append((img[y:y + h, x:x + w], mask))
    return out


def cut(path, views=None):
    """-> [{'src', 'w_mm', 'h_mm'}] for each view (`views` picks some by position), or [] if the photo has no recorded scale or nothing could be cut out."""
    from test_hypotheses_v45 import detect_bm_bar_and_calibrate
    img, scale = cv2.imread(path), common.photo_mm_per_px(path)
    if img is None or not scale:
        return []
    out = []
    found = faces(img, detect_bm_bar_and_calibrate(img)[1])
    for bgr, mask in found if views is None else [found[v] for v in views]:
        h, w = mask.shape
        k = min(scale * PX_PER_MM, MAX_SIDE / max(h, w))
        size = (max(8, round(w * k)), max(8, round(h * k)))
        rgba = np.dstack([cv2.cvtColor(cv2.resize(bgr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB), cv2.resize(mask, size, interpolation=cv2.INTER_AREA)])
        buf = io.BytesIO()
        Image.fromarray(rgba).save(buf, 'WEBP', quality=74, method=6)
        out.append({'src': 'data:image/webp;base64,' + base64.b64encode(buf.getvalue()).decode(), 'w_mm': round(w * scale, 1), 'h_mm': round(h * scale, 1)})
    return out
