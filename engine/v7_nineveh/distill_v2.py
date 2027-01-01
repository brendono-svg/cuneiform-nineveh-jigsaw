"""
Nineveh Join Engine v2 — Pure-RAM 6-Layer Distiller built on distill.py with:
1. Upgrade #6 (BM-Catalog Dimension Guard): fixes 600 DPI no-scale-bar photos AND 2cm/5cm bar misreads!
2. Dual-Face Curvelet Extraction: extracts 24D broken-only curvature curvelets from BOTH obverse & reverse!
"""
import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import os, sys, json
import numpy as np
import cv2

from geo_matcher import detect_scale_bar, measure_line_pitch_mm, measure_clay_lab, PX_PER_MM
from distill import (
    extract_contour_curvelets,
    extract_thickness_profiles,
    detect_firing_holes,
    extract_row_phase_profile,
)

def apply_bm_scale_guard(mm_per_px, has_bar, ow, oh, bm_len_mm, bm_wid_mm):
    if not (bm_len_mm and bm_wid_mm and bm_len_mm > 8 and bm_wid_mm > 8):
        return mm_per_px, 'bar' if has_bar else 'fallback_300dpi'
    if ow < 40 or oh < 40:
        return mm_per_px, 'bar' if has_bar else 'fallback_300dpi'

    bm_max = max(bm_len_mm, bm_wid_mm)
    bm_min = min(bm_len_mm, bm_wid_mm)
    px_max = max(ow, oh)
    px_min = min(ow, oh)

    if not has_bar:
        cand = 0.5 * (bm_max / px_max + bm_min / px_min)
        if 0.025 <= cand <= 0.145:
            return float(cand), 'bm_catalog_no_bar'
        return mm_per_px, 'fallback_300dpi'

    est_max = px_max * mm_per_px
    ratio = est_max / bm_max
    asp_bm = bm_max / max(1.0, bm_min)
    asp_px = px_max / max(1.0, px_min)
    asp_ok = abs(asp_bm - asp_px) / max(asp_bm, asp_px) < 0.28
    if asp_ok and 0.30 <= ratio <= 0.52:
        return float(mm_per_px * 2.5), 'bm_guard_20to50'
    if asp_ok and 2.15 <= ratio <= 2.90:
        return float(mm_per_px * 0.4), 'bm_guard_50to20'
    return mm_per_px, 'bar_verified'

def distill_jpeg_bytes_v2(img_bytes, bm_len_mm=None, bm_wid_mm=None):
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    if h < 120 or w < 120:
        return None

    raw_mm_px, cut_y, has_bar = detect_scale_bar(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = (gray > 18).astype(np.uint8) * 255
    mask[cut_y:, :] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
    comps = []
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if area > h * w * 0.004:
            comps.append((area, x, y, cw, ch, float(cent[i][0]), float(cent[i][1]), i))
    if not comps:
        return None
    comps.sort(reverse=True)
    c0 = comps[0]
    faces = [c0]
    if len(comps) >= 2:
        c1 = comps[1]
        if c1[0] >= 0.48 * c0[0] and abs(c1[5] - c0[5]) < max(c0[3], c1[3]) * 0.55:
            faces = sorted([c0, c1], key=lambda c: c[2])

    obv = faces[0]
    _, ox, oy, ow, oh, _, _, oidx = obv

    # Upgrade #6: BM-Catalog Dimension Guard!
    mm_per_px, scale_src = apply_bm_scale_guard(raw_mm_px, has_bar, ow, oh, bm_len_mm, bm_wid_mm)

    w_mm = round(ow * mm_per_px, 1)
    h_mm = round(oh * mm_per_px, 1)
    if w_mm < 10.0 or h_mm < 10.0 or w_mm > 360.0 or h_mm > 360.0:
        return None

    thick_info = extract_thickness_profiles(comps, faces, lab, mm_per_px)
    crop_obv = img[oy:oy + oh, ox:ox + ow]
    mask_obv = (lab[oy:oy + oh, ox:ox + ow] == oidx).astype(np.uint8) * 255

    pitch_mm = measure_line_pitch_mm(crop_obv, mask_obv, mm_per_px)
    clay_lab = measure_clay_lab(crop_obv, mask_obv)
    lab_img = cv2.cvtColor(crop_obv, cv2.COLOR_BGR2LAB)
    pts_lab = lab_img[mask_obv > 0]
    scorch_std = round(float(np.std(pts_lab[:, 0])), 1) if len(pts_lab) > 50 else 0.0
    firing_holes = detect_firing_holes(crop_obv, mask_obv, mm_per_px)
    row_phase = extract_row_phase_profile(crop_obv, mask_obv, mm_per_px)

    # Compact 160px obverse WebP thumbnail (~3 KB)
    sc_t = min(1.0, 160.0 / max(ow, oh))
    th_im = cv2.resize(crop_obv, (max(12, int(ow * sc_t)), max(12, int(oh * sc_t))), interpolation=cv2.INTER_AREA)
    ok_t, t_buf = cv2.imencode('.webp', th_im, [int(cv2.IMWRITE_WEBP_QUALITY), 68])
    thumb_bytes = t_buf.tobytes() if ok_t else b''

    # Dual-face 4 px/mm broken-only curvature curvelets (Obverse + Reverse!)
    sc4 = mm_per_px * PX_PER_MM
    nw, nh = max(12, int(round(ow * sc4))), max(12, int(round(oh * sc4)))
    m4 = (cv2.resize(mask_obv, (nw, nh), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
    intact_bits, curvs_obv, cnt_obv = extract_contour_curvelets(m4, win_mm=24.0, step_mm=4.0, n_samples=24)
    all_curvs = [(c['feat'], c['pts'], c['chord_ang'], c['jagged'], 0) for c in curvs_obv]

    cnt_rev_list = []
    if len(faces) >= 2:
        _, rx, ry, rw, rh, _, _, ridx = faces[1]
        mask_rev = (lab[ry:ry + rh, rx:rx + rw] == ridx).astype(np.uint8) * 255
        rnw, rnh = max(12, int(round(rw * sc4))), max(12, int(round(rh * sc4)))
        if rnw <= 2000 and rnh <= 2000:
            rm4 = (cv2.resize(mask_rev, (rnw, rnh), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
            _, curvs_rev, cnt_rev = extract_contour_curvelets(rm4, win_mm=24.0, step_mm=5.0, n_samples=24)
            all_curvs.extend([(c['feat'], c['pts'], c['chord_ang'], c['jagged'], 1) for c in curvs_rev])
            cnt_rev_list = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in cnt_rev[::2]]

    cnt_obv_list = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in cnt_obv[::2]]
    rp_list = [float(x) for x in row_phase] if len(row_phase) else []

    return {
        'mm_per_px': round(float(mm_per_px), 6),
        'scale_src': scale_src,
        'w_mm': w_mm,
        'h_mm': h_mm,
        'th_med': thick_info.get('median_mm'),
        'th_json': json.dumps(thick_info),
        'pitch_mm': round(float(pitch_mm), 2) if pitch_mm else None,
        'clay_lab': json.dumps([round(float(v), 1) for v in clay_lab]) if clay_lab is not None else json.dumps([120.0, 135.0, 140.0]),
        'scorch_std': scorch_std,
        'firing_holes': int(firing_holes),
        'intact_bits': int(intact_bits),
        'contour_json': json.dumps(cnt_obv_list),
        'rev_contour_json': json.dumps(cnt_rev_list),
        'row_phase_json': json.dumps(rp_list),
        'curvelets': all_curvs,
        'thumb_bytes': thumb_bytes,
    }
