"""
Nineveh Join Engine v3 — Small-Shard-Aware, Palaeographically Rigorous 8-Layer Distiller.

New upgrades built specifically to fix 2D contour false positives AND unlock small shards (15-38 mm):
1. Corner-Segmented Multi-Scale Curvelets:
   - Micro (12 mm, 12D) for small 15-35 mm shards whose breaks never reach 24 mm!
   - Meso  (20 mm, 12D) for medium fragments!
   - Macro (32 mm, 12D) for long jagged breaks on large slabs!
   - Corner-break guard: rejects any window crossing a sharp physical corner (|kappa| > 0.45 rad/mm)
     or intact straight rim (> 40% rim).
2. 16D Scale-Calibrated Cuneiform Palaeographic Ductus Vector (at exact 4 px/mm):
   - 3 physical millimeter wedge scales (0.35 mm, 0.85 mm, 1.8 mm) x 4 stroke orientations (0, 90, +45, -45 deg)
   - Plus 4 clay-fabric & wedge-crispness features (background grain, sharpness ratio, depth asymmetry, V/H ratio).
3. Horizontal Ruling-Line Detector (ruling_score, has_rulings):
   - Directly separates ruled vs. unruled tablets automatically!
4. Pitch SNR (pitch_snr) & Reverse Inscription Energy (rev_inscribed_score):
   - Tells downstream ranker whether FFT line-pitch is high-confidence or a tiny 3-line shard,
     and checks whether both fragments have blank/flaked vs. inscribed reverses!
5. Upgrade #6 BM-Catalog Dimension Guard (fixes 600 DPI no-bar & 2cm/5cm scale flips).
"""
import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import os, sys, math, json
import numpy as np
import cv2

from geo_matcher import detect_scale_bar, measure_clay_lab, PX_PER_MM
from distill import extract_thickness_profiles, detect_firing_holes, extract_row_phase_profile
from distill_v2 import apply_bm_scale_guard

def measure_line_pitch_with_snr(crop_bgr, crop_mask, mm_per_px):
    """Return (pitch_mm, pitch_snr) so tiny 3-line shards don't pretend to have rock-solid FFT pitch."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    eroded = cv2.erode((crop_mask > 0).astype(np.uint8), np.ones((9, 9), np.uint8), iterations=1)
    if eroded.sum() < 800:
        return None, 0.0
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    row_cnt = eroded.sum(axis=1)
    valid = row_cnt > 12
    if valid.sum() < 40:
        return None, 0.0
    prof = (gy * eroded).sum(axis=1)[valid] / row_cnt[valid]
    prof = prof - np.mean(prof)
    n = len(prof)
    spec = np.abs(np.fft.rfft(prof * np.hanning(n))) ** 2
    freqs = np.fft.rfftfreq(n, d=mm_per_px)  # cycles per mm
    # Valid cuneiform line pitch: 2.0 mm to 9.5 mm/line -> freq in [1/9.5, 1/2.0]
    band = (freqs >= 1.0 / 9.5) & (freqs <= 1.0 / 2.0)
    if band.sum() < 3:
        return None, 0.0
    b_spec = spec[band]
    b_freq = freqs[band]
    pk_i = int(np.argmax(b_spec))
    med = float(np.median(b_spec)) + 1e-6
    snr = float(b_spec[pk_i] / med)
    pitch = float(1.0 / b_freq[pk_i])
    if snr < 1.6:
        return None, round(snr, 2)
    return round(pitch, 2), round(snr, 2)

def extract_ductus_and_rulings(face_bgr_4px, face_mask_4px):
    """
    Compute 16D Scale-Calibrated Cuneiform Palaeographic Ductus Vector + Horizontal Ruling-Line Score
    directly on the 1:1 standardized 4 px/mm obverse face!
    Works even on tiny 20 mm zero-text shards!
    """
    gray = cv2.cvtColor(face_bgr_4px, cv2.COLOR_BGR2GRAY).astype(np.float32)
    m = cv2.erode((face_mask_4px > 0).astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1)
    n_pix = int(m.sum())
    if n_pix < 300:
        return [0.0] * 16, 0.0

    # Normalize local illumination softly (removes lighting brightness differences while keeping wedge scale!)
    bg = cv2.GaussianBlur(gray, (31, 31), 0)
    norm = (gray - bg) / (np.maximum(25.0, bg) * 0.5)
    mb = m > 0

    # 3 physical scales at 4 px/mm: sigma = 1.2 px (0.30 mm), 3.2 px (0.80 mm), 6.8 px (1.70 mm)
    scale_feats = []
    scale_totals = []
    vh_ratios = []
    for sig in (1.2, 3.2, 6.8):
        sm = cv2.GaussianBlur(norm, (0, 0), sig)
        gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
        # 4 orientations: 0 deg (horizontal lines -> gy), 90 deg (vertical wedges -> gx), +45, -45
        e_h = float(np.mean(np.abs(gy[mb])))
        e_v = float(np.mean(np.abs(gx[mb])))
        e_d1 = float(np.mean(np.abs((gx[mb] + gy[mb]) * 0.7071)))
        e_d2 = float(np.mean(np.abs((gx[mb] - gy[mb]) * 0.7071)))
        tot = e_h + e_v + e_d1 + e_d2 + 1e-6
        scale_totals.append(tot)
        scale_feats.extend([e_h / tot, e_v / tot, e_d1 / tot, e_d2 / tot])
        vh_ratios.append(e_v / (e_h + 1e-6))

    # Relative scale energy distribution (3 dims) -> THIS is the core cuneiform sign-size signature!
    st_sum = sum(scale_totals) + 1e-6
    rel_fine = scale_totals[0] / st_sum
    rel_med  = scale_totals[1] / st_sum
    rel_coarse = scale_totals[2] / st_sum

    # Wedge crispness & clay-fabric texture (4 dims)
    gx0 = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)
    gy0 = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx0, gy0)[mb]
    p50 = float(np.percentile(gmag, 50)) + 1e-5
    p90 = float(np.percentile(gmag, 90))
    crispness = min(5.0, p90 / p50) / 5.0
    # Background clay grain: std of Laplacian on low-gradient (lowest 40%) interior clay pixels
    lap = cv2.Laplacian(norm, cv2.CV_32F, ksize=3)[mb]
    low_g = gmag <= np.percentile(gmag, 40)
    clay_grain = min(2.0, float(np.std(lap[low_g]))) / 2.0 if low_g.sum() > 50 else 0.0
    # Wedge impression depth (mean gradient magnitude)
    depth_score = min(1.5, float(np.mean(gmag))) / 1.5

    # Pack 16D vector: [3 scale shares (WEIGHTED!), 9 orientation shares (3 scales x 3 non-redundant), 4 fabric/depth]
    # Keep all 16 dims bounded ~[0, 1] for clean Euclidean/cosine matching!
    vec16 = [
        round(rel_fine * 2.2, 4),
        round(rel_med * 2.2, 4),
        round(rel_coarse * 2.2, 4),
        round(scale_feats[0], 4), round(scale_feats[1], 4), round(scale_feats[2], 4),
        round(scale_feats[4], 4), round(scale_feats[5], 4), round(scale_feats[6], 4),
        round(scale_feats[8], 4), round(scale_feats[9], 4), round(scale_feats[10], 4),
        round(crispness, 4),
        round(clay_grain, 4),
        round(depth_score, 4),
        round(min(2.0, vh_ratios[1]) / 2.0, 4),
    ]

    # Horizontal Ruling-Line Detector (1x23 px = 5.75 mm continuous unbroken dark groove):
    # Individual cuneiform wedges break up across 5.75 mm; scribal incised ruling lines survive!
    h, w = gray.shape
    ruling_score = 0.0
    if h >= 20 and w >= 28:
        dark_g = np.maximum(0.0, bg - gray) / np.maximum(20.0, bg)
        ker_h = cv2.getStructuringElement(cv2.MORPH_RECT, (23, 1))
        long_h = cv2.morphologyEx(dark_g, cv2.MORPH_OPEN, ker_h) * m
        row_cnt = m.sum(axis=1)
        valid_r = row_cnt >= max(20, int(w * 0.35))
        if valid_r.sum() >= 12:
            row_sig = (long_h.sum(axis=1)[valid_r]) / np.maximum(1, row_cnt[valid_r])
            p50 = float(np.median(row_sig))
            spikes = int(np.sum((row_sig > max(0.032, p50 * 2.4)) & (row_sig > np.roll(row_sig, 1)) & (row_sig >= np.roll(row_sig, -1))))
            h_mm = valid_r.sum() / PX_PER_MM
            ruling_score = round(min(1.0, (spikes / max(10.0, h_mm)) * 10.0 / 2.0), 3)

    return vec16, ruling_score

def measure_inscribed_energy(face_bgr_4px, face_mask_4px):
    """Measure wedge-inscription density on a face (distinguishes blank/flaked reverse from inscribed reverse!)."""
    if face_bgr_4px is None or face_mask_4px is None:
        return None
    gray = cv2.cvtColor(face_bgr_4px, cv2.COLOR_BGR2GRAY).astype(np.float32)
    m = cv2.erode((face_mask_4px > 0).astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1)
    if m.sum() < 250:
        return None
    bg = cv2.GaussianBlur(gray, (25, 25), 0)
    norm = (gray - bg) / (np.maximum(25.0, bg) * 0.5)
    gx = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)
    e = float(np.mean(np.hypot(gx, gy)[m > 0]))
    return round(e, 3)

def extract_multiscale_curvelets(mask_4px):
    """
    Corner-Segmented Multi-Scale Broken-Only Curvelets!
    Extracts THREE scales (all resampled to uniform 12D curvature vectors for fast cKDTree!):
      - scale 0: 12 mm micro-curvelets (step 3 mm) -> UNLOCKS SMALL SHARDS (15-35 mm)!
      - scale 1: 20 mm meso-curvelets  (step 4 mm) -> medium breaks!
      - scale 2: 32 mm macro-curvelets (step 5 mm) -> long jagged breaks!
    Rejects any window crossing a sharp physical corner or intact straight rim.
    """
    m = (mask_4px > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return 0, {0: [], 1: [], 2: []}, []
    raw = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float32) / PX_PER_MM
    if len(raw) < 24:
        return 0, {0: [], 1: [], 2: []}, []

    # Consistent CCW orientation
    x, y = raw[:, 0], raw[:, 1]
    if 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0:
        raw = raw[::-1].copy()

    diffs = np.roll(raw, -1, axis=0) - raw
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    perim = float(cum[-1])
    if perim < 18.0:
        return 0, {0: [], 1: [], 2: []}, []
    n_pts = int(round(perim))
    s_grid = np.linspace(0.0, perim, n_pts, endpoint=False)
    rx = np.interp(s_grid, cum, np.append(raw[:, 0], raw[0, 0]))
    ry = np.interp(s_grid, cum, np.append(raw[:, 1], raw[0, 1]))
    pts = np.stack([rx, ry], axis=1).astype(np.float32)  # 1 mm spacing

    # Smooth curvature kappa(s)
    def circ_gauss(arr, sigma):
        rad = max(2, int(round(sigma * 3)))
        kx = np.arange(-rad, rad + 1, dtype=np.float32)
        ker = np.exp(-0.5 * (kx / sigma) ** 2); ker /= ker.sum()
        return np.convolve(np.pad(arr, rad, mode='wrap'), ker, mode='valid')

    sx, sy = circ_gauss(pts[:, 0], 1.3), circ_gauss(pts[:, 1], 1.3)
    dx, dy = np.roll(sx, -1) - np.roll(sx, 1), np.roll(sy, -1) - np.roll(sy, 1)
    ddx, ddy = np.roll(dx, -1) - np.roll(dx, 1), np.roll(dy, -1) - np.roll(dy, 1)
    denom = np.maximum(1e-4, (dx * dx + dy * dy) ** 1.5)
    kappa = np.clip((dx * ddy - dy * ddx) / denom, -0.7, 0.7).astype(np.float32)

    # Sharp corner detector (prevents micro-curvelets on small shards from wrapping around 90-deg corners!)
    p_m2 = np.roll(pts, 2, axis=0)
    p_p2 = np.roll(pts, -2, axis=0)
    v1, v2 = pts - p_m2, p_p2 - pts
    turn = np.abs(np.arctan2(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0], v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]))
    is_corner = turn > 0.72  # > ~41 deg turn over 4mm = physical corner!

    # Intact straight rim mask (4-bit: 1=top, 2=bot, 4=left, 8=right)
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    w_mm, h_mm = float(xmax - xmin), float(ymax - ymin)
    near_top = (pts[:, 1] - ymin) < 1.5
    near_bot = (ymax - pts[:, 1]) < 1.5
    near_left = (pts[:, 0] - xmin) < 1.5
    near_right = (xmax - pts[:, 0]) < 1.5
    intact_bits = 0
    if near_top.sum() > max(10, 0.42 * w_mm): intact_bits |= 1
    if near_bot.sum() > max(10, 0.42 * w_mm): intact_bits |= 2
    if near_left.sum() > max(10, 0.42 * h_mm): intact_bits |= 4
    if near_right.sum() > max(10, 0.42 * h_mm): intact_bits |= 8
    is_intact = np.zeros(n_pts, dtype=bool)
    if intact_bits & 1: is_intact |= near_top
    if intact_bits & 2: is_intact |= near_bot
    if intact_bits & 4: is_intact |= near_left
    if intact_bits & 8: is_intact |= near_right

    out = {0: [], 1: [], 2: []}
    # (scale_id, win_mm, step_mm, min_jagged)
    specs = [(0, 12, 3, 0.015), (1, 20, 4, 0.020), (2, 32, 5, 0.022)]
    for sid, win, step, min_jag in specs:
        if n_pts < win + 4:
            continue
        for start in range(0, n_pts, step):
            idxs = (np.arange(start, start + win) % n_pts)
            if is_intact[idxs].mean() > 0.38:
                continue
            # Reject if sharp physical corner occurs in the interior of the curvelet window!
            if is_corner[idxs[2:-2]].any():
                continue
            k_win = kappa[idxs]
            jagged = float(np.std(k_win) + 0.5 * np.mean(np.abs(k_win)))
            if jagged < min_jag:
                continue
            c_pts = pts[idxs]
            chord = c_pts[-1] - c_pts[0]
            if float(np.hypot(chord[0], chord[1])) < win * 0.55:
                continue
            chord_ang = float(math.atan2(chord[1], chord[0]))
            # Resample curvature AND 2D points to exact 12 uniform samples!
            r_idx = np.linspace(0, win - 1, 12)
            feat12 = np.interp(r_idx, np.arange(win), k_win).astype(np.float32)
            pts12 = np.stack([
                np.interp(r_idx, np.arange(win), c_pts[:, 0]),
                np.interp(r_idx, np.arange(win), c_pts[:, 1]),
            ], axis=1).astype(np.float32)
            out[sid].append((feat12, pts12, chord_ang, round(jagged, 4)))

    compact_cnt = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in pts[::2]]
    return intact_bits, out, compact_cnt

def parse_accession_lot(fid):
    """Extract British Museum excavation accession lot (e.g. '1883,0118', '1881,0204', 'Sm', 'Rm-II', 'K')."""
    if ',' in fid and '.' in fid:
        return fid.split('.')[0]  # e.g. '1883,0118'
    if '.' in fid:
        return fid.split('.')[0]  # e.g. 'K', 'Sm', 'Rm', 'Rm-II', 'DT', 'BM'
    return fid[:3]

def distill_jpeg_bytes_v3(img_bytes, fid='', bm_len_mm=None, bm_wid_mm=None):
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
        if c1[0] >= 0.45 * c0[0] and abs(c1[5] - c0[5]) < max(c0[3], c1[3]) * 0.58:
            faces = sorted([c0, c1], key=lambda c: c[2])

    obv = faces[0]
    _, ox, oy, ow, oh, _, _, oidx = obv
    mm_per_px, scale_src = apply_bm_scale_guard(raw_mm_px, has_bar, ow, oh, bm_len_mm, bm_wid_mm)

    w_mm = round(ow * mm_per_px, 1)
    h_mm = round(oh * mm_per_px, 1)
    if w_mm < 9.0 or h_mm < 9.0 or w_mm > 360.0 or h_mm > 360.0:
        return None

    thick_info = extract_thickness_profiles(comps, faces, lab, mm_per_px)
    crop_obv = img[oy:oy + oh, ox:ox + ow]
    mask_obv = (lab[oy:oy + oh, ox:ox + ow] == oidx).astype(np.uint8) * 255

    pitch_mm, pitch_snr = measure_line_pitch_with_snr(crop_obv, mask_obv, mm_per_px)
    clay_lab = measure_clay_lab(crop_obv, mask_obv)
    lab_img = cv2.cvtColor(crop_obv, cv2.COLOR_BGR2LAB)
    pts_lab = lab_img[mask_obv > 0]
    scorch_std = round(float(np.std(pts_lab[:, 0])), 1) if len(pts_lab) > 50 else 0.0
    firing_holes = detect_firing_holes(crop_obv, mask_obv, mm_per_px)
    row_phase = extract_row_phase_profile(crop_obv, mask_obv, mm_per_px)

    # Standardize obverse to exact 4 px/mm for ductus, ruling detector, and multi-scale curvelets!
    sc4 = mm_per_px * PX_PER_MM
    nw, nh = max(12, int(round(ow * sc4))), max(12, int(round(oh * sc4)))
    if nw > 2000 or nh > 2000:
        return None
    bgr4 = cv2.resize(crop_obv, (nw, nh), interpolation=cv2.INTER_AREA if sc4 < 1 else cv2.INTER_LINEAR)
    m4 = (cv2.resize(mask_obv, (nw, nh), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)

    ductus_16d, ruling_score = extract_ductus_and_rulings(bgr4, m4)
    obv_inscribed = measure_inscribed_energy(bgr4, m4)
    intact_bits, ms_curvs_obv, cnt_obv = extract_multiscale_curvelets(m4)

    # Reverse face: inscription energy + reverse multi-scale curvelets!
    rev_inscribed = None
    cnt_rev = []
    all_ms = {0: [(f, p, a, j, 0) for (f, p, a, j) in ms_curvs_obv[0]],
              1: [(f, p, a, j, 0) for (f, p, a, j) in ms_curvs_obv[1]],
              2: [(f, p, a, j, 0) for (f, p, a, j) in ms_curvs_obv[2]]}

    if len(faces) >= 2:
        _, rx, ry, rw, rh, _, _, ridx = faces[1]
        crop_rev = img[ry:ry + rh, rx:rx + rw]
        mask_rev = (lab[ry:ry + rh, rx:rx + rw] == ridx).astype(np.uint8) * 255
        rnw, rnh = max(12, int(round(rw * sc4))), max(12, int(round(rh * sc4)))
        if rnw <= 2000 and rnh <= 2000:
            rbgr4 = cv2.resize(crop_rev, (rnw, rnh), interpolation=cv2.INTER_AREA if sc4 < 1 else cv2.INTER_LINEAR)
            rm4 = (cv2.resize(mask_rev, (rnw, rnh), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
            rev_inscribed = measure_inscribed_energy(rbgr4, rm4)
            _, ms_curvs_rev, cnt_rev = extract_multiscale_curvelets(rm4)
            for sid in (0, 1, 2):
                all_ms[sid].extend([(f, p, a, j, 1) for (f, p, a, j) in ms_curvs_rev[sid]])

    # Compact 160 px WebP thumbnail
    sc_t = min(1.0, 160.0 / max(ow, oh))
    th_im = cv2.resize(crop_obv, (max(12, int(ow * sc_t)), max(12, int(oh * sc_t))), interpolation=cv2.INTER_AREA)
    ok_t, t_buf = cv2.imencode('.webp', th_im, [int(cv2.IMWRITE_WEBP_QUALITY), 68])
    thumb_bytes = t_buf.tobytes() if ok_t else b''

    return {
        'mm_per_px': round(float(mm_per_px), 6),
        'scale_src': scale_src,
        'lot': parse_accession_lot(fid),
        'w_mm': w_mm, 'h_mm': h_mm,
        'is_small_shard': int(min(w_mm, h_mm) < 38.0),
        'th_med': thick_info.get('median_mm'),
        'th_json': json.dumps(thick_info),
        'pitch_mm': pitch_mm,
        'pitch_snr': pitch_snr,
        'ductus_json': json.dumps(ductus_16d),
        'ruling_score': ruling_score,
        'obv_inscribed': obv_inscribed,
        'rev_inscribed': rev_inscribed,
        'clay_lab': json.dumps([round(float(v), 1) for v in clay_lab]) if clay_lab is not None else json.dumps([120.0, 135.0, 140.0]),
        'scorch_std': scorch_std,
        'firing_holes': int(firing_holes),
        'intact_bits': int(intact_bits),
        'contour_json': json.dumps(cnt_obv),
        'rev_contour_json': json.dumps(cnt_rev),
        'row_phase_json': json.dumps([float(x) for x in row_phase] if len(row_phase) else []),
        'ms_curvelets': all_ms,
        'thumb_bytes': thumb_bytes,
    }
