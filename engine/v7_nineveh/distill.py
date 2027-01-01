import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import os, cv2, math, json, sqlite3
import numpy as np
from geo_matcher import detect_scale_bar, measure_line_pitch_mm, measure_clay_lab, PX_PER_MM

def extract_contour_curvelets(mask, win_mm=24.0, step_mm=4.0, n_samples=24):
    """
    Distill ONLY broken (non-intact-rim) 2D fracture contours into uniform 1mm arclength
    signed-curvature curvelets (24D normalized turning-angle vectors) + 4-bit intact-rim mask.
    Returns:
      - intact_bits: 4-bit int (1=top, 2=bot, 4=left, 8=right intact straight rims)
      - curvelets: list of dicts {feat: float32[24], pts: float32[24,2] in mm, mid_angle: float, jagged: float}
      - contour_mm: float32[M, 2] resampled at 1mm
    """
    h, w = mask.shape
    m = (mask > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return 0, [], np.zeros((0, 2), np.float32)
    raw = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float32) / PX_PER_MM  # in mm!
    if len(raw) < 30:
        return 0, [], np.zeros((0, 2), np.float32)

    # Ensure consistent CCW orientation in image coords (shoelace area > 0)
    x, y = raw[:, 0], raw[:, 1]
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    if area < 0:
        raw = raw[::-1].copy()

    # Resample closed contour at exact 1.0 mm uniform arclength intervals
    diffs = np.roll(raw, -1, axis=0) - raw
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    perim = float(cum[-1])
    if perim < win_mm + 4.0:
        return 0, [], raw
    n_pts = int(round(perim))
    s_grid = np.linspace(0.0, perim, n_pts, endpoint=False)
    rx = np.interp(s_grid, cum, np.append(raw[:, 0], raw[0, 0]))
    ry = np.interp(s_grid, cum, np.append(raw[:, 1], raw[0, 1]))
    pts = np.stack([rx, ry], axis=1).astype(np.float32)  # (N, 2) at 1mm/pt

    # Compute smooth tangent angles & signed curvature kappa(s) (rad/mm)
    # Use Gaussian-smoothed derivatives (sigma = 1.5mm)
    def circ_gauss(arr, sigma):
        rad = max(2, int(round(sigma * 3)))
        ks = np.arange(-rad, rad + 1, dtype=np.float32)
        ker = np.exp(-0.5 * (ks / sigma) ** 2)
        ker /= ker.sum()
        padded = np.concatenate([arr[-rad:], arr, arr[:rad]])
        return np.convolve(padded, ker, mode='valid')

    sx = circ_gauss(pts[:, 0], 1.5)
    sy = circ_gauss(pts[:, 1], 1.5)
    dx = 0.5 * (np.roll(sx, -1) - np.roll(sx, 1))
    dy = 0.5 * (np.roll(sy, -1) - np.roll(sy, 1))
    ddx = np.roll(sx, -1) - 2.0 * sx + np.roll(sx, 1)
    ddy = np.roll(sy, -1) - 2.0 * sy + np.roll(sy, 1)
    denom = np.power(dx * dx + dy * dy + 1e-6, 1.5)
    kappa = (dx * ddy - dy * ddx) / denom  # signed curvature in rad/mm

    # Classify straight intact rims (over +/- 6mm chord)
    k_ch = min(6, n_pts // 6)
    pa = np.roll(pts, k_ch, axis=0)
    pb = np.roll(pts, -k_ch, axis=0)
    ch = pb - pa
    ch_len = np.linalg.norm(ch, axis=1) + 1e-6
    rel = pts - pa
    perp = np.abs(rel[:, 0] * ch[:, 1] - rel[:, 1] * ch[:, 0]) / ch_len
    ang = np.abs(np.degrees(np.arctan2(ch[:, 1], ch[:, 0]))) % 90.0
    off_axis = np.minimum(ang, 90.0 - ang)
    xmin, ymin = pts[:, 0].min(), pts[:, 1].min()
    xmax, ymax = pts[:, 0].max(), pts[:, 1].max()
    near_t = (pts[:, 1] - ymin) < 1.6
    near_b = (ymax - pts[:, 1]) < 1.6
    near_l = (pts[:, 0] - xmin) < 1.6
    near_r = (xmax - pts[:, 0]) < 1.6
    is_straight = (perp < 0.45) & (off_axis < 7.0)
    is_intact = is_straight & (near_t | near_b | near_l | near_r)

    # 4-bit intact rim mask: bit set if >= 14mm of that side is straight intact rim
    intact_bits = (
        (1 if (is_straight & near_t).sum() >= 14 else 0) |
        (2 if (is_straight & near_b).sum() >= 14 else 0) |
        (4 if (is_straight & near_l).sum() >= 14 else 0) |
        (8 if (is_straight & near_r).sum() >= 14 else 0)
    )

    # Slice broken segments into overlapping win_mm (24mm) curvelets!
    W = int(round(win_mm))
    S = int(round(step_mm))
    curvelets = []
    for start in range(0, n_pts, S):
        idxs = (np.arange(start, start + W) % n_pts)
        # Reject if > 35% of window is an intact straight rim!
        if is_intact[idxs].mean() > 0.35:
            continue
        k_win = kappa[idxs]
        # Reject nearly dead-flat straight breaks (jaggedness too low -> creates tons of false matches!)
        jagged = float(np.std(k_win) + 0.5 * np.mean(np.abs(k_win)))
        if jagged < 0.025:
            continue
        # Resample k_win to n_samples if needed + include chord-angle relative orientation
        c_pts = pts[idxs].copy()
        # Mean tangent angle of the curvelet (remember cuneiform lines lock orientation to ~0 deg!)
        chord_vec = c_pts[-1] - c_pts[0]
        chord_ang = float(math.atan2(chord_vec[1], chord_vec[0]))  # radians in [-pi, pi]
        # Descriptor: 24D signed curvature (clamped to [-0.6, 0.6] rad/mm)
        feat = np.clip(k_win, -0.6, 0.6).astype(np.float32)
        curvelets.append({
            'feat': feat,
            'pts': c_pts,
            'chord_ang': chord_ang,
            'jagged': round(jagged, 4),
        })
    return intact_bits, curvelets, pts

def detect_firing_holes(crop_bgr, crop_mask, mm_per_px):
    """Detect signature British Museum Babylonian punctured ventilation/firing holes (1.2-3.2mm round dark pits)."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    eroded = cv2.erode(crop_mask, np.ones((15, 15), np.uint8), iterations=1)
    if eroded.sum() < 1000:
        return 0
    # Very dark localized circular pits relative to local clay brightness (works on dark charred clay too!)
    blur = cv2.GaussianBlur(gray, (31, 31), 0).astype(np.float32)
    diff = blur - gray.astype(np.float32)
    thresh = np.maximum(24.0, 0.36 * blur)
    dark = (diff > thresh) & (gray < 48) & (eroded > 0)
    dark_u8 = cv2.morphologyEx(dark.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(dark_u8)
    holes = 0
    px_per_mm_raw = 1.0 / max(1e-4, mm_per_px)
    min_a = (0.75 * px_per_mm_raw) ** 2 * 0.6
    max_a = (3.8 * px_per_mm_raw) ** 2 * 1.1
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if min_a <= area <= max_a:
            aspect = max(bw, bh) / max(1, min(bw, bh))
            fill = area / max(1, bw * bh)
            if aspect <= 1.65 and fill >= 0.48:
                holes += 1
    return holes

def extract_thickness_profiles(comps, faces, lab_map, mm_per_px):
    """
    Extract 16-bin 2.5D thickness profiles (mm) along top/bottom/left/right edge views of the fatcross!
    Returns dict: {'median_mm', 'top_prof', 'bot_prof', 'left_prof', 'right_prof'}
    """
    obv = faces[0]  # (area, x, y, cw, ch, cx, cy, idx)
    _, ox, oy, ow, oh, ocx, ocy, _ = obv
    profs = {'top': None, 'bot': None, 'left': None, 'right': None}
    all_meds = []
    for c in comps:
        if c in faces:
            continue
        _, x, y, cw, ch, cx, cy, idx = c
        blob = (lab_map[y:y+ch, x:x+cw] == idx)
        # Left or right side edge view: horizontally beside obverse, similar y-center
        if abs(cy - ocy) < oh * 0.35 and cw < ow * 0.78 and ch > oh * 0.55:
            # Thickness at each y row = width of clay pixels along x
            row_w = blob.sum(axis=1) * mm_per_px
            bins = np.array_split(row_w, 16)
            prof = [round(float(np.median(b)), 1) if len(b) else 0.0 for b in bins]
            side = 'left' if cx < ocx else 'right'
            if profs[side] is None:
                profs[side] = prof
                all_meds.append(float(np.median(row_w[row_w > 1.0])) if np.any(row_w > 1.0) else cw * mm_per_px)
        # Top or bottom edge view: aligned in x with obverse, shorter height
        elif abs(cx - ocx) < ow * 0.35 and ch < oh * 0.78 and cw > ow * 0.55:
            col_h = blob.sum(axis=0) * mm_per_px
            bins = np.array_split(col_h, 16)
            prof = [round(float(np.median(b)), 1) if len(b) else 0.0 for b in bins]
            # Between obverse and reverse is bottom edge; below reverse (or above obverse) is top edge
            side = 'bot' if (cy > ocy and (len(faces) < 2 or cy < faces[1][6])) else 'top'
            if profs[side] is None:
                profs[side] = prof
                all_meds.append(float(np.median(col_h[col_h > 1.0])) if np.any(col_h > 1.0) else ch * mm_per_px)
    med = round(float(np.median(all_meds)), 1) if all_meds else None
    return {'median_mm': med, **profs}

def extract_row_phase_profile(crop_bgr, crop_mask, mm_per_px):
    """
    Extract 1D vertical cuneiform wedge-row energy profile at exact 0.5 mm vertical bins
    (for Stage 2 horizontal line-phase interferometry!).
    """
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    eroded = cv2.erode(crop_mask, np.ones((9, 9), np.uint8), iterations=1)
    if eroded.sum() < 300:
        return []
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    h = crop_mask.shape[0]
    h_mm = h * mm_per_px
    n_bins = max(8, int(round(h_mm * 2.0)))  # 0.5 mm vertical resolution
    row_cnt = (eroded > 0).sum(axis=1)
    raw_prof = (gy * (eroded > 0)).sum(axis=1) / np.maximum(1, row_cnt)
    raw_prof[row_cnt < 10] = np.nan
    xs_src = np.linspace(0, h_mm, h)
    xs_dst = np.linspace(0, h_mm, n_bins)
    valid = ~np.isnan(raw_prof)
    if valid.sum() < 10:
        return []
    interp = np.interp(xs_dst, xs_src[valid], raw_prof[valid])
    interp = (interp - interp.mean()) / (interp.std() + 1e-6)
    return np.round(interp, 3).astype(np.float32)

def distill_tablet_image(img_bytes, thumb_out_path=None):
    """
    Single-pass O(N) 6-layer distillation from raw CDLI JPEG bytes!
    No raw JPEG needs to stay on disk!
    """
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    mm_per_px, cut_y, has_bar = detect_scale_bar(img)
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

    thick_info = extract_thickness_profiles(comps, faces, lab, mm_per_px)
    obv = faces[0]
    _, ox, oy, ow, oh, _, _, oidx = obv
    crop_obv = img[oy:oy+oh, ox:ox+ow]
    mask_obv = (lab[oy:oy+oh, ox:ox+ow] == oidx).astype(np.uint8) * 255

    w_mm = round(ow * mm_per_px, 1)
    h_mm = round(oh * mm_per_px, 1)
    if w_mm < 10.0 or h_mm < 10.0:
        return None

    pitch_mm = measure_line_pitch_mm(crop_obv, mask_obv, mm_per_px)
    clay_lab = measure_clay_lab(crop_obv, mask_obv)
    # Also measure clay color IQR / scorch spread (detects fire-scorched tablets like K.16457!)
    lab_img = cv2.cvtColor(crop_obv, cv2.COLOR_BGR2LAB)
    pts_lab = lab_img[mask_obv > 0]
    scorch_std = round(float(np.std(pts_lab[:, 0])), 1) if len(pts_lab) > 50 else 0.0
    firing_holes = detect_firing_holes(crop_obv, mask_obv, mm_per_px)
    row_phase = extract_row_phase_profile(crop_obv, mask_obv, mm_per_px)

    # Save tiny 160px obverse WebP thumbnail for the Quick-Sort triage wall (~3 KB!)
    if thumb_out_path:
        sc_t = min(1.0, 160.0 / max(ow, oh))
        th_im = cv2.resize(crop_obv, (max(12, int(ow*sc_t)), max(12, int(oh*sc_t))), interpolation=cv2.INTER_AREA)
        cv2.imwrite(thumb_out_path, th_im, [int(cv2.IMWRITE_WEBP_QUALITY), 68])

    # Rescale obverse mask to 4 px/mm for exact curvelets & compact binary mask storage
    sc4 = mm_per_px * PX_PER_MM
    nw, nh = max(12, int(round(ow * sc4))), max(12, int(round(oh * sc4)))
    m4 = (cv2.resize(mask_obv, (nw, nh), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
    intact_bits, curvelets, contour_mm = extract_contour_curvelets(m4)

    # Also extract reverse contour if available
    rev_contour_mm = None
    if len(faces) >= 2:
        _, rx, ry, rw, rh, _, _, ridx = faces[1]
        mask_rev = (lab[ry:ry+rh, rx:rx+rw] == ridx).astype(np.uint8) * 255
        rnw, rnh = max(12, int(round(rw * sc4))), max(12, int(round(rh * sc4)))
        rm4 = (cv2.resize(mask_rev, (rnw, rnh), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
        _, _, rev_contour_mm = extract_contour_curvelets(rm4)

    return {
        'mm_per_px': round(mm_per_px, 5),
        'has_bar': has_bar,
        'w_mm': w_mm, 'h_mm': h_mm,
        'thickness': thick_info,
        'pitch_mm': pitch_mm,
        'clay_lab': clay_lab,
        'scorch_std': scorch_std,
        'firing_holes': firing_holes,
        'intact_bits': intact_bits,
        'curvelets': curvelets,
        'contour_mm': contour_mm,
        'rev_contour_mm': rev_contour_mm,
        'row_phase': row_phase,
    }
