import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import cv2
import numpy as np
import math, os

PX_PER_MM = 4.0  # 0.25 mm per pixel uniform metric grid

def detect_scale_bar(img):
    """Detect British Museum metric color scale bar and return (mm_per_px, cut_y)."""
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # Vivid blue/cyan/green/magenta squares exist ONLY in the scale bar, never in clay
    non_clay = ((H > 45) & (H < 172)) & (S > 90) & (V > 70)
    y0 = int(h * 0.78)
    roi = non_clay[y0:, :].astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 5), 5))
    closed = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, kernel)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(closed)
    best = None
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if bw > bh * 2.8 and (best is None or area > best[4]):
            best = (x, y + y0, bw, bh, area)
    if best is None:
        return 10.0 / 118.11, h, False
    bx, by, bw, bh, _ = best
    # Scan the FULL image width in the detected color-bar row band to capture ALL 6 color squares (blue..magenta)
    band = (S[by:by+bh, :] > 85) & (V[by:by+bh, :] > 65)
    xs = np.where(band.mean(axis=0) > 0.25)[0]
    bx_ref = int(xs[0]) if len(xs) > 10 else bx
    bw_ref = int(xs[-1] - xs[0] + 1) if len(xs) > 10 else bw
    # DPI-invariant British Museum scale-bar classification:
    # Look at the checkerboard row directly above the numbers (from by - 2.1*bh to by - 1.05*bh).
    # - 2cm bar (20mm): ONE white block spanning the LEFT HALF (0..50% of bar width), pure black on right half (55..95%)!
    # - 5cm bar (50mm): TWO white blocks at 20..40% and 60..80%, pure black at 0..18%, 42..58%, and 82..100%!
    cb_y1 = max(0, by - int(bh * 2.15))
    cb_y2 = max(0, by - int(bh * 1.05))
    cb = img[cb_y1:cb_y2, bx_ref:bx_ref + bw_ref]
    bar_mm = 50.0
    if cb.size > 0 and bw_ref > 40:
        cb_gray = cv2.cvtColor(cb, cv2.COLOR_BGR2GRAY)
        # Take rows that actually contain bright white pixels (>200)
        row_max = cb_gray.max(axis=1)
        w_rows = cb_gray[row_max > 200]
        if len(w_rows) >= 3:
            prof = (w_rows > 200).mean(axis=0) # 0..1 along [0..bw_ref)
            n_p = len(prof)
            # Score for 2cm bar: white in [0.05..0.45], black in [0.55..0.95]
            s2 = prof[int(0.05*n_p):int(0.45*n_p)].mean() - prof[int(0.55*n_p):int(0.95*n_p)].mean()
            # Score for 5cm bar: white in [0.22..0.38] & [0.62..0.78], black in [0.02..0.16] & [0.44..0.56] & [0.84..0.98]
            w5 = 0.5 * (prof[int(0.22*n_p):int(0.38*n_p)].mean() + prof[int(0.62*n_p):int(0.78*n_p)].mean())
            b5 = (prof[int(0.02*n_p):int(0.16*n_p)].mean() + prof[int(0.44*n_p):int(0.56*n_p)].mean() + prof[int(0.84*n_p):int(0.98*n_p)].mean()) / 3.0
            s5 = w5 - b5
            bar_mm = 20.0 if s2 > s5 else 50.0
        else:
            bar_mm = 20.0 if bw_ref < 360 else 50.0
    mm_per_px = bar_mm / max(1, bw_ref)
    if not (0.015 <= mm_per_px <= 0.25):
        mm_per_px = 10.0 / 118.11
    cut_y = max(0, by - int(bh * 2.9))
    return mm_per_px, cut_y, True

def measure_line_pitch_mm(crop_bgr, crop_mask, mm_per_px):
    """Estimate vertical spacing between cuneiform text lines (mm/line) via 1D FFT of vertical gradient."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Eroded interior mask so outer border doesn't dominate
    eroded = cv2.erode(crop_mask, np.ones((15, 15), np.uint8), iterations=1)
    if eroded.sum() < 500:
        return None
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    # Horizontal profile averaged over mask pixels per row
    row_counts = (eroded > 0).sum(axis=1)
    valid = row_counts > max(20, crop_mask.shape[1] * 0.25)
    if valid.sum() < 40:
        return None
    idx = np.where(valid)[0]
    y1, y2 = idx[0], idx[-1] + 1
    prof = (gy[y1:y2] * (eroded[y1:y2] > 0)).sum(axis=1) / np.maximum(1, row_counts[y1:y2])
    prof = prof - prof.mean()
    win = np.hanning(len(prof))
    spec = np.abs(np.fft.rfft(prof * win, n=max(512, 1 << (len(prof)*2).bit_length())))
    freqs = np.fft.rfftfreq(max(512, 1 << (len(prof)*2).bit_length()), d=mm_per_px) # cycles per mm
    # Cuneiform line spacing is physically between 1.8 mm and 6.5 mm (0.15 to 0.55 lines/mm)
    band = (freqs >= 0.15) & (freqs <= 0.55)
    if not np.any(band):
        return None
    b_spec = spec[band]
    b_freqs = freqs[band]
    peak_i = int(np.argmax(b_spec))
    snr = float(b_spec[peak_i] / (np.median(b_spec) + 1e-6))
    if snr < 2.2:
        return None
    return round(1.0 / float(b_freqs[peak_i]), 2)

def measure_clay_lab(crop_bgr, crop_mask):
    """Median CIE Lab clay color (excluding dark shadows & museum ink)."""
    eroded = cv2.erode(crop_mask, np.ones((9, 9), np.uint8), iterations=1)
    if eroded.sum() < 200:
        eroded = crop_mask
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
    pts = lab[eroded > 0]
    # Keep mid-bright pixels (L in 50..220) to ignore ink marks & deep wedge shadows
    mid = pts[(pts[:, 0] > 55) & (pts[:, 0] < 225)]
    if len(mid) < 50:
        mid = pts
    return [round(float(x), 1) for x in np.median(mid, axis=0)]

def build_fracture_fields(mask):
    """
    Given a binary mask at PX_PER_MM (4 px/mm), extract ONLY jagged/broken fracture edges
    with outward unit normals (nx, ny) and fracture weights w, masking out straight intact rims!
    """
    h, w = mask.shape
    m = (mask > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float32) # (N, 2) x,y
    N = len(cnt)
    if N < 40:
        return None
    # Compute smooth tangent and outward normal over +/- 6 px (1.5 mm) window
    k = 6
    prev_p = np.roll(cnt, k, axis=0)
    next_p = np.roll(cnt, -k, axis=0)
    tang = next_p - prev_p
    t_len = np.linalg.norm(tang, axis=1, keepdims=True) + 1e-6
    tang_u = tang / t_len
    # Outward normal: check which side of contour is outside mask
    # For OpenCV RETR_EXTERNAL (counterclockwise in image coords y-down -> actually clockwise in math coords),
    # test midpoint + normal to ensure outward direction!
    n1 = np.stack([tang_u[:, 1], -tang_u[:, 0]], axis=1)
    # Sample test points shifted by 2px along n1
    test_pts = np.round(cnt + 2.5 * n1).astype(int)
    valid_t = (test_pts[:, 0] >= 0) & (test_pts[:, 0] < w) & (test_pts[:, 1] >= 0) & (test_pts[:, 1] < h)
    in_mask_frac = np.mean([m[py, px] for px, py in test_pts[valid_t]]) if np.any(valid_t) else 0.0
    normals = -n1 if in_mask_frac > 0.5 else n1

    # Detect straight intact rims: look over a +/- 24px (6mm) chord!
    k_long = min(24, N // 6)
    p_a = np.roll(cnt, k_long, axis=0)
    p_b = np.roll(cnt, -k_long, axis=0)
    chord = p_b - p_a
    chord_len = np.linalg.norm(chord, axis=1) + 1e-6
    # Perpendicular distance of cnt[i] from chord p_a -> p_b
    rel = cnt - p_a
    perp_dist = np.abs(rel[:, 0] * chord[:, 1] - rel[:, 1] * chord[:, 0]) / chord_len
    # Angle of chord relative to horizontal (0 deg) or vertical (90 deg)
    ang_deg = np.abs(np.degrees(np.arctan2(chord[:, 1], chord[:, 0]))) % 90.0
    off_axis = np.minimum(ang_deg, 90.0 - ang_deg) # 0 = perfectly horizontal or vertical!
    # Distance to outer bounding box
    x_min, y_min = cnt[:, 0].min(), cnt[:, 1].min()
    x_max, y_max = cnt[:, 0].max(), cnt[:, 1].max()
    near_top = (cnt[:, 1] - y_min) < 6.0
    near_bot = (y_max - cnt[:, 1]) < 6.0
    near_left = (cnt[:, 0] - x_min) < 6.0
    near_right = (x_max - cnt[:, 0]) < 6.0
    near_bbox = near_top | near_bot | near_left | near_right

    # Intact rim heuristic: straight (perp_dist < 1.8px = 0.45mm), axis-aligned (off_axis < 7 deg), AND on bbox edge!
    is_intact_rim = (perp_dist < 1.8) & (off_axis < 7.0) & near_bbox
    # Also compute local curvature / jaggedness for weighting
    # Higher weight for curved/jagged breaks, lower for straight breaks, 0 for intact rims
    jagged = np.clip(perp_dist / 4.0, 0.0, 1.5) + np.clip(off_axis / 25.0, 0.0, 1.0)
    weights = np.where(is_intact_rim, 0.0, 0.6 + 1.2 * jagged).astype(np.float32)

    # Paint vector fields on grid
    fx = np.zeros((h, w), dtype=np.float32)
    fy = np.zeros((h, w), dtype=np.float32)
    fw = np.zeros((h, w), dtype=np.float32)
    xs = np.clip(np.round(cnt[:, 0]).astype(int), 0, w - 1)
    ys = np.clip(np.round(cnt[:, 1]).astype(int), 0, h - 1)
    fx[ys, xs] = weights * normals[:, 0]
    fy[ys, xs] = weights * normals[:, 1]
    fw[ys, xs] = weights
    return fx, fy, fw, float((~is_intact_rim).sum()) / PX_PER_MM

def extract_tablet_features(img_path):
    """Extract mm-calibrated obverse & reverse faces, thickness, clay color, line pitch, and fracture fields."""
    img = cv2.imread(img_path)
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
    # Identify obverse (largest, or top of top-2 if similar area & horizontally aligned)
    c0 = comps[0]
    faces = [c0]
    if len(comps) >= 2:
        c1 = comps[1]
        # Second face is reverse if area >= 55% of c0 and horizontally aligned with c0
        if c1[0] >= 0.50 * c0[0] and abs(c1[5] - c0[5]) < max(c0[3], c1[3]) * 0.5:
            faces = sorted([c0, c1], key=lambda c: c[2]) # top = obverse, bottom = reverse
    # Estimate thickness from side-edge blobs (blobs beside obverse or between obv/rev)
    obv = faces[0]
    edge_thicknesses = []
    for c in comps:
        if c in faces:
            continue
        _, x, y, cw, ch, cx, cy, _ = c
        # Left or right edge of obverse: similar y-center, narrower width
        if abs(cy - obv[6]) < obv[4] * 0.35 and cw < obv[3] * 0.75:
            edge_thicknesses.append(cw * mm_per_px)
        # Top or bottom edge: similar x-center, shorter height
        elif abs(cx - obv[5]) < obv[3] * 0.35 and ch < obv[4] * 0.75:
            edge_thicknesses.append(ch * mm_per_px)
    thickness_mm = round(float(np.median(edge_thicknesses)), 1) if edge_thicknesses else None

    face_data = []
    for area, x, y, cw, ch, cx, cy, idx in faces:
        crop_bgr = img[y:y+ch, x:x+cw]
        crop_mask = (lab[y:y+ch, x:x+cw] == idx).astype(np.uint8) * 255
        pitch = measure_line_pitch_mm(crop_bgr, crop_mask, mm_per_px)
        clay_lab = measure_clay_lab(crop_bgr, crop_mask)
        # Rescale to uniform 4 px/mm
        scale = mm_per_px * PX_PER_MM
        nw, nh = max(12, int(round(cw * scale))), max(12, int(round(ch * scale)))
        r_bgr = cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        r_mask = (cv2.resize(crop_mask, (nw, nh), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
        face_data.append({
            'bgr': r_bgr,
            'mask': r_mask,
            'w_mm': round(cw * mm_per_px, 1),
            'h_mm': round(ch * mm_per_px, 1),
            'pitch_mm': pitch,
            'clay_lab': clay_lab,
        })

    return {
        'path': img_path,
        'mm_per_px': mm_per_px,
        'has_bar': has_bar,
        'thickness_mm': thickness_mm,
        'faces': face_data,
    }

def match_fracture_pair(faceA, faceB, angles=(-5, -2.5, 0, 2.5, 5)):
    """
    Directed jagged-fracture FFT matcher at 4 px/mm!
    Only rewards complementary normals (n_A . (-n_B) > 0) on BROKEN edges, with strict non-overlap.
    """
    maskA = faceA['mask']
    maskB = faceB['mask']
    resA = build_fracture_fields(maskA)
    if resA is None:
        return None
    fxA, fyA, fwA, frac_mmA = resA
    if frac_mmA < 8.0:
        return None
    # Smooth A's fracture field outward by 3px (0.75mm) Gaussian so slightly chipped seams interlock cleanly
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    # Shift A field slightly outward (into the halo just outside A!)
    halo_fxA = cv2.GaussianBlur(fxA, (7, 7), 1.5)
    halo_fyA = cv2.GaussianBlur(fyA, (7, 7), 1.5)
    halo_fwA = cv2.GaussianBlur(fwA, (7, 7), 1.5)
    innerA = cv2.erode(maskA, np.ones((5, 5), np.uint8), iterations=1).astype(np.float32)

    hA, wA = maskA.shape
    best = None
    for ang in angles:
        if ang != 0:
            hB, wB = maskB.shape
            M = cv2.getRotationMatrix2D((wB / 2.0, hB / 2.0), ang, 1.0)
            mB = (cv2.warpAffine(maskB * 255, M, (wB, hB), flags=cv2.INTER_NEAREST) > 127).astype(np.uint8)
        else:
            mB = maskB
        resB = build_fracture_fields(mB)
        if resB is None:
            continue
        fxB, fyB, fwB, frac_mmB = resB
        if frac_mmB < 8.0:
            continue
        innerB = cv2.erode(mB, np.ones((5, 5), np.uint8), iterations=1).astype(np.float32)
        hB, wB = mB.shape
        H = 1 << (hA + hB - 1).bit_length()
        W = 1 << (wA + wB - 1).bit_length()

        # Complementary normal alignment: sum(halo_fxA * (-fxB) + halo_fyA * (-fyB))
        f_hfxA = np.fft.rfft2(halo_fxA, s=(H, W))
        f_hfyA = np.fft.rfft2(halo_fyA, s=(H, W))
        f_fxB = np.fft.rfft2(-fxB, s=(H, W))
        f_fyB = np.fft.rfft2(-fyB, s=(H, W))
        align = np.fft.irfft2(f_hfxA * np.conj(f_fxB) + f_hfyA * np.conj(f_fyB), s=(H, W))

        # Raw fracture contact length (for interpretability)
        f_hfwA = np.fft.rfft2((halo_fwA > 0.05).astype(np.float32), s=(H, W))
        f_fwB = np.fft.rfft2((fwB > 0.05).astype(np.float32), s=(H, W))
        contact_px = np.fft.irfft2(f_hfwA * np.conj(f_fwB), s=(H, W))

        # Strict interior overlap penalty
        f_inA = np.fft.rfft2(innerA, s=(H, W))
        f_inB = np.fft.rfft2(innerB, s=(H, W))
        overlap_px = np.fft.irfft2(f_inA * np.conj(f_inB), s=(H, W))

        # Max allowed interior overlap: 12 mm^2 (= 192 px^2)
        score = align - 0.15 * overlap_px
        score[overlap_px > 192] = -1e9
        score[contact_px < 28] = -1e9  # at least ~7mm jagged fracture contact

        idx = int(np.argmax(score))
        ry, rx = np.unravel_index(idx, score.shape)
        sc = float(score[ry, rx])
        if sc <= 0:
            continue
        if best is None or sc > best['score']:
            dy = int(ry if ry < hA else ry - H)
            dx = int(rx if rx < wA else rx - W)
            best = {
                'score': round(sc, 2),
                'angle': ang,
                'dx': dx,
                'dy': dy,
                'contact_mm': round(float(contact_px[ry, rx]) / PX_PER_MM, 1),
                'overlap_mm2': round(max(0.0, float(overlap_px[ry, rx])) / (PX_PER_MM ** 2), 2),
            }
    return best

def render_stitched(faceA, faceB, match, labelA, labelB, out_path, extra_text=""):
    """Render stitched 2D join visualization with seam highlight & metadata header."""
    imgA, maskA = faceA['bgr'], faceA['mask']
    imgB, maskB = faceB['bgr'], faceB['mask']
    ang, dx, dy = match['angle'], match['dx'], match['dy']
    hA, wA = imgA.shape[:2]
    hB, wB = imgB.shape[:2]
    if ang != 0:
        M = cv2.getRotationMatrix2D((wB / 2.0, hB / 2.0), ang, 1.0)
        imgB = cv2.warpAffine(imgB, M, (wB, hB))
        maskB = (cv2.warpAffine(maskB * 255, M, (wB, hB), flags=cv2.INTER_NEAREST) > 127).astype(np.uint8)
    min_x, min_y = min(0, dx), min(0, dy)
    max_x, max_y = max(wA, dx + wB), max(hA, dy + hB)
    pad = 24
    header_h = 56
    W = max_x - min_x + 2 * pad
    H = max_y - min_y + 2 * pad + header_h
    canvas = np.zeros((H, max(W, 480), 3), dtype=np.uint8)
    oxA, oyA = -min_x + pad, -min_y + pad + header_h
    oxB, oyB = dx - min_x + pad, dy - min_y + pad + header_h
    canvas[oyA:oyA+hA, oxA:oxA+wA][maskA > 0] = imgA[maskA > 0]
    canvas[oyB:oyB+hB, oxB:oxB+wB][maskB > 0] = imgB[maskB > 0]
    # Subtle outlines: green for A, cyan for B
    for m, ox, oy, col in [(maskA, oxA, oyA, (0, 220, 100)), (maskB, oxB, oyB, (255, 220, 0))]:
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            c[:, :, 0] += ox
            c[:, :, 1] += oy
        cv2.drawContours(canvas, cnts, -1, col, 1)
    cv2.putText(canvas, f"A (green): {labelA}  +  B (cyan): {labelB}", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"geo_score={match['score']}  contact={match['contact_mm']}mm  ov={match['overlap_mm2']}mm2  ang={ang}deg  {extra_text}",
                (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 230, 255), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, canvas)
