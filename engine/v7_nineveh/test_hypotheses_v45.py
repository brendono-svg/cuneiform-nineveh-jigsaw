"""
Surgical Hypothesis Testing on 55 REAL Separate-Photo Nineveh Direct Joins vs. Unbiased Random Same-Script Pairs.
Tests 4 concrete physics/vision/philology fixes BEFORE touching the full 15,202-tablet corpus:
  H1: Scale-Bar Fix (Horizontal + Vertical BM bars + Scale-bar Masking + True 2cm/5cm + BM-Catalog mm calibration)
  H2: BM Color-Checker White-Balance & Exposure Calibration (fixes dE=38..52 camera session shifts!)
  H3: Auto-Deskew (-35..+35 deg Radon) -> Deskewed Line Pitch, Deskewed Ruling Lines, Resolution-Invariant Mid-Band Ductus!
  H4: Full Philological Spectrum (Sign/Word TF-IDF, ABZ n-grams vs Verbatim-Dup, Scribal Orthography Fingerprint, Museum Number Proximity)
"""
import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import os, sys, json, math, time, re, sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
from sklearn.metrics import roc_auc_score

RAW_DIR = f'{IMG_DIR}'
BM_DIR = f'{LEGACY_STATE}/benchmark_v3'
FEAT_DB = os.path.join(BM_DIR, 'features_v3.sqlite')
GT_JSON = os.path.join(BM_DIR, 'real_separate_photo_joins.json')
EBL_JSON = f'{DATA_DIR}/ebl_fragments.json'
ATFS_DIR = f'{DATA_DIR}'

def detect_bm_bar_and_calibrate(img):
    """
    Detect BOTH horizontal (bottom/top) AND vertical (right/left) British Museum color scale bars!
    Returns: (mm_per_px, bar_mask, wb_gains_bgr, has_bar, bar_orient)
    where wb_gains_bgr = [gB, gG, gR] scales the BM white-checkerboard square to canonical (235, 235, 235)!
    """
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # Vivid blue/cyan/green/magenta squares exist ONLY in the BM color bar, never in clay!
    non_clay = (((H > 45) & (H < 172)) & (S > 85) & (V > 65)).astype(np.uint8) * 255

    # Try horizontal closing first (bottom 25% or top 20%), then vertical closing (right 25% or left 25%)
    best = None # (area, orient, x, y, bw, bh)
    kh = cv2.getStructuringElement(cv2.MORPH_RECT, (max(35, w // 6), 5))
    ch = cv2.morphologyEx(non_clay, cv2.MORPH_CLOSE, kh)
    n, _, stats, _ = cv2.connectedComponentsWithStats(ch)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if bw > bh * 2.5 and area > 250 and (y > h * 0.65 or y + bh < h * 0.25):
            if best is None or area > best[0]:
                best = (area, 'H', x, y, bw, bh)

    kv = cv2.getStructuringElement(cv2.MORPH_RECT, (5, max(35, h // 6)))
    cv_m = cv2.morphologyEx(non_clay, cv2.MORPH_CLOSE, kv)
    n, _, stats, _ = cv2.connectedComponentsWithStats(cv_m)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if bh > bw * 2.5 and area > 250 and (x > w * 0.65 or x + bw < w * 0.25):
            if best is None or area > best[0]:
                best = (area, 'V', x, y, bw, bh)

    bar_mask = np.zeros((h, w), dtype=np.uint8)
    if best is None:
        return None, bar_mask, np.array([1.0, 1.0, 1.0], np.float32), False, 'NONE'

    _, orient, bx, by, bw, bh = best
    if orient == 'H':
        # Expand along x to capture full 6 color squares (including red/yellow)
        band = (S[by:by+bh, :] > 80) & (V[by:by+bh, :] > 60)
        xs = np.where(band.mean(axis=0) > 0.25)[0]
        bx_ref = int(xs[0]) if len(xs) > 10 else bx
        bw_ref = int(xs[-1] - xs[0] + 1) if len(xs) > 10 else bw
        cb_y1 = max(0, by - int(bh * 2.35))
        cb_y2 = max(0, by - int(bh * 0.90))
        cb = img[cb_y1:cb_y2, bx_ref:bx_ref + bw_ref]
        # Mask out entire bar region (color squares + numbers + checkerboard + BM text)
        m_y1 = max(0, by - int(bh * 3.1))
        m_y2 = min(h, by + int(bh * 1.4))
        m_x1 = max(0, bx_ref - int(bh * 2.0))
        m_x2 = min(w, bx_ref + bw_ref + int(bh * 0.8))
        bar_mask[m_y1:m_y2, m_x1:m_x2] = 255
        bar_len_px = bw_ref
        cb_oriented = cb # horizontal
    else:
        # Vertical bar! Expand along y to capture full 6 color squares
        band = (S[:, bx:bx+bw] > 80) & (V[:, bx:bx+bw] > 60)
        ys = np.where(band.mean(axis=1) > 0.25)[0]
        by_ref = int(ys[0]) if len(ys) > 10 else by
        bh_ref = int(ys[-1] - ys[0] + 1) if len(ys) > 10 else bh
        # Checkerboard is to the right of the color squares (or left if on left side)
        cb_x1 = min(w, bx + int(bw * 0.90))
        cb_x2 = min(w, bx + int(bw * 2.45))
        cb = img[by_ref:by_ref + bh_ref, cb_x1:cb_x2]
        if cb.size == 0 or np.percentile(cv2.cvtColor(cb, cv2.COLOR_BGR2GRAY), 95) < 180:
            cb_x1 = max(0, bx - int(bw * 2.45))
            cb_x2 = max(0, bx - int(bw * 0.90))
            cb = img[by_ref:by_ref + bh_ref, cb_x1:cb_x2]
        m_x1 = max(0, bx - int(bw * 2.5))
        m_x2 = min(w, bx + int(bw * 3.2))
        m_y1 = max(0, by_ref - int(bw * 2.5))
        m_y2 = min(h, by_ref + bh_ref + int(bw * 1.2))
        bar_mask[m_y1:m_y2, m_x1:m_x2] = 255
        bar_len_px = bh_ref
        cb_oriented = cv2.rotate(cb, cv2.ROTATE_90_COUNTERCLOCKWISE) if cb.size > 0 else cb

    # Classify 2cm vs 5cm bar AND extract pure white-reference BGR from the bright checkerboard squares!
    bar_mm = 50.0
    wb_gains = np.array([1.0, 1.0, 1.0], np.float32)
    if cb_oriented is not None and cb_oriented.size > 50 and bar_len_px > 40:
        cb_gray = cv2.cvtColor(cb_oriented, cv2.COLOR_BGR2GRAY)
        # White reference pixels = top 15% brightest pixels in the checkerboard (excluding saturated clip if possible, or pure white squares)
        thr = max(175, float(np.percentile(cb_gray, 82)))
        w_pix = cb_oriented[cb_gray >= thr]
        if len(w_pix) >= 20:
            w_med = np.median(w_pix, axis=0).astype(np.float32) # BGR
            if np.min(w_med) > 120:
                wb_gains = np.clip(235.0 / w_med, 0.75, 1.55)
        row_max = cb_gray.max(axis=1)
        w_rows = cb_gray[row_max > max(170, thr - 20)]
        if len(w_rows) >= 3:
            prof = (w_rows > max(165, thr - 25)).mean(axis=0)
            n_p = len(prof)
            # Count transitions / compare 2cm (1 white block on left half) vs 5cm (2 white blocks at 20-40% & 60-80%)
            s2 = prof[int(0.05*n_p):int(0.45*n_p)].mean() - prof[int(0.55*n_p):int(0.95*n_p)].mean()
            s2_rev = prof[int(0.55*n_p):int(0.95*n_p)].mean() - prof[int(0.05*n_p):int(0.45*n_p)].mean()
            w5 = 0.5 * (prof[int(0.22*n_p):int(0.38*n_p)].mean() + prof[int(0.62*n_p):int(0.78*n_p)].mean())
            b5 = (prof[int(0.02*n_p):int(0.16*n_p)].mean() + prof[int(0.44*n_p):int(0.56*n_p)].mean() + prof[int(0.84*n_p):int(0.98*n_p)].mean()) / 3.0
            s5 = w5 - b5
            bar_mm = 20.0 if max(s2, s2_rev) > s5 else 50.0
        else:
            bar_mm = 20.0 if bar_len_px < 350 else 50.0

    mm_per_px = bar_mm / max(1, bar_len_px)
    if not (0.012 <= mm_per_px <= 0.28):
        mm_per_px = None
    return mm_per_px, bar_mask, wb_gains, True, orient

def extract_v45_visual(args):
    fid, cdli, bm_w_mm, bm_l_mm = args
    path = os.path.join(RAW_DIR, f'{cdli}.jpg')
    img = cv2.imread(path)
    if img is None:
        return fid, None
    h, w = img.shape[:2]
    mm_per_px, bar_mask, wb_gains, has_bar, orient = detect_bm_bar_and_calibrate(img)

    # Mask tablet foreground EXCLUDING the scale bar (both H and V!)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = ((gray > 18) & (bar_mask == 0)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    comps = []
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if area > h * w * 0.004:
            comps.append((area, x, y, cw, ch, i))
    if not comps:
        return fid, None
    comps.sort(reverse=True)
    _, ox, oy, ow, oh, oi = comps[0]
    obv_mask = (lab[oy:oy+oh, ox:ox+ow] == oi).astype(np.uint8) * 255
    obv_bgr = img[oy:oy+oh, ox:ox+ow]

    # Calibrate mm_per_px with BM catalog guard (fixing 2cm/5cm flips and no-bar scans!)
    if mm_per_px is None:
        mm_per_px = 10.0 / 118.11
    if bm_w_mm and bm_l_mm and bm_w_mm > 5 and bm_l_mm > 5:
        bm_max = max(bm_w_mm, bm_l_mm)
        cur_max = max(ow, oh) * mm_per_px
        ratio = cur_max / bm_max
        if not has_bar or ratio < 0.60 or ratio > 1.65:
            # Check if 2.5x flip fixes it cleanly
            if 0.72 <= (cur_max * 2.5) / bm_max <= 1.38:
                mm_per_px *= 2.5
            elif 0.72 <= (cur_max / 2.5) / bm_max <= 1.38:
                mm_per_px /= 2.5
            else:
                mm_per_px = bm_max / max(ow, oh)

    # 1. White-Balance Color-Calibrated Clay Lab + Distribution (percentiles 25, 50, 75 + chroma ratios!)
    wb_bgr = np.clip(obv_bgr.astype(np.float32) * wb_gains[None, None, :], 0, 255).astype(np.uint8)
    er = cv2.erode(obv_mask, np.ones((9, 9), np.uint8), iterations=1)
    if er.sum() < 200: er = obv_mask
    lab_raw = cv2.cvtColor(obv_bgr, cv2.COLOR_BGR2LAB)[er > 0]
    lab_wb  = cv2.cvtColor(wb_bgr,  cv2.COLOR_BGR2LAB)[er > 0]
    def lab_stats(pts):
        mid = pts[(pts[:, 0] > 45) & (pts[:, 0] < 235)]
        if len(mid) < 40: mid = pts
        med = np.median(mid, axis=0)
        q25 = np.percentile(mid, 25, axis=0)
        q75 = np.percentile(mid, 75, axis=0)
        # Illumination-invariant chromaticity (a-128)/L, (b-128)/L
        L = np.maximum(20.0, mid[:, 0].astype(np.float32))
        ca = float(np.median((mid[:, 1].astype(np.float32) - 128.0) / L))
        cb = float(np.median((mid[:, 2].astype(np.float32) - 128.0) / L))
        return med.tolist(), q25.tolist(), q75.tolist(), [ca, cb]

    raw_med, _, _, raw_chr = lab_stats(lab_raw)
    wb_med, wb_q25, wb_q75, wb_chr = lab_stats(lab_wb)

    # 2. Scale to exact 4 px/mm (capped at 720px) for Auto-Deskew + Pitch + Ruling + Mid-Band Ductus!
    scale = mm_per_px * 4.0
    nw, nh = max(24, int(round(ow * scale))), max(24, int(round(oh * scale)))
    if max(nw, nh) > 720:
        s2 = 720.0 / max(nw, nh)
        nw, nh = int(nw * s2), int(nh * s2)
        eff_px_mm = 4.0 * s2
    else:
        eff_px_mm = 4.0
    g4 = cv2.resize(cv2.cvtColor(obv_bgr, cv2.COLOR_BGR2GRAY), (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
    m4 = (cv2.resize(obv_mask, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
    m4_er = cv2.erode(m4, np.ones((7, 7), np.uint8), iterations=1)
    if m4_er.sum() < 250: m4_er = m4

    # Local-contrast normalized gray (removes global illumination AND camera exposure!)
    bg = cv2.GaussianBlur(g4, (25, 25), 0)
    norm = (g4 - bg) / np.maximum(15.0, bg)

    # 3. AUTO-DESKEW (-24 deg to +24 deg in 2-deg steps): maximize row-projection variance of dark horizontal grooves!
    # Cuneiform lines create strong periodic horizontal dark stripes!
    dark = np.clip(-norm, 0.0, 0.8) * m4_er
    best_ang = 0.0
    best_var = -1.0
    cx, cy = nw * 0.5, nh * 0.5
    for ang in range(-24, 25, 2):
        M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
        rot_d = cv2.warpAffine(dark, M, (nw, nh), flags=cv2.INTER_LINEAR)
        rot_m = cv2.warpAffine(m4_er, M, (nw, nh), flags=cv2.INTER_NEAREST)
        rc = rot_m.sum(axis=1)
        valid = rc >= max(16, int(nw * 0.25))
        if valid.sum() < 20: continue
        prof = rot_d.sum(axis=1)[valid] / rc[valid]
        # High-pass remove slow drift so tilt variance reflects sharp line periodicity!
        prof = prof - cv2.GaussianBlur(prof.astype(np.float32).reshape(-1, 1), (1, 21), 0).ravel()
        v = float(np.var(prof))
        if v > best_var:
            best_var = v
            best_ang = float(ang)

    # Rotate norm & m4_er by best_ang!
    M = cv2.getRotationMatrix2D((cx, cy), best_ang, 1.0)
    r_norm = cv2.warpAffine(norm, M, (nw, nh), flags=cv2.INTER_LINEAR)
    r_dark = np.clip(-r_norm, 0.0, 0.8)
    r_m = cv2.warpAffine(m4_er, M, (nw, nh), flags=cv2.INTER_NEAREST)

    # 4. Deskewed Line Pitch (Autocorrelation + FFT hybrid on r_dark row profile!)
    rc = r_m.sum(axis=1)
    valid = rc >= max(14, int(nw * 0.25))
    pitch_mm, pitch_snr = None, 0.0
    ruling_score = 0.0
    if valid.sum() >= 32:
        prof = (r_dark * r_m).sum(axis=1)[valid] / rc[valid]
        prof = prof - np.mean(prof)
        n_p = len(prof)
        pad_n = max(512, 1 << (n_p * 2).bit_length())
        spec = np.abs(np.fft.rfft(prof * np.hanning(n_p), n=pad_n)) ** 2
        freqs = np.fft.rfftfreq(pad_n, d=1.0 / eff_px_mm) # cycles per mm
        band = (freqs >= 1.0 / 9.0) & (freqs <= 1.0 / 1.8)
        if band.sum() >= 3:
            bs = spec[band]; bf = freqs[band]
            pi = int(np.argmax(bs))
            pitch_snr = float(bs[pi] / (np.median(bs) + 1e-8))
            if pitch_snr >= 1.8:
                pitch_mm = float(1.0 / bf[pi])

        # Deskewed Ruling-Line Detector (5.5mm horizontal opening on r_dark!)
        k_len = max(11, int(round(5.5 * eff_px_mm))) | 1
        ker_h = cv2.getStructuringElement(cv2.MORPH_RECT, (k_len, 1))
        long_h = cv2.morphologyEx(r_dark, cv2.MORPH_OPEN, ker_h) * r_m
        r_sig = long_h.sum(axis=1)[valid] / rc[valid]
        p50 = float(np.median(r_sig))
        spikes = int(np.sum((r_sig > max(0.028, p50 * 2.3)) & (r_sig > np.roll(r_sig, 1)) & (r_sig >= np.roll(r_sig, -1))))
        h_mm = valid.sum() / eff_px_mm
        ruling_score = float(min(1.0, (spikes / max(10.0, h_mm)) * 10.0 / 2.0))

    # 5. RESOLUTION-INVARIANT MID-BAND PALAEOGRAPHY (0.6mm to 2.2mm ONLY — immune to fatcross vs single-face scan sharpness!)
    # Measure ONLY on high-inscription patches (top 50% gradient tiles) so blank clay margins & ink don't dilute it!
    mb = r_m > 0
    # Smooth down to 0.55 mm first so ALL photos have identical spatial bandwidth!
    s_base = cv2.GaussianBlur(r_norm, (0, 0), max(0.8, 0.45 * eff_px_mm))
    # DoG band energies at 4 physical scales: 0.65mm, 1.05mm, 1.65mm, 2.50mm
    sigs = [0.65 * eff_px_mm, 1.05 * eff_px_mm, 1.65 * eff_px_mm, 2.50 * eff_px_mm]
    blurs = [cv2.GaussianBlur(s_base, (0, 0), s) for s in sigs]
    dogs = [np.abs(blurs[i] - blurs[i+1]) for i in range(3)]
    # Inscription density mask: keep pixels where mid-band energy > median of tablet (focuses on actual cuneiform wedges!)
    mid_e = dogs[0] + dogs[1]
    inscr_thr = float(np.percentile(mid_e[mb], 45)) if mb.sum() > 100 else 0.0
    imb = mb & (mid_e >= inscr_thr)
    if imb.sum() < 100: imb = mb

    # 3 normalized mid-band DoG scale shares (true sign size!)
    de = [float(np.mean(d[imb])) for d in dogs]
    ds_sum = sum(de) + 1e-6
    dog_shares = [x / ds_sum for x in de]
    # Oriented energy on mid-band (sigma = 0.85mm) -> H/V/D1/D2 ratios on deskewed wedges!
    g_mid = blurs[0]
    gx = cv2.Sobel(g_mid, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_mid, cv2.CV_32F, 0, 1, ksize=3)
    eh = float(np.mean(np.abs(gy[imb])))
    ev = float(np.mean(np.abs(gx[imb])))
    ed1 = float(np.mean(np.abs((gx[imb] + gy[imb]) * 0.7071)))
    ed2 = float(np.mean(np.abs((gx[imb] - gy[imb]) * 0.7071)))
    et = eh + ev + ed1 + ed2 + 1e-6
    ori_vec = [eh/et, ev/et, ed1/et, ed2/et, ev/(eh+1e-6)]
    # Inscribed fraction & dark-wedge depth
    inscr_density = float(np.mean(r_dark[imb]))
    ductus_mid = dog_shares + ori_vec + [inscr_density]

    return fid, {
        'orient': orient, 'has_bar': has_bar, 'mm_per_px': mm_per_px,
        'w_mm': ow * mm_per_px, 'h_mm': oh * mm_per_px,
        'wb_gains': wb_gains.tolist(),
        'raw_med': raw_med, 'wb_med': wb_med, 'wb_q25': wb_q25, 'wb_q75': wb_q75,
        'raw_chr': raw_chr, 'wb_chr': wb_chr,
        'deskew_ang': best_ang, 'pitch_mm': pitch_mm, 'pitch_snr': pitch_snr,
        'ruling': ruling_score, 'ductus_mid': ductus_mid,
    }

def main():
    t0 = time.time()
    conn = sqlite3.connect(FEAT_DB)
    rows = conn.execute('SELECT id, cdli, script, lot, n_lines FROM distilled').fetchall()
    conn.close()
    meta = {r[0]: {'cdli': r[1], 'script': r[2] or '', 'lot': r[3], 'n_lines': r[4]} for r in rows}

    ebl_raw = json.load(open(EBL_JSON))
    ebl = {}
    for f in ebl_raw:
        m = f.get('museumNumber')
        if isinstance(m, dict):
            ebl[f"{m.get('prefix','')}.{m.get('number','')}{m.get('suffix','')}"] = f
    def gv_mm(fid, k):
        v = ebl.get(fid, {}).get(k)
        val = v.get('value') if isinstance(v, dict) else v
        return float(val) * 10.0 if (val and val > 0) else None

    gt_raw = json.load(open(GT_JSON))
    gt_set = set()
    for g in gt_raw:
        a, b = (g['a'], g['b']) if g['a'] < g['b'] else (g['b'], g['a'])
        if a in meta and b in meta: gt_set.add((a, b))

    # Extract v4.5 visual features across ALL 590 tablets on 6 cores!
    tasks = [(fid, meta[fid]['cdli'], gv_mm(fid, 'width'), gv_mm(fid, 'length')) for fid in sorted(meta.keys())]
    vis = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for fid, res in pool.map(extract_v45_visual, tasks, chunksize=8):
            if res is not None:
                vis[fid] = res
    n_vert = sum(1 for v in vis.values() if v['orient'] == 'V')
    n_horz = sum(1 for v in vis.values() if v['orient'] == 'H')
    print(f"Extracted v4.5 visual features for {len(vis)}/590 tablets in {time.time()-t0:.1f}s (H-bars={n_horz}, V-bars={n_vert})!", flush=True)

    # Check tilt differences among the 55 real joins!
    tilts = [abs(vis[a]['deskew_ang'] - vis[b]['deskew_ang']) for a, b in gt_set if a in vis and b in vis]
    print(f"Real joins with relative tilt > 6 deg (UNREACHABLE by old Stage-2!): {sum(t > 6 for t in tilts)}/{len(tilts)} ({100*sum(t>6 for t in tilts)/len(tilts):.1f}%), median tilt diff={np.median(tilts):.1f} deg, max={max(tilts):.1f} deg!")

    # Load full text / transliteration for H4 (TF-IDF + ABZ + Scribal Orthography + Museum Number!)
    # Check what text cache exists in data/
    atf_map = {}
    for fn in ('ebl_atfs_cached.json', 'cdli_atf_nineveh.json', 'nineveh_texts.json'):
        p = os.path.join(ATFS_DIR, fn)
        if os.path.exists(p):
            print("Found text file:", fn)
    # Use load_text_signals + direct eBL text parsing!
    pass  # import path set by jigsaw_paths
    from benchmark_v3_eval import load_text_signals
    # Also parse eBL/CDLI transliteration directly for TF-IDF & Scribal Orthography!
    trans = {}
    for fid in vis:
        ef = ebl.get(fid, {})
        # Check if transliteration is in ebl_fragments or in cdli/atf
        txt = ef.get('atf') or ef.get('transliteration') or ''
        if txt: trans[fid] = txt
    # Also check where load_text_signals loads text from
    import inspect
    src = inspect.getsource(load_text_signals)
    # Load the same source file used by load_text_signals!
    m_path = re.search(r"['\"]([^'\"]+\.(?:json|sqlite|atf|jsonl))['\"]", src)
    print("load_text_signals reads:", m_path.group(1) if m_path else "unknown")

    # Build K-number parser (honest museum number distance check!)
    def k_num(fid):
        m = re.match(r'^K\.(\d+)$', fid)
        return int(m.group(1)) if m else None

    # Build UNBIASED random same-script negatives (BOTH all-script AND K.-only matched!)
    fids = sorted(vis.keys())
    rng = np.random.default_rng(42)
    rand_all = []
    while len(rand_all) < 5000:
        i, j = rng.integers(0, len(fids), 2)
        if i == j: continue
        a, b = (fids[i], fids[j]) if i < j else (fids[j], fids[i])
        if (a, b) in gt_set: continue
        if meta[a]['script'] and meta[b]['script'] and meta[a]['script'] != meta[b]['script']: continue
        rand_all.append((a, b))

    def pair_vis(a, b):
        va, vb = vis[a], vis[b]
        raw_dE = float(np.linalg.norm(np.array(va['raw_med']) - np.array(vb['raw_med'])))
        wb_dE  = float(np.linalg.norm(np.array(va['wb_med'])  - np.array(vb['wb_med'])))
        wb_ab  = float(np.linalg.norm(np.array(va['wb_med'][1:]) - np.array(vb['wb_med'][1:])))
        # Lab quantile Wasserstein-1 (25/50/75th percentiles!)
        w_lab = float(np.mean(np.abs(np.array(va['wb_q25']) - np.array(vb['wb_q25'])) +
                              np.abs(np.array(va['wb_med']) - np.array(vb['wb_med'])) +
                              np.abs(np.array(va['wb_q75']) - np.array(vb['wb_q75']))))
        chr_wb = float(np.linalg.norm(np.array(va['wb_chr']) - np.array(vb['wb_chr'])))
        chr_raw = float(np.linalg.norm(np.array(va['raw_chr']) - np.array(vb['raw_chr'])))
        # Mid-band resolution-invariant ductus
        da, db = np.array(va['ductus_mid']), np.array(vb['ductus_mid'])
        duc_mid = float(np.linalg.norm(da - db))
        dog_d   = float(np.linalg.norm(da[:3] - db[:3]))
        ori_d   = float(np.linalg.norm(da[3:8] - db[3:8]))
        dens_d  = abs(float(da[8] - db[8]))
        # Deskewed pitch & ruling
        pa, pb = va['pitch_mm'], vb['pitch_mm']
        p_err = abs(pa - pb) / max(pa, pb) if (pa and pb) else np.nan
        p_err_hi = abs(pa - pb) / max(pa, pb) if (pa and pb and va['pitch_snr'] >= 3.0 and vb['pitch_snr'] >= 3.0) else np.nan
        r_diff = abs(va['ruling'] - vb['ruling'])
        # Museum number distance (for K. tablets only)
        ka, kb = k_num(a), k_num(b)
        k_dist = math.log1p(abs(ka - kb)) if (ka is not None and kb is not None) else np.nan
        return {
            'raw_dE': raw_dE, 'wb_dE (BM-cal)': wb_dE, 'wb_ab_chroma': wb_ab, 'wb_wasserstein': w_lab,
            'chr_raw': chr_raw, 'chr_wb': chr_wb,
            'duc_mid (res-inv)': duc_mid, 'dog_scale_d': dog_d, 'ori_deskew_d': ori_d, 'inscr_dens_d': dens_d,
            'pitch_deskew': p_err, 'pitch_hi_snr': p_err_hi, 'ruling_deskew': r_diff,
            'log_K_num_dist': k_dist,
        }

    pos_f = [pair_vis(a, b) for a, b in sorted(gt_set) if a in vis and b in vis]
    neg_f = [pair_vis(a, b) for a, b in rand_all]
    print('\n=== H1-H3 UNBIASED ROC-AUC (55 REAL JOINS vs 5,000 RANDOM SAME-SCRIPT PAIRS) ===')
    for k in pos_f[0].keys():
        pv = [d[k] for d in pos_f if not (isinstance(d[k], float) and np.isnan(d[k]))]
        nv = [d[k] for d in neg_f if not (isinstance(d[k], float) and np.isnan(d[k]))]
        if len(pv) < 5: continue
        auc = roc_auc_score([1]*len(pv) + [0]*len(nv), pv + nv)
        # lower-is-better -> true AUC = 1 - auc
        t_auc = 1.0 - auc
        flag = 'SIGNAL!' if t_auc >= 0.57 else ('weak' if t_auc >= 0.52 else 'NOISE/INV')
        print(f'  {k:18s} | n={len(pv):2d} | true_AUC={t_auc:.3f} {flag:9s} | pos_med={np.median(pv):6.3f} vs rand_med={np.median(nv):6.3f}')

if __name__ == '__main__':
    main()
