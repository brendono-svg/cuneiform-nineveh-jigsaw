"""
Precision v9.0 — Scale-Locked (6.0 px/mm) Scribe-Hand, Clay-Temper, Firing-Hole,
Reverse-State & Content-Independent Orthography Fingerprinter for INDIRECT (+) Same-Tablet Joins!

Completely separate from the touching-join (+) contour jigsaw solver (`engine/v8_precision/`).
Every physical lesson from v1->v8.2 is baked in:
  - Exact 1:1 6.0 px/mm calibration (NEVER resizes shards to a fixed square, preserving true wedge scale!)
  - Multi-piece photo guard (never clamps known multi-joined photos to 1889 Bezold pre-join calipers)
  - Unscorched 55-85th pct L* + min(raw, bounded_wb) CIE-Lab (immune to 612 BCE soot & BM scale-bar blowup)
  - BM flipV reverse orientation (top-over-bottom tumble) + reverse state classifier
  - Multi-scale Gabor wedge-ductus + clay-temper interior patches (16x16 mm @ 6 px/mm)
  - Firing-hole blob detector (diameter & density per cm^2)
  - Upgraded bilingual-interleaving + synonym-normalized parallel-copy detector + EAE Month/Day span extractor!
"""
import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import os, re, math
import numpy as np
import cv2
from scipy.signal import find_peaks

from common import img_path_for, calibrated_mm_per_px, photo_mm_per_px, without_bar, pitch_ratio
from test_hypotheses_v45 import detect_bm_bar_and_calibrate
from stage2_precision_jigsaw_v8 import parse_atf_col_and_breaks, compute_inscribed_height_mm

BM_IMG    = f'{IMG_DIR}'
PX_PER_MM = 6.0

# Precompute 8-orientation x 3-wavelength Gabor filter bank at 6.0 px/mm (wavelengths: 1.0, 2.0, 3.5 mm!)
_GABOR_BANK = []
for _lam_mm in (1.0, 2.0, 3.5):
    _lam_px = _lam_mm * PX_PER_MM
    _sig_px = 0.50 * _lam_px
    _ksz = max(7, int(round(_sig_px * 4.0)) | 1)
    for _oi in range(8):
        _theta = _oi * (math.pi / 8.0)
        _kern = cv2.getGaborKernel((_ksz, _ksz), _sig_px, _theta, _lam_px, 0.65, 0, ktype=cv2.CV_32F)
        _kern -= _kern.mean()
        _kn = float(np.linalg.norm(_kern)) + 1e-6
        _GABOR_BANK.append(_kern / _kn)

# Sub/superscript digits -> ASCII. eBL ATF writes u₄, du₆, tum₉; the tables below are ASCII.
_DIGITS = str.maketrans('₀₁₂₃₄₅₆₇₈₉ₓ', '0123456789x')

# Whole-token synonyms for parallel-copy detection, and logogram synonyms applied to each sign of
# a compound (U₄.14.KAM@v == UD.14.KAM). Only real graphic variants belong here: the previous
# table also merged distinct syllables (ša₂/sa, šu₂/su) and never matched subscripted keys.
_SYN_TOKEN = {'an.ge6': 'an.gi6', 'iri': 'uru', 'digir': 'dingir', 'ku3.si22': 'ku3.sig17'}
_SYN_SIGN = {'u4': 'ud', 'kam@v': 'kam', 'kam2': 'kam', 'me': 'mesz', 'meš': 'mesz', 'gub': 'du'}


def norm_token(t):
    """Canonical lower-case ASCII-digit form of one ATF token, with graphic variants merged."""
    t = t.lower().translate(_DIGITS).replace('{tum9}', '{im}')
    t = _SYN_TOKEN.get(t, t)
    if t.startswith('{'):
        return t
    return '.'.join(_SYN_SIGN.get(x, x) for x in t.split('.'))


_MONTH_IDX = {
    'bara2': 1, 'bar2': 1, 'gu4': 2, 'gud': 2, 'sig4': 3, 'szu': 4, 'šu': 4, 'ne': 5, 'izi': 5, 'kin': 6,
    'du6': 7, 'dul': 7, 'apin': 8, 'gan': 9, 'ab': 10, 'ud5': 10, 'ziz2': 11, 'aš2': 11, 'sze': 12, 'še': 12, 'diri.še': 13, 'diri': 13,
}


def _unscorched_lab(bgr, mask_b):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[mask_b]
    if len(lab) < 20:
        return np.array([128.0, 128.0, 128.0], dtype=np.float32), np.zeros(6, dtype=np.float32)
    l_lo, l_hi = np.percentile(lab[:, 0], [55, 85])
    clay = lab[(lab[:, 0] >= l_lo) & (lab[:, 0] <= l_hi)]
    if len(clay) < 20:
        clay = lab
    med = np.median(clay, axis=0).astype(np.float32)
    q = np.percentile(clay[:, 1:3], [25, 75, 90], axis=0).ravel().astype(np.float32)
    return med, q


def _visual_pitch_mm(gy_f, msk_s, eff_px):
    m = (msk_s > 0)
    cnt = m.sum(axis=1).astype(np.float32)
    valid = np.where(cnt >= 8)[0]
    if len(valid) < int(10 * eff_px):
        return 0.0
    prof = np.where(cnt >= 8, gy_f.sum(axis=1) / np.maximum(1.0, cnt), 0.0)
    p = prof[valid[0]:valid[-1] + 1]
    k = max(3, int(round(0.5 * eff_px)) | 1)
    p = cv2.GaussianBlur(p.reshape(-1, 1), (1, k), 0).ravel()
    k_lo = max(9, int(round(12.0 * eff_px)) | 1)
    p_hp = p - cv2.GaussianBlur(p.reshape(-1, 1), (1, k_lo), 0).ravel()
    ac = np.correlate(p_hp, p_hp, mode='full')[len(p_hp) - 1:]
    if ac[0] <= 1e-6:
        return 0.0
    ac /= ac[0]
    l0, l1 = max(2, int(round(2.0 * eff_px))), min(len(ac) - 1, int(round(8.5 * eff_px)))
    if l1 <= l0 + 3:
        return 0.0
    sub = ac[l0:l1]
    pks, _ = find_peaks(sub, prominence=0.05)
    if len(pks) > 0:
        top_h = float(np.max(sub[pks]))
        if top_h <= 0.03:
            return 0.0
        fund = [pk for pk in pks if sub[pk] >= top_h * 0.55] or [pks[int(np.argmax(sub[pks]))]]
        return round((l0 + int(fund[0])) / eff_px, 2)
    return 0.0


def _detect_firing_holes(gray_f, m_er, eff_px):
    """Detect circular ancient firing holes (1.0 - 2.8 mm diam, dark circular pits on clay surface)."""
    area_cm2 = max(0.25, float(m_er.sum()) / (eff_px ** 2) / 100.0)
    if float(m_er.sum()) < 200:
        return 0, 0.0, 0.0
    k_bg = max(9, int(round(4.5 * eff_px)) | 1)
    bg = cv2.GaussianBlur(gray_f, (k_bg, k_bg), 0)
    dark = ((bg - gray_f) > 36.0) & m_er
    dark_u8 = dark.astype(np.uint8) * 255
    dark_u8 = cv2.morphologyEx(dark_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(dark_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    diams = []
    min_a = math.pi * ((0.45 * eff_px) ** 2)
    max_a = math.pi * ((1.65 * eff_px) ** 2)
    for c in cnts:
        a = cv2.contourArea(c)
        if not (min_a <= a <= max_a):
            continue
        per = cv2.arcLength(c, True)
        if per <= 1e-3:
            continue
        circ = 4.0 * math.pi * a / (per * per)
        if circ >= 0.62:
            diams.append(2.0 * math.sqrt(a / math.pi) / eff_px)
    return len(diams), round(len(diams) / area_cm2, 3), round(float(np.mean(diams)), 2) if diams else 0.0


def _extract_patch_descriptors(bgr, msk, eff_px, max_patches=10):
    """
    Extract up to `max_patches` non-overlapping 14x14 mm interior patches at exact 6.0 px/mm!
    Returns (P, 36) L2-normalized float32 scribe-ductus + clay-temper descriptors + patch centers (x, y).
    """
    # Normalize image to exact PX_PER_MM (6.0 px/mm) if capped below 6.0
    if abs(eff_px - PX_PER_MM) > 0.15:
        sc = PX_PER_MM / max(0.5, eff_px)
        bgr = cv2.resize(bgr, (max(24, int(round(bgr.shape[1] * sc))), max(24, int(round(bgr.shape[0] * sc)))), interpolation=cv2.INTER_LINEAR)
        msk = (cv2.resize(msk, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8) * 255

    H, W = msk.shape
    ps = 84  # 14.0 mm x 14.0 mm @ 6.0 px/mm
    if H < ps or W < ps:
        # Smaller shard: use single central 54x54 (9mm) patch padded to 84x84 if valid
        ps_s = min(H, W, 60)
        if ps_s < 32:
            return np.zeros((0, 36), dtype=np.float32)
        cy, cx = H // 2, W // 2
        y0, x0 = max(0, cy - ps_s // 2), max(0, cx - ps_s // 2)
        sub_b = cv2.resize(bgr[y0:y0+ps_s, x0:x0+ps_s], (ps, ps), interpolation=cv2.INTER_LINEAR)
        patches = [sub_b]
    else:
        er = cv2.erode(msk, np.ones((11, 11), np.uint8), iterations=1)
        if er.sum() < 400:
            er = msk
        # Sample candidate grid centers spaced by 42 px (7 mm) where >= 85% of patch is inside mask
        cands = []
        step = 36
        for y in range(0, H - ps + 1, step):
            for x in range(0, W - ps + 1, step):
                cov = float((er[y:y+ps, x:x+ps] > 0).mean())
                if cov >= 0.80:
                    # Prefer patches with strong cuneiform detail (not blank margins)
                    g_sub = cv2.cvtColor(bgr[y:y+ps, x:x+ps], cv2.COLOR_BGR2GRAY)
                    eng = float(np.std(g_sub))
                    cands.append((eng, cov, x, y))
        if not cands:
            # Fallback to single highest-coverage patch
            best_c = (0.0, 0, 0)
            for y in range(0, H - ps + 1, max(12, (H - ps) // 4 + 1)):
                for x in range(0, W - ps + 1, max(12, (W - ps) // 4 + 1)):
                    cov = float((msk[y:y+ps, x:x+ps] > 0).mean())
                    if cov > best_c[0]:
                        best_c = (cov, x, y)
            if best_c[0] < 0.45:
                return np.zeros((0, 36), dtype=np.float32)
            cands = [(1.0, best_c[0], best_c[1], best_c[2])]
        cands.sort(reverse=True)
        # Spatially diverse top patches (center distance >= 48 px)
        chosen = []
        for _, _, x, y in cands:
            if all(abs(x - cx) >= 48 or abs(y - cy) >= 48 for cx, cy in chosen):
                chosen.append((x, y))
                if len(chosen) >= max_patches:
                    break
        patches = [bgr[y:y+ps, x:x+ps] for x, y in chosen]

    feats = []
    for p_bgr in patches:
        g = cv2.cvtColor(p_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        # Illumination-normalized grayscale (zero mean, unit std -> pure wedge/temper structure!)
        g_norm = (g - g.mean()) / (g.std() + 1e-4)

        # 1. 24-D Gabor wedge orientation & scale energies (8 orientations x 3 scales)
        gab_v = []
        for kern in _GABOR_BANK:
            resp = cv2.filter2D(g_norm, cv2.CV_32F, kern)
            gab_v.append(float(np.mean(np.abs(resp))))
        gab_arr = np.array(gab_v, dtype=np.float32)
        # Normalize per scale so orientation ratios (stylus angle!) are scale-clean
        for s_i in range(3):
            sl = gab_arr[s_i*8:(s_i+1)*8]
            gab_arr[s_i*8:(s_i+1)*8] = sl / (float(np.linalg.norm(sl)) + 1e-5)

        # 2. 6-D multi-scale clay micro-grain & directional anisotropy (LoG + Sobel H/V)
        gx = cv2.Sobel(g_norm, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g_norm, cv2.CV_32F, 0, 1, ksize=3)
        hv_ratio = float(np.mean(np.abs(gy)) / (np.mean(np.abs(gx)) + 1e-4))
        lap1 = float(np.mean(np.abs(cv2.Laplacian(g_norm, cv2.CV_32F, ksize=3))))
        g_b2 = cv2.GaussianBlur(g_norm, (5, 5), 1.0)
        lap2 = float(np.mean(np.abs(cv2.Laplacian(g_b2, cv2.CV_32F, ksize=3))))
        g_b4 = cv2.GaussianBlur(g_norm, (11, 11), 2.2)
        lap3 = float(np.mean(np.abs(cv2.Laplacian(g_b4, cv2.CV_32F, ksize=3))))
        # High-frequency grain ratio (chaff/sand temper vs fine levigated clay!)
        fine_ratio = lap1 / (lap2 + 1e-4)
        coarse_ratio = lap2 / (lap3 + 1e-4)
        tex_arr = np.array([hv_ratio * 0.5, lap1, lap2, lap3, fine_ratio * 0.3, coarse_ratio * 0.3], dtype=np.float32)

        # 3. 6-D unscorched patch Lab chromaticity + chroma spread (exposure-resistant!)
        lab_p = cv2.cvtColor(p_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        l_hi = np.percentile(lab_p[:, 0], 55)
        unsc = lab_p[lab_p[:, 0] >= l_hi]
        if len(unsc) < 20: unsc = lab_p
        a_m, b_m = (float(np.median(unsc[:, 1])) - 128.0) / 18.0, (float(np.median(unsc[:, 2])) - 128.0) / 18.0
        a_s, b_s = float(np.std(unsc[:, 1])) / 10.0, float(np.std(unsc[:, 2])) / 10.0
        l_m = (float(np.median(unsc[:, 0])) - 128.0) / 55.0
        l_s = float(np.std(unsc[:, 0])) / 35.0
        col_arr = np.array([a_m, b_m, a_s, b_s, l_m * 0.4, l_s * 0.4], dtype=np.float32)

        vec = np.concatenate([gab_arr, tex_arr, col_arr])
        vec /= (float(np.linalg.norm(vec)) + 1e-6)
        feats.append(vec)
    return np.stack(feats, axis=0).astype(np.float32)


def extract_visual_fingerprint_v9(fid, cdli, bm_dims, atf_info, is_multi_joined=False):
    """Extract complete v9.0 indirect-join physical & scribe-hand fingerprint for one tablet."""
    img_p = img_path_for(fid, cdli)
    if not os.path.exists(img_p):
        return None
    img = cv2.imread(img_p)
    if img is None:
        return None
    h, w = img.shape[:2]
    mm_per_px, bar_mask, wb_gains, has_bar, _ = detect_bm_bar_and_calibrate(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    msk = (gray > 18).astype(np.uint8) * 255
    msk = cv2.morphologyEx(msk, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    msk = cv2.morphologyEx(msk, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    msk = without_bar(msk, bar_mask)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(msk)
    comps = sorted([(stats[i][4], stats[i][0], stats[i][1], stats[i][2], stats[i][3], i)
                    for i in range(1, n) if stats[i][4] > h * w * 0.004], reverse=True)
    if not comps:
        return None
    c0, c_rev = comps[0], None
    if len(comps) >= 2 and comps[1][0] > comps[0][0] * 0.45 and abs(comps[1][1] - comps[0][1]) < max(comps[0][3], comps[1][3]) * 0.85:
        c0, c_rev = (comps[1], comps[0]) if comps[1][2] < comps[0][2] else (comps[0], comps[1])

    def crop_c(c):
        _, x, y, cw, ch, ci = c
        m = (lab[y:y+ch, x:x+cw] == ci).astype(np.uint8) * 255
        b = img[y:y+ch, x:x+cw].copy(); b[m == 0] = 0
        return b, m, cw, ch

    b_obv, m_obv, ow, oh = crop_c(c0)
    b_rev = m_rev = None
    if c_rev is not None:
        br, mr, _, _ = crop_c(c_rev)
        mr_fv = cv2.flip((cv2.resize(mr, (ow, oh), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8), 0)
        iou = float(((m_obv > 0) & (mr_fv > 0)).sum()) / max(1, ((m_obv > 0) | (mr_fv > 0)).sum())
        if iou >= 0.52:
            b_rev, m_rev = br, mr

    bw, bl, bth = bm_dims.get(fid.rstrip('+'), (None, None, None))
    mm_per_px = photo_mm_per_px(img_p) or calibrated_mm_per_px(mm_per_px, has_bar, (bw, bl), max(ow, oh), is_multi_joined or fid.endswith('+'))

    w_mm, h_mm = ow * mm_per_px, oh * mm_per_px
    if w_mm < 7.0 or h_mm < 7.0 or w_mm > 280.0 or h_mm > 280.0:
        return None

    eff_px = PX_PER_MM
    nw, nh = max(24, int(round(w_mm * eff_px))), max(24, int(round(h_mm * eff_px)))
    if max(nw, nh) > 720:
        s = 720.0 / max(nw, nh); nw, nh = int(round(nw * s)), int(round(nh * s)); eff_px *= s

    obv_s = cv2.resize(b_obv, (nw, nh), interpolation=cv2.INTER_AREA)
    msk_s = (cv2.resize(m_obv, (nw, nh), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8) * 255
    rev_s = cv2.flip(cv2.resize(b_rev, (nw, nh), interpolation=cv2.INTER_AREA), 0) if b_rev is not None else None

    k_er = max(5, int(round(2.5 * eff_px)) | 1)
    er = cv2.erode(msk_s, np.ones((k_er, k_er), np.uint8), iterations=1)
    if (er > 0).sum() < 100: er = msk_s
    m_in = er > 0

    lab_raw, q_raw = _unscorched_lab(obv_s, m_in)
    wb_safe = np.clip(np.asarray(wb_gains, dtype=np.float32), 0.85, 1.22)
    wb_obv = np.clip(obv_s.astype(np.float32) * wb_safe[None, None, :], 0, 255).astype(np.uint8)
    lab_wb, q_wb = _unscorched_lab(wb_obv, m_in)

    g_obv = cv2.cvtColor(obv_s, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grain_std = float(np.median(np.abs(cv2.Laplacian(g_obv, cv2.CV_32F, ksize=3)[m_in])))
    gx_f = np.abs(cv2.Sobel(g_obv, cv2.CV_32F, 1, 0, ksize=3)) * (msk_s > 0).astype(np.float32)
    gy_f = np.abs(cv2.Sobel(g_obv, cv2.CV_32F, 0, 1, ksize=3)) * (msk_s > 0).astype(np.float32)
    vis_pitch = _visual_pitch_mm(gy_f, msk_s, eff_px)
    h_ins = compute_inscribed_height_mm(gy_f, msk_s, eff_px, h_mm)
    ol_c = atf_info['obv_col_lines']
    atf_pitch = float(np.clip(h_ins / ol_c, 1.8, 14.0)) if ol_c >= 3 else 0.0
    hv_obv = float(gy_f[m_in].mean() / (gx_f[m_in].mean() + 1e-4))
    n_holes, hole_dens, hole_diam = _detect_firing_holes(g_obv, m_in, eff_px)

    obv_patches = _extract_patch_descriptors(obv_s, msk_s, eff_px, max_patches=10)

    # Reverse fingerprint (Lab, finish state, holes, patches!)
    rev_lab = None; rev_grain = 0.0; rev_hv = 0.0; rev_state = -1
    rev_patches = np.zeros((0, 36), dtype=np.float32)
    if rev_s is not None:
        rev_lab, _ = _unscorched_lab(rev_s, m_in)
        g_rev = cv2.cvtColor(rev_s, cv2.COLOR_BGR2GRAY).astype(np.float32)
        rev_grain = float(np.median(np.abs(cv2.Laplacian(g_rev, cv2.CV_32F, ksize=3)[m_in])))
        rgx = np.abs(cv2.Sobel(g_rev, cv2.CV_32F, 1, 0, ksize=3))[m_in].mean()
        rgy = np.abs(cv2.Sobel(g_rev, cv2.CV_32F, 0, 1, ksize=3))[m_in].mean()
        rev_hv = float(rgy / (rgx + 1e-4))
        # Reverse state: 2=inscribed (strong horizontal row anisotropy), 1=rough broken core, 0=smooth uninscribed
        if rev_hv >= 1.18 and rgy >= 18.0: rev_state = 2
        elif rev_grain >= 8.5: rev_state = 1
        else: rev_state = 0
        rn_h, rh_d, rh_dm = _detect_firing_holes(g_rev, m_in, eff_px)
        if rn_h > n_holes:
            n_holes, hole_dens, hole_diam = rn_h, rh_d, rh_dm
        rev_patches = _extract_patch_descriptors(rev_s, msk_s, eff_px, max_patches=6)

    th_mm = float(bth) if (bth and 4 <= bth <= 50) else 0.0
    return {
        'fid': fid, 'w_mm': round(w_mm, 1), 'h_mm': round(h_mm, 1), 'th_mm': round(th_mm, 1),
        'lab_raw': lab_raw, 'lab_wb': lab_wb, 'q_raw': q_raw, 'rev_lab': rev_lab,
        'grain_std': round(grain_std, 2), 'hv_obv': round(hv_obv, 3),
        'vis_pitch': round(vis_pitch, 2), 'atf_pitch': round(atf_pitch, 2),
        'n_holes': n_holes, 'hole_dens': hole_dens, 'hole_diam': hole_diam,
        'rev_grain': round(rev_grain, 2), 'rev_hv': round(rev_hv, 3), 'rev_state': rev_state,
        'obv_patches': obv_patches, 'rev_patches': rev_patches,
    }


def extract_atf_indirect_profile(atf):
    """
    Extract content-independent scribal orthography + normalized line tokens (for upgraded parallel-copy veto!)
    + EAE Month/Day canonical spans (for disjoint-span verification!).
    """
    norm_lines = []     # Stripped of bilingual interleaving & normalized synonyms
    all_toks = set()
    n_rul = n_indent = n_gloss = n_biling = n_lines = 0
    v_kam_v = v_kam = v_mesz = v_me = v_im = v_tum9 = v_u4 = v_ud = v_sa2 = v_sa = 0
    months = set()
    month_days = set()  # (month_idx, day_int) pairs for EAE exact disjoint-span check!
    cur_m = None

    for raw_ln in (atf or '').splitlines():
        s = raw_ln.strip()
        if not s: continue
        low = s.lower()
        if low.startswith('$') and 'ruling' in low:
            n_rul += 1; continue
        if low.startswith('#') or low.startswith('//') or low.startswith('@') or low.startswith('$'):
            continue
        m = re.match(r"^[0-9a-zA-Z'′+-]+\.\s+(.*)$", s)
        if not m: continue
        body = m.group(1).strip()
        n_lines += 1
        if '($___$)' in body: n_indent += 1
        if ' : ' in body: n_gloss += 1
        if '%sux' in body or '%es' in body or '%sb' in body: n_biling += 1

        # Count orthographic preferences (content-independent scribe markers!)
        v_kam_v += body.count('KAM@v')
        v_kam   += len(re.findall(r'KAM(?!@v)', body))
        v_mesz  += body.count('MEŠ')
        v_me    += len(re.findall(r'\bME\b|-ME\b', body))
        v_im    += body.count('{im}')
        v_tum9  += body.count('{tum₉}') + body.count('{tum9}')
        v_u4    += body.count('U₄')
        v_ud    += len(re.findall(r'\bUD\b', body))
        v_sa2   += body.count('ša₂')
        v_sa    += len(re.findall(r'\bša\b', body))

        # Extract EAE Month / Day coordinates!
        # Walk month names and day numbers in text order. Damage marks are dropped first, and an
        # unknown month name clears cur_m so its days are never credited to the month before.
        # Only preserved text counts: an editor's [restoration] is not evidence.
        plain = re.sub(r'\[[^\]]*(?:\]|$)|^[^\[\]]*\]', ' ', body)
        plain = re.sub(r'[#?!*°<>\\]', '', plain).translate(_DIGITS)
        for cm in re.finditer(r'\{iti\}([^\s{}]+)|(?:U4|UD)[. ](\d{1,2})(?=\.|\s|$)', plain):
            if cm.group(1):
                mk = cm.group(1).lower().rstrip('.,')
                cur_m = _MONTH_IDX.get(mk) or _MONTH_IDX.get(mk.split('.')[0])
                if cur_m:
                    months.add(cur_m)
            elif cur_m and 1 <= int(cm.group(2)) <= 30:
                month_days.add((cur_m, int(cm.group(2))))

        # Remove restored [...] text so editorial restorations never create fake overlap!
        pres = re.sub(r'\[[^\]]*\]', ' ', body)
        pres = re.sub(r'%(?:sux|es|sb|akk|n)\b|\(\$___\$\)|[?#!<>*°\\]', ' ', pres)
        raw_t = [t.lower().strip('-.,:') for t in re.split(r'[\s]+', pres) if len(t.strip('-.,:')) >= 2]
        # Synonym-normalize tokens for upgraded anti-duplicate checking!
        nt = set()
        for t in raw_t:
            if t in ('x', '...', 'diš', 'ina', 'ana', 'ša', 'u', 'ki', 'ma', 'šu', 'bi', 'nu'):
                continue
            t_norm = norm_token(t)
            nt.add(t_norm)
            all_toks.add(t_norm)
        if len(nt) >= 2:
            norm_lines.append(nt)

    def ratio(a, b):
        return (a + 0.5) / (a + b + 1.0)

    ortho_vec = np.array([
        ratio(v_kam_v, v_kam), ratio(v_mesz, v_me), ratio(v_im, v_tum9),
        ratio(v_u4, v_ud), ratio(v_sa2, v_sa),
        min(1.0, n_rul / max(1.0, n_lines)),
        min(1.0, n_indent / max(1.0, n_lines)),
        min(1.0, n_gloss / max(1.0, n_lines)),
        min(1.0, n_biling / max(1.0, n_lines)),
    ], dtype=np.float32)

    return {
        'n_lines': n_lines, 'norm_lines': norm_lines, 'all_toks': all_toks,
        'ortho_vec': ortho_vec, 'ruling_rate': round(n_rul / max(1.0, n_lines), 3),
        'months': sorted(months), 'month_days': sorted(month_days),
        'has_ortho_sig': bool((v_kam_v + v_kam + v_mesz + v_me + v_im + v_tum9 + v_u4 + v_ud + v_sa2 + v_sa) >= 3),
    }


def canonical_lines(atf):
    """{(work, line): preserved tokens} from eBL line references such as '// (Lugal-e 80-81)'."""
    out, tokens = {}, set()
    for ln in (atf or '').splitlines():
        ln = ln.strip()
        t = re.match(r"^[0-9a-zA-Z'′+-]+\.\s+(.*)$", ln)
        if t:
            body = re.sub(r'\[[^\]]*(?:\]|$)|^[^\[\]]*\]', ' ', t.group(1))        # drop restorations
            body = re.sub(r'[#?!*°<>()\\&:]|\$___\$|%\w+', ' ', body)
            tokens = {norm_token(x) for x in body.split()} - {'x', '...', '$___$', ''}
            continue
        m = re.match(r'^//\s*\((.+?)\s+(\d+)[a-z]?(?:-(\d+)[a-z]?)?\)$', ln) or \
            re.match(r'^//\s*(D .+?)\s+(\d+)[a-z]?(?:-(\d+)[a-z]?)?$', ln)
        if m:
            lo, hi = int(m.group(2)), int(m.group(3) or m.group(2))
            for k in range(lo, min(hi, lo + 60) + 1):
                out.setdefault((m.group(1), k), set()).update(tokens)
    return out


def is_parallel_copy(atf_a, atf_b, min_words=3):
    """
    Both pieces preserve the same WORDS of the same line of a work: two copies, not one tablet.
    Sharing a line is not enough. When a tablet breaks down the middle, each half keeps part of
    every line. Few fragments carry these references, so False means "no evidence", not "safe".
    """
    la, lb = canonical_lines(atf_a), canonical_lines(atf_b)
    return sum(len(la[k] & lb[k]) for k in la.keys() & lb.keys()) >= min_words


def compute_upgraded_dup_score(pa, pb):
    """
    Upgraded Anti-Duplicate Check (v9.0):
    Catches unilingual-vs-bilingual copies (K.9235 vs K.4819) AND synonym-orthography copies
    (Sm.1349 vs Sm.1946) by matching synonym-normalized preserved lines across ALL line pairs!
    Returns (n_dup_lines, dup_frac, eae_day_overlap, eae_disjoint_bonus).
    """
    la, lb = pa['norm_lines'], pb['norm_lines']
    n_dup = 0
    if la and lb:
        used_b = set()
        for sa in la:
            best_j, best_ov = -1, 0.0
            for jb, sb in enumerate(lb):
                if jb in used_b: continue
                inter = len(sa & sb)
                if inter < 2: continue
                ov = inter / min(len(sa), len(sb))
                if ov >= 0.55 and ov > best_ov:
                    best_ov = ov; best_j = jb
            if best_j >= 0:
                n_dup += 1; used_b.add(best_j)
    dup_frac = n_dup / max(1, min(len(la), len(lb)))

    # Check EAE Month-Day overlap vs disjoint adjacent span!
    mda, mdb = set(tuple(x) for x in pa['month_days']), set(tuple(x) for x in pb['month_days'])
    eae_day_ov = len(mda & mdb)
    eae_disjoint = 0.0
    if mda and mdb and eae_day_ov == 0:
        # Both cite explicit EAE Month+Day coordinates with ZERO overlap -> check month distance!
        ma, mb = set(pa['months']), set(pb['months'])
        min_mdist = min(abs(x - y) for x in ma for y in mb)
        if min_mdist <= 4:
            eae_disjoint = 1.0
    return n_dup, round(dup_frac, 3), eae_day_ov, eae_disjoint


def compute_indirect_pair_features(va, vb, pa, pb, same_pfx=0, same_lot150=0, s1_text=0.0, n_rare6=0):
    """Compute the full 22-D Indirect Same-Tablet (+) Feature Vector for pair (A, B)."""
    # 1. Patch-to-patch Top-3 Chamfer similarity on Obverse & Reverse (scribe hand + clay temper!)
    def top3_patch_sim(Pa, Pb):
        if len(Pa) == 0 or len(Pb) == 0:
            return 0.55, 0.55
        S = Pa @ Pb.T  # cosine similarity matrix (L2-normalized)
        # Symmetric top-3 best matching interior patches (resists localized scorch/erosion!)
        flat = np.sort(S.ravel())[::-1]
        top3 = float(np.mean(flat[:min(3, len(flat))]))
        mean_max = 0.5 * (float(S.max(axis=1).mean()) + float(S.max(axis=0).mean()))
        return top3, mean_max

    obv_p_top3, obv_p_chamf = top3_patch_sim(va['obv_patches'], vb['obv_patches'])
    has_both_rev = (len(va['rev_patches']) > 0 and len(vb['rev_patches']) > 0)
    rev_p_top3, rev_p_chamf = top3_patch_sim(va['rev_patches'], vb['rev_patches']) if has_both_rev else (obv_p_top3 * 0.92, obv_p_chamf * 0.92)

    # 2. Unscorched min(raw, bounded_wb) CIE-Lab clay color & reverse color
    ab_d = min(float(np.linalg.norm(va['lab_raw'][1:3] - vb['lab_raw'][1:3])),
               float(np.linalg.norm(va['lab_wb'][1:3] - vb['lab_wb'][1:3])))
    L_d  = min(float(abs(va['lab_raw'][0] - vb['lab_raw'][0])),
               float(abs(va['lab_wb'][0] - vb['lab_wb'][0])))
    q_d  = float(np.linalg.norm(va['q_raw'] - vb['q_raw']))
    rev_ab = float(np.linalg.norm(va['rev_lab'][1:3] - vb['rev_lab'][1:3])) if (va['rev_lab'] is not None and vb['rev_lab'] is not None) else ab_d
    rev_L  = float(abs(va['rev_lab'][0] - vb['rev_lab'][0])) if (va['rev_lab'] is not None and vb['rev_lab'] is not None) else L_d

    # 3. Grain, anisotropy, visual wedge pitch, firing holes, reverse finish, thickness
    grain_r = max(va['grain_std'], vb['grain_std']) / max(0.5, min(va['grain_std'], vb['grain_std']))
    hv_d = abs(va['hv_obv'] - vb['hv_obv'])
    pr, _ = pitch_ratio(va, vb)
    pitch_r = pr if pr is not None else 1.15   # neutral value when neither estimate exists

    # Firing-hole compatibility: +1 if BOTH have holes, -1 if one has >=2 holes on large area & other has 0, 0 otherwise
    ha, hb = va['n_holes'], vb['n_holes']
    if ha >= 1 and hb >= 1: hole_compat = 1.0
    elif (ha >= 3 and hb == 0) or (hb >= 3 and ha == 0): hole_compat = -1.0
    else: hole_compat = 0.0

    rev_state_match = 1.0 if (va['rev_state'] >= 0 and vb['rev_state'] >= 0 and va['rev_state'] == vb['rev_state']) else (
        -1.0 if (va['rev_state'] >= 0 and vb['rev_state'] >= 0 and abs(va['rev_state'] - vb['rev_state']) == 2) else 0.0
    )
    th_d = abs(va['th_mm'] - vb['th_mm']) if (va['th_mm'] >= 4.0 and vb['th_mm'] >= 4.0) else 2.5

    # 4. Content-independent scribal orthography + upgraded duplicate check!
    ortho_d = float(np.linalg.norm(pa['ortho_vec'] - pb['ortho_vec']))
    ruling_d = abs(pa['ruling_rate'] - pb['ruling_rate'])
    n_dup, dup_frac, eae_day_ov, eae_disjoint = compute_upgraded_dup_score(pa, pb)

    return {
        'obv_p_top3': round(obv_p_top3, 4), 'obv_p_chamf': round(obv_p_chamf, 4),
        'rev_p_top3': round(rev_p_top3, 4), 'rev_p_chamf': round(rev_p_chamf, 4),
        'ab_d': round(ab_d, 2), 'L_d': round(L_d, 2), 'q_d': round(q_d, 2),
        'rev_ab': round(rev_ab, 2), 'rev_L': round(rev_L, 2),
        'grain_r': round(grain_r, 3), 'hv_d': round(hv_d, 3), 'pitch_r': round(pitch_r, 3),
        'hole_compat': hole_compat, 'rev_state_match': rev_state_match, 'th_d': round(th_d, 2),
        'ortho_d': round(ortho_d, 3), 'ruling_d': round(ruling_d, 3),
        'n_dup': n_dup, 'dup_frac': dup_frac, 'eae_day_ov': eae_day_ov, 'eae_disjoint': eae_disjoint,
        'same_pfx': float(same_pfx), 'same_lot150': float(same_lot150),
        's1_text': round(float(s1_text), 4), 'n_rare6': float(n_rare6),
    }
