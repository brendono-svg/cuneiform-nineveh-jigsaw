import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import os, sys, json, time, sqlite3, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from geo_matcher import extract_tablet_features, match_fracture_pair, render_stitched, PX_PER_MM

STORE_DIR = f'{LEGACY_STATE}/store_nb'
RAW_CACHE = f'{IMG_DIR}'
FEAT_DB = os.path.join(STORE_DIR, 'features.sqlite')
STAGE1_JSON = os.path.join(STORE_DIR, 'stage1_candidates.json')
STAGE2_JSON = os.path.join(STORE_DIR, 'stage2_judged.json')
RENDER_DIR = os.path.join(STORE_DIR, 'renders')
os.makedirs(RAW_CACHE, exist_ok=True)
os.makedirs(RENDER_DIR, exist_ok=True)

def compute_line_phase_corr(phaseA, phaseB, dy_mm):
    """
    Cuneiform Line-Phase Interferometry!
    Both phaseA and phaseB are 0.5 mm vertical gradient profiles (origin at top of fragment).
    If Fragment B sits at vertical offset dy_mm relative to A, check whether their horizontal
    cuneiform wedge rows align in phase (r -> +1) over their overlapping vertical span!
    """
    if len(phaseA) < 16 or len(phaseB) < 16:
        return None
    shift_bins = int(round(dy_mm * 2.0))  # 2 bins per mm
    # Overlap interval in A's bin coords: [max(0, shift), min(lenA, shift + lenB))
    s0 = max(0, shift_bins)
    s1 = min(len(phaseA), shift_bins + len(phaseB))
    if s1 - s0 < 20:  # need at least 10mm vertical overlap (i.e. horizontal/diagonal seam!)
        return None
    segA = phaseA[s0:s1]
    segB = phaseB[s0 - shift_bins : s1 - shift_bins]
    if segA.std() < 1e-4 or segB.std() < 1e-4:
        return None
    # Allow +/- 2 bins (+/- 1.0 mm) fine phase alignment jitter
    best_r = -1.0
    for j in (-2, -1, 0, 1, 2):
        a0 = max(0, s0 + j)
        a1 = min(len(phaseA), s1 + j)
        b0 = a0 - (shift_bins + j)
        b1 = a1 - (shift_bins + j)
        if b0 < 0 or b1 > len(phaseB) or (a1 - a0) < 18:
            continue
        sa, sb = phaseA[a0:a1], phaseB[b0:b1]
        r = float(np.corrcoef(sa, sb)[0, 1])
        if not np.isnan(r) and r > best_r:
            best_r = r
    return round(best_r, 3) if best_r > -1.0 else None

def compute_25d_thickness_mae(thA, thB, dx_mm, dy_mm, wA, hA, wB, hB):
    """
    2.5D Volumetric Cross-Section Check!
    Compare the 16-bin thickness profiles of the facing broken edges (top/bot or left/right).
    """
    cxA, cyA = wA * 0.5, hA * 0.5
    cxB, cyB = dx_mm + wB * 0.5, dy_mm + hB * 0.5
    vx, vy = cxB - cxA, cyB - cyA
    if abs(vy) >= abs(vx):
        # Vertical join: B is below A (A's bot vs B's top) or B is above A (A's top vs B's bot)
        pA = thA.get('bot' if vy > 0 else 'top')
        pB = thB.get('top' if vy > 0 else 'bot')
    else:
        # Horizontal join: B is right of A (A's right vs B's left) or B is left of A (A's left vs B's right)
        pA = thA.get('right' if vx > 0 else 'left')
        pB = thB.get('left' if vx > 0 else 'right')
    if pA and pB:
        arrA = np.array(pA, dtype=np.float32)
        arrB = np.array(pB, dtype=np.float32)
        valid = (arrA > 1.5) & (arrB > 1.5)
        if valid.sum() >= 5:
            return round(float(np.mean(np.abs(arrA[valid] - arrB[valid]))), 2)
    # Fallback to scalar median thickness difference
    mA, mB = thA.get('median_mm'), thB.get('median_mm')
    if mA and mB:
        return round(abs(mA - mB), 2)
    return None

def check_rim_collision(bitsA, bitsB, dx_mm, dy_mm, wA, hA, wB, hB):
    """
    Check if B sits directly across an INTACT STRAIGHT RIM of A (or vice versa)!
    bits: 1=top, 2=bot, 4=left, 8=right
    """
    cxA, cyA = wA * 0.5, hA * 0.5
    cxB, cyB = dx_mm + wB * 0.5, dy_mm + hB * 0.5
    vx, vy = cxB - cxA, cyB - cyA
    if abs(vy) >= abs(vx):
        if vy > 0:  # B below A
            return bool((bitsA & 2) or (bitsB & 1))
        else:       # B above A
            return bool((bitsA & 1) or (bitsB & 2))
    else:
        if vx > 0:  # B right of A
            return bool((bitsA & 8) or (bitsB & 4))
        else:       # B left of A
            return bool((bitsA & 4) or (bitsB & 8))

def run_stage2(max_cands=300):
    t0 = time.time()
    with open(STAGE1_JSON) as f:
        cands = json.load(f)[:max_cands]
    print(f"Stage 2 Judge: processing top {len(cands)} Stage-1 candidates at full 4 px/mm...")

    # Load distilled layers from SQLite
    conn = sqlite3.connect(FEAT_DB)
    dmap = {}
    for r in conn.execute('SELECT id, w_mm, h_mm, th_json, intact_bits, row_phase_json, scorch_std FROM distilled').fetchall():
        dmap[r[0]] = {
            'w_mm': r[1], 'h_mm': r[2], 'th': json.loads(r[3]),
            'intact_bits': r[4],
            'row_phase': np.array(json.loads(r[5]), dtype=np.float32) if r[5] else np.zeros(0, np.float32),
            'scorch_std': r[6],
        }
    conn.close()

    # Fetch full-res CDLI JPEGs only for the unique fragments in top Stage-1 survivors
    needed = {}
    for c in cands:
        needed[c['a']] = c['cdli_a']
        needed[c['b']] = c['cdli_b']

    def dl_one(item):
        fid, pnum = item
        out = os.path.join(RAW_CACHE, f"{pnum}.jpg")
        if os.path.exists(out) and os.path.getsize(out) > 2000:
            return fid, out
        try:
            req = urllib.request.Request(f"https://cdli.earth/dl/photo/{pnum}.jpg", headers={'User-Agent': 'NinevehJoinEngine/2.0'})
            with urllib.request.urlopen(req, timeout=14) as resp:
                data = resp.read()
            with open(out, 'wb') as f:
                f.write(data)
            return fid, out
        except Exception:
            return fid, None

    paths = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for fid, p in ex.map(dl_one, needed.items()):
            if p:
                paths[fid] = p
    print(f"Cached/fetched {len(paths)}/{len(needed)} full-res photos in {time.time()-t0:.1f}s.")

    feats = {}
    for fid, p in paths.items():
        ft = extract_tablet_features(p)
        if ft and ft['faces']:
            feats[fid] = ft

    judged = []
    for idx, c in enumerate(cands):
        a, b = c['a'], c['b']
        fa, fb = feats.get(a), feats.get(b)
        if not fa or not fb:
            continue
        m_obv = match_fracture_pair(fa['faces'][0], fb['faces'][0], angles=(-6, -3, 0, 3, 6))
        m_rev = None
        if len(fa['faces']) >= 2 and len(fb['faces']) >= 2:
            m_rev = match_fracture_pair(fa['faces'][1], fb['faces'][1], angles=(-6, -3, 0, 3, 6))
        if not m_obv and not m_rev:
            continue
        ref_m = m_obv if m_obv else m_rev
        dx_mm = ref_m['dx'] / PX_PER_MM
        dy_mm = ref_m['dy'] / PX_PER_MM
        da, db = dmap[a], dmap[b]

        dx_consistent = False
        if m_obv and m_rev and m_rev['score'] > 45:
            dx_consistent = abs(m_obv['dx'] - m_rev['dx']) < 42

        phase_r = compute_line_phase_corr(da['row_phase'], db['row_phase'], dy_mm)
        th_mae = compute_25d_thickness_mae(da['th'], db['th'], dx_mm, dy_mm, da['w_mm'], da['h_mm'], db['w_mm'], db['h_mm'])
        rim_col = check_rim_collision(da['intact_bits'], db['intact_bits'], dx_mm, dy_mm, da['w_mm'], da['h_mm'], db['w_mm'], db['h_mm'])

        rec = dict(c)
        rec.update({
            'obv': m_obv, 'rev': m_rev,
            'dx_consistent': dx_consistent,
            'phase_corr': phase_r,
            'thick_25d_mae': th_mae,
            'rim_collision': rim_col,
            'scorch_max': max(da['scorch_std'], db['scorch_std']),
            'w_a': da['w_mm'], 'h_a': da['h_mm'], 'w_b': db['w_mm'], 'h_b': db['h_mm'],
        })
        judged.append(rec)
        if (idx + 1) % 30 == 0:
            print(f"  Judged {idx+1}/{len(cands)} pairs ({time.time()-t0:.1f}s)...", flush=True)

    with open(STAGE2_JSON, 'w') as f:
        json.dump(judged, f, indent=2)
    print(f"Stage 2 Judge finished in {time.time()-t0:.1f}s -> {len(judged)} judged pairs saved to {STAGE2_JSON}")

if __name__ == '__main__':
    run_stage2()
