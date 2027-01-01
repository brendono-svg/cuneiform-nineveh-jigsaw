"""
Nineveh Join Engine v2 — Stage 2 Close-Up Judge (Memory-Safe + 4-Worker Parallel).
- Uses BM-Catalog-Guarded mm_per_px from store_epic/features.sqlite.
- Uses an LRU face cache (<=20 tablets per worker) and caps oversized composite slabs at 950 px
  so memory stays under ~400 MB and never OOMs on giant 4096x4096 FFT buffers.
- Tests Obv<->Obv, Rev<->Rev, AND Obv<->Rev cross-checks for Epic/Historical candidates!
"""
import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import os, sys, json, time, sqlite3, urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np
import cv2

from geo_matcher import extract_tablet_features, match_fracture_pair, PX_PER_MM
from stage2_judge import compute_line_phase_corr, compute_25d_thickness_mae, check_rim_collision

STORE_DIR = f'{LEGACY_STATE}/store_epic'
RAW_CACHE = f'{IMG_DIR}'
FEAT_DB = os.path.join(STORE_DIR, 'features.sqlite')
STAGE1_JSON = os.path.join(STORE_DIR, 'stage1_candidates.json')
STAGE2_JSON = os.path.join(STORE_DIR, 'stage2_judged.json')
os.makedirs(RAW_CACHE, exist_ok=True)

def rescale_faces_to_guarded(ft, guarded_mm_px, max_side=920):
    if not ft or not ft.get('faces'):
        return None
    corr = guarded_mm_px / max(1e-6, ft['mm_per_px'])
    new_faces = []
    for fc in ft['faces'][:2]:
        nw = max(12, int(round(fc['bgr'].shape[1] * corr)))
        nh = max(12, int(round(fc['bgr'].shape[0] * corr)))
        # Guard against giant 300mm+ composite slabs blowing up FFT memory
        if max(nw, nh) > max_side:
            s_cap = max_side / max(nw, nh)
            nw, nh = max(12, int(round(nw * s_cap))), max(12, int(round(nh * s_cap)))
        if abs(nw - fc['bgr'].shape[1]) > 2 or abs(nh - fc['bgr'].shape[0]) > 2:
            bgr = cv2.resize(fc['bgr'], (nw, nh), interpolation=cv2.INTER_AREA if nw < fc['bgr'].shape[1] else cv2.INTER_LINEAR)
            msk = cv2.resize(fc['mask'], (nw, nh), interpolation=cv2.INTER_NEAREST)
        else:
            bgr, msk = fc['bgr'], fc['mask']
        new_faces.append({
            'bgr': bgr, 'mask': msk,
            'w_mm': fc['w_mm'] * corr, 'h_mm': fc['h_mm'] * corr,
            'pitch_mm': (fc['pitch_mm'] * corr) if fc.get('pitch_mm') else None,
            'clay_lab': fc.get('clay_lab'),
        })
    if not new_faces:
        return None
    return {'faces': new_faces, 'mm_per_px': guarded_mm_px}

# Per-worker tiny LRU cache
_W_CACHE = OrderedDict()
_W_DMAP = None

def _init_worker(dmap):
    global _W_DMAP
    _W_DMAP = dmap

def _get_feat(fid, pnum):
    if fid in _W_CACHE:
        _W_CACHE.move_to_end(fid)
        return _W_CACHE[fid]
    p = os.path.join(RAW_CACHE, f"{pnum}.jpg")
    if not os.path.exists(p) or os.path.getsize(p) < 2000:
        return None
    try:
        ft = extract_tablet_features(p)
        res = rescale_faces_to_guarded(ft, _W_DMAP[fid]['mm_per_px'])
    except Exception:
        res = None
    _W_CACHE[fid] = res
    if len(_W_CACHE) > 18:
        _W_CACHE.popitem(last=False)
    return res

def _judge_one(c):
    a, b = c['a'], c['b']
    fa = _get_feat(a, c['cdli_a'])
    fb = _get_feat(b, c['cdli_b'])
    if not fa or not fb:
        return None
    m_obv = match_fracture_pair(fa['faces'][0], fb['faces'][0], angles=(-6, -3, 0, 3, 6))
    m_rev = None
    if len(fa['faces']) >= 2 and len(fb['faces']) >= 2:
        m_rev = match_fracture_pair(fa['faces'][1], fb['faces'][1], angles=(-6, -3, 0, 3, 6))

    best_cross = None
    cross_label = None
    if ('epic_myth' in c.get('strata', []) or 'royal_hist' in c.get('strata', [])) and (not m_obv or m_obv['score'] < 105):
        if len(fb['faces']) >= 2:
            mc = match_fracture_pair(fa['faces'][0], fb['faces'][1], angles=(-6, -3, 0, 3, 6))
            if mc and (best_cross is None or mc['score'] > best_cross['score']):
                best_cross, cross_label = mc, 'obvA_revB'
        if len(fa['faces']) >= 2:
            mc = match_fracture_pair(fa['faces'][1], fb['faces'][0], angles=(-6, -3, 0, 3, 6))
            if mc and (best_cross is None or mc['score'] > best_cross['score']):
                best_cross, cross_label = mc, 'revA_obvB'

    if not m_obv and not m_rev and not best_cross:
        return None

    ref_m = m_obv if (m_obv and (not best_cross or m_obv['score'] >= best_cross['score'] - 15)) else (best_cross or m_rev)
    dx_mm = ref_m['dx'] / PX_PER_MM
    dy_mm = ref_m['dy'] / PX_PER_MM
    da, db = _W_DMAP[a], _W_DMAP[b]

    dx_consistent = False
    if m_obv and m_rev and m_rev['score'] > 45:
        dx_consistent = abs(m_obv['dx'] - m_rev['dx']) < 42

    phase_r = compute_line_phase_corr(da['row_phase'], db['row_phase'], dy_mm)
    th_mae = compute_25d_thickness_mae(da['th'], db['th'], dx_mm, dy_mm, da['w_mm'], da['h_mm'], db['w_mm'], db['h_mm'])
    rim_col = check_rim_collision(da['intact_bits'], db['intact_bits'], dx_mm, dy_mm, da['w_mm'], da['h_mm'], db['w_mm'], db['h_mm'])

    rec = dict(c)
    rec.update({
        'obv': m_obv, 'rev': m_rev,
        'cross': best_cross, 'cross_label': cross_label,
        'dx_consistent': dx_consistent,
        'phase_corr': phase_r,
        'thick_25d_mae': th_mae,
        'rim_collision': rim_col,
        'scorch_max': max(da['scorch_std'], db['scorch_std']),
        'w_a': da['w_mm'], 'h_a': da['h_mm'], 'w_b': db['w_mm'], 'h_b': db['h_mm'],
    })
    return rec

def run_stage2(max_cands=320):
    t0 = time.time()
    with open(STAGE1_JSON) as f:
        cands = json.load(f)[:max_cands]
    print(f"Stage 2 v2 (Parallel Lean-RAM): judging {len(cands)} stratified Nineveh candidates...", flush=True)

    conn = sqlite3.connect(FEAT_DB)
    dmap = {}
    for r in conn.execute('SELECT id, mm_per_px, w_mm, h_mm, th_json, intact_bits, row_phase_json, scorch_std FROM distilled').fetchall():
        dmap[r[0]] = {
            'mm_per_px': r[1], 'w_mm': r[2], 'h_mm': r[3], 'th': json.loads(r[4]),
            'intact_bits': r[5],
            'row_phase': np.array(json.loads(r[6]), dtype=np.float32) if r[6] else np.zeros(0, np.float32),
            'scorch_std': r[7],
        }
    conn.close()

    # Ensure any remaining uncached photos are fetched first
    needed = {}
    for c in cands:
        needed[c['a']] = c['cdli_a']
        needed[c['b']] = c['cdli_b']
    missing = [(fid, p) for fid, p in needed.items() if not (os.path.exists(os.path.join(RAW_CACHE, f"{p}.jpg")) and os.path.getsize(os.path.join(RAW_CACHE, f"{p}.jpg")) > 2000)]
    if missing:
        def dl(it):
            _, pnum = it
            try:
                req = urllib.request.Request(f"https://cdli.earth/dl/photo/{pnum}.jpg", headers={'User-Agent': 'NinevehJoinEngine/2.5'})
                with urllib.request.urlopen(req, timeout=12) as resp:
                    open(os.path.join(RAW_CACHE, f"{pnum}.jpg"), 'wb').write(resp.read())
            except Exception:
                pass
        with ThreadPoolExecutor(max_workers=12) as ex:
            list(ex.map(dl, missing))
    print(f"All cached photos ready ({len(needed)-len(missing)} already cached, fetched {len(missing)}) in {time.time()-t0:.1f}s.", flush=True)

    judged = []
    with ProcessPoolExecutor(max_workers=4, initializer=_init_worker, initargs=(dmap,)) as pool:
        for idx, rec in enumerate(pool.map(_judge_one, cands, chunksize=4), 1):
            if rec:
                judged.append(rec)
            if idx % 40 == 0 or idx == len(cands):
                print(f"  Judged {idx}/{len(cands)} pairs (ok={len(judged)}, {time.time()-t0:.1f}s)...", flush=True)

    with open(STAGE2_JSON, 'w') as f:
        json.dump(judged, f, indent=2)
    print(f"Stage 2 v2 finished in {time.time()-t0:.1f}s -> {len(judged)} judged pairs saved!", flush=True)

if __name__ == '__main__':
    run_stage2()
