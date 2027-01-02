"""
Step 3: Distill the Ground-Truth Benchmark Corpus (60 real separate-photo Nineveh direct joins
+ 500 local cached Nineveh distractors = ~595 tablets / ~177,000 pairs) using distill_v3.py!
Runs 100% from local disk in ~25 seconds using 8 worker processes!
"""
import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import os, sys, json, time, sqlite3, random
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from distill_v3 import distill_jpeg_bytes_v3

SRC_DB = f'{DATA_DIR}/kuyunjik.sqlite'
EBL_JSON = f'{DATA_DIR}/ebl_fragments.json'
RAW_DIR = f'{IMG_DIR}'
BM_DIR = f'{LEGACY_STATE}/benchmark_v3'
FEAT_DB = os.path.join(BM_DIR, 'features_v3.sqlite')
MS_NPZ = os.path.join(BM_DIR, 'ms_curvelets_v3.npz')

def load_bm_dims():
    dims = {}
    with open(EBL_JSON) as f:
        for r in json.load(f):
            fid = r.get('_id')
            lv, wv = (r.get('length') or {}).get('value'), (r.get('width') or {}).get('value')
            if fid and lv and wv:
                try: dims[fid] = (float(lv)*10.0, float(wv)*10.0)
                except Exception: pass
    return dims

def _distill_one(args):
    fid, cdli, sc, g, nl, bm_l, bm_w = args
    lp = os.path.join(RAW_DIR, f"{cdli}.jpg")
    if not (os.path.exists(lp) and os.path.getsize(lp) > 2500):
        return None
    try:
        res = distill_jpeg_bytes_v3(open(lp, 'rb').read(), fid=fid, bm_len_mm=bm_l, bm_wid_mm=bm_w)
    except Exception:
        return None
    if not res:
        return None
    res.update({'id': fid, 'cdli': cdli, 'script': sc, 'genres': g, 'n_lines': nl})
    return res

def main():
    t0 = time.time()
    bm_dims = load_bm_dims()
    gt_joins = json.load(open(os.path.join(BM_DIR, 'real_separate_photo_joins.json')))
    gt_ids = sorted({r['a'] for r in gt_joins} | {r['b'] for r in gt_joins})

    conn = sqlite3.connect(SRC_DB)
    rows = conn.execute("SELECT id, cdli, script, genres, n_lines FROM fragments WHERE cdli!=''").fetchall()
    conn.close()
    by_id = {r[0]: r for r in rows}

    # Build distractor set from locally cached images (unique CDLI photos not in gt_ids)
    cached_p = {fn[:-4] for fn in os.listdir(RAW_DIR) if fn.endswith('.jpg') and os.path.getsize(os.path.join(RAW_DIR, fn)) > 2500}
    gt_cdlis = {by_id[fid][1] for fid in gt_ids if fid in by_id}
    distractors = []
    seen_p = set(gt_cdlis)
    for fid, cdli, sc, g, nl in rows:
        if cdli in cached_p and cdli not in seen_p:
            seen_p.add(cdli)
            distractors.append(fid)
    random.seed(42)
    random.shuffle(distractors)
    chosen_ids = [fid for fid in gt_ids if fid in by_id] + distractors[:500]
    print(f"Benchmark corpus: {len(gt_ids)} GT join fragments + {min(500, len(distractors))} cached Nineveh distractors = {len(chosen_ids)} tablets ({len(chosen_ids)*(len(chosen_ids)-1)//2:,} pairs)!", flush=True)

    tasks = []
    for fid in chosen_ids:
        _, cdli, sc, g, nl = by_id[fid]
        bl, bw = bm_dims.get(fid, (None, None))
        tasks.append((fid, cdli, sc or '', g or '', nl or 0, bl, bw))

    if os.path.exists(FEAT_DB):
        os.remove(FEAT_DB)
    c = sqlite3.connect(FEAT_DB)
    c.execute('''
        CREATE TABLE distilled (
            id TEXT PRIMARY KEY, cdli TEXT, script TEXT, genres TEXT, n_lines INTEGER,
            mm_per_px REAL, scale_src TEXT, lot TEXT, w_mm REAL, h_mm REAL, is_small_shard INTEGER,
            th_med REAL, th_json TEXT, pitch_mm REAL, pitch_snr REAL,
            ductus_json TEXT, ruling_score REAL, obv_inscribed REAL, rev_inscribed REAL,
            clay_lab TEXT, scorch_std REAL, firing_holes INTEGER, intact_bits INTEGER,
            contour_json TEXT, rev_contour_json TEXT, row_phase_json TEXT
        )
    ''')

    frag_ids = []
    ms_feats = {0: [], 1: [], 2: []}
    ms_pts   = {0: [], 1: [], 2: []}
    ms_meta  = {0: [], 1: [], 2: []}  # (frag_idx, chord_ang, jagged, face_idx)

    ok = small_cnt = 0
    with ProcessPoolExecutor(max_workers=8) as pool:
        for res in pool.map(_distill_one, tasks, chunksize=8):
            if res is None:
                continue
            ok += 1
            if res['is_small_shard']: small_cnt += 1
            c.execute('INSERT OR REPLACE INTO distilled VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', (
                res['id'], res['cdli'], res['script'], res['genres'], res['n_lines'],
                res['mm_per_px'], res['scale_src'], res['lot'], res['w_mm'], res['h_mm'], res['is_small_shard'],
                res['th_med'], res['th_json'], res['pitch_mm'], res['pitch_snr'],
                res['ductus_json'], res['ruling_score'], res['obv_inscribed'], res['rev_inscribed'],
                res['clay_lab'], res['scorch_std'], res['firing_holes'], res['intact_bits'],
                res['contour_json'], res['rev_contour_json'], res['row_phase_json']
            ))
            f_idx = len(frag_ids)
            frag_ids.append(res['id'])
            for sid in (0, 1, 2):
                for feat12, pts12, c_ang, jag, fside in res['ms_curvelets'][sid]:
                    ms_feats[sid].append(feat12)
                    ms_pts[sid].append(pts12)
                    ms_meta[sid].append([f_idx, c_ang, jag, fside])

    c.commit()
    c.close()

    np.savez_compressed(
        MS_NPZ,
        frag_ids=np.array(frag_ids, dtype=object),
        feats0=np.array(ms_feats[0], dtype=np.float32), pts0=np.array(ms_pts[0], dtype=np.float32), meta0=np.array(ms_meta[0], dtype=np.float32),
        feats1=np.array(ms_feats[1], dtype=np.float32), pts1=np.array(ms_pts[1], dtype=np.float32), meta1=np.array(ms_meta[1], dtype=np.float32),
        feats2=np.array(ms_feats[2], dtype=np.float32), pts2=np.array(ms_pts[2], dtype=np.float32), meta2=np.array(ms_meta[2], dtype=np.float32),
    )

    # Check how many of the 60 GT joins have BOTH fragments distilled, and how many involve small shards (<38 mm)!
    fset = set(frag_ids)
    c2 = sqlite3.connect(FEAT_DB)
    smap = {r[0]: (r[1], r[2], r[3]) for r in c2.execute('SELECT id, w_mm, h_mm, is_small_shard FROM distilled').fetchall()}
    c2.close()
    valid_gt = [j for j in gt_joins if j['a'] in fset and j['b'] in fset]
    small_gt = [j for j in valid_gt if smap[j['a']][2] or smap[j['b']][2]]
    print(f"\nBenchmark v3 Distillation DONE in {time.time()-t0:.1f}s!", flush=True)
    print(f"  Distilled: {ok} tablets ({small_cnt} small shards <38mm)", flush=True)
    print(f"  Curvelets: micro(12mm)={len(ms_feats[0]):,}, meso(20mm)={len(ms_feats[1]):,}, macro(32mm)={len(ms_feats[2]):,}", flush=True)
    print(f"  Valid Ground-Truth Separate-Photo Joins: {len(valid_gt)}/60 ({len(small_gt)} involve small shards <38mm!!)", flush=True)

if __name__ == '__main__':
    main()
