import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import os, sys, json, time, sqlite3, urllib.request
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

from distill import distill_tablet_image

SRC_DB = f'{DATA_DIR}/kuyunjik.sqlite'
STORE_DIR = f'{LEGACY_STATE}/store_nb'
THUMB_DIR = os.path.join(STORE_DIR, 'thumbs')
RAW_CACHE = f'{IMG_DIR}'
os.makedirs(THUMB_DIR, exist_ok=True)

OUT_DB = os.path.join(STORE_DIR, 'features.sqlite')
conn_out = sqlite3.connect(OUT_DB)
conn_out.execute('''
CREATE TABLE IF NOT EXISTS distilled (
    id TEXT PRIMARY KEY,
    cdli TEXT,
    script TEXT,
    genres TEXT,
    n_lines INTEGER,
    mm_per_px REAL,
    has_bar INTEGER,
    w_mm REAL,
    h_mm REAL,
    th_med REAL,
    th_json TEXT,
    pitch_mm REAL,
    clay_lab TEXT,
    scorch_std REAL,
    firing_holes INTEGER,
    intact_bits INTEGER,
    n_curvelets INTEGER,
    contour_json TEXT,
    rev_contour_json TEXT,
    row_phase_json TEXT
)
''')
conn_out.commit()

done_ids = set(r[0] for r in conn_out.execute('SELECT id FROM distilled').fetchall())

conn_src = sqlite3.connect(SRC_DB)
rows = conn_src.execute('''
    SELECT id, cdli, script, genres, n_lines
    FROM fragments
    WHERE script = 'Neo-Babylonian' AND cdli != ''
    ORDER BY id
''').fetchall()
conn_src.close()

todo = [r for r in rows if r[0] not in done_ids]
print(f"Neo-Babylonian Nineveh cohort: {len(rows)} total, {len(done_ids)} already distilled, {len(todo)} to stream.")

def fetch_and_distill(row):
    fid, cdli, script, genres, n_lines = row
    cached_jpg = os.path.join(RAW_CACHE, f"{cdli}.jpg")
    thumb_path = os.path.join(THUMB_DIR, f"{cdli}.webp")
    img_bytes = None
    if os.path.exists(cached_jpg) and os.path.getsize(cached_jpg) > 2000:
        with open(cached_jpg, 'rb') as f:
            img_bytes = f.read()
    else:
        url = f"https://cdli.earth/dl/photo/{cdli}.jpg"
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'NinevehJoinEngine/2.0'})
            with urllib.request.urlopen(req, timeout=14) as resp:
                img_bytes = resp.read()
        except Exception:
            return None
    if not img_bytes or len(img_bytes) < 2000:
        return None
    try:
        d = distill_tablet_image(img_bytes, thumb_out_path=thumb_path)
    except Exception:
        return None
    if not d:
        return None
    return (fid, cdli, script, genres, n_lines, d)

# Stream in parallel and save distilled records + curvelet index arrays!
t0 = time.time()
all_curv_feats = []
all_curv_pts = []
all_curv_meta = []  # (frag_idx, chord_ang, jagged)
frag_id_list = []

# Load existing curvelets if resuming (here starting fresh)
batch_rows = []
ok_cnt = 0
fail_cnt = 0

with ThreadPoolExecutor(max_workers=8) as ex:
    futs = {ex.submit(fetch_and_distill, r): r[0] for r in todo}
    for i, fut in enumerate(as_completed(futs), 1):
        res = fut.result()
        if res is None:
            fail_cnt += 1
        else:
            ok_cnt += 1
            fid, cdli, script, genres, n_lines, d = res
            f_idx = len(frag_id_list)
            frag_id_list.append(fid)
            for cv_item in d['curvelets']:
                all_curv_feats.append(cv_item['feat'])
                all_curv_pts.append(cv_item['pts'])
                all_curv_meta.append([f_idx, cv_item['chord_ang'], cv_item['jagged']])
            # Downsample contour to every 2mm for compact sqlite storage
            c_obv = np.round(d['contour_mm'][::2], 2).tolist() if len(d['contour_mm']) else []
            c_rev = np.round(d['rev_contour_mm'][::2], 2).tolist() if (d['rev_contour_mm'] is not None and len(d['rev_contour_mm'])) else []
            r_ph = d['row_phase'].tolist() if len(d['row_phase']) else []
            batch_rows.append((
                fid, cdli, script, genres, n_lines,
                d['mm_per_px'], int(d['has_bar']), d['w_mm'], d['h_mm'],
                d['thickness']['median_mm'], json.dumps(d['thickness']),
                d['pitch_mm'], json.dumps(d['clay_lab']), d['scorch_std'],
                d['firing_holes'], d['intact_bits'], len(d['curvelets']),
                json.dumps(c_obv), json.dumps(c_rev), json.dumps(r_ph)
            ))
        if len(batch_rows) >= 100:
            conn_out.executemany('INSERT OR REPLACE INTO distilled VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', batch_rows)
            conn_out.commit()
            batch_rows.clear()
        if i % 250 == 0 or i == len(todo):
            dt = time.time() - t0
            rate = i / max(0.1, dt)
            print(f"  [{i:4d}/{len(todo)}] ok={ok_cnt} fail={fail_cnt} curvelets={len(all_curv_feats)} ({rate:.1f} tablets/s, {dt:.0f}s elapsed)", flush=True)

if batch_rows:
    conn_out.executemany('INSERT OR REPLACE INTO distilled VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', batch_rows)
    conn_out.commit()
conn_out.close()

# Save flat float32 curvelet matrix for instant O(N log N) cKDTree indexing!
npz_path = os.path.join(STORE_DIR, 'curvelets.npz')
np.savez_compressed(
    npz_path,
    frag_ids=np.array(frag_id_list),
    feats=np.array(all_curv_feats, dtype=np.float32) if all_curv_feats else np.zeros((0, 24), np.float32),
    pts=np.array(all_curv_pts, dtype=np.float32) if all_curv_pts else np.zeros((0, 24, 2), np.float32),
    meta=np.array(all_curv_meta, dtype=np.float32) if all_curv_meta else np.zeros((0, 3), np.float32),
)
print(f"\nDONE in {time.time()-t0:.1f}s! Distilled {ok_cnt} Neo-Babylonian tablets -> {len(all_curv_feats)} curvelets.")
print(f"Store sizes: features.sqlite={os.path.getsize(OUT_DB)/1024/1024:.1f} MB, curvelets.npz={os.path.getsize(npz_path)/1024/1024:.1f} MB")
