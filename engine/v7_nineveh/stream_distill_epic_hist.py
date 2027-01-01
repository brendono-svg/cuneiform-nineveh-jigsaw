"""
Streaming Distiller for Wave-1 Full Nineveh Expansion:
All Epic, Narrative, Literary, Historical, Monumental, Chronicle, Wisdom, & Legal tablets
+ ALL Unclassified Nineveh tablets with Epic/Royal entity hits or rare-word ties to them!

Uses 24 parallel download/distill workers, Upgrade #6 BM-Catalog Dimension Guard,
and dual-face (obverse + reverse) 24D broken-only curvature curvelets.
"""
import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import os, sys, re, json, time, sqlite3, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np

from distill_v2 import distill_jpeg_bytes_v2

SRC_DB = f'{DATA_DIR}/kuyunjik.sqlite'
EBL_JSON = f'{DATA_DIR}/ebl_fragments.json'
STORE_DIR = f'{LEGACY_STATE}/store_epic'
THUMB_DIR = os.path.join(STORE_DIR, 'thumbs')
FEAT_DB = os.path.join(STORE_DIR, 'features.sqlite')
CURV_NPZ = os.path.join(STORE_DIR, 'curvelets.npz')
os.makedirs(THUMB_DIR, exist_ok=True)

FAMOUS_PATTERNS = {
    'Gilgamesh': r'GIŠ\.GIN|gil-ga-meš|en-ki-du|hu-wa-wa|hum-ba-ba|u₄-ta-na-iš|UD-ZI|ur-šanabi|ša-na-bi|sid-u-ri',
    'Enuma_Elish': r'ti-amat|ti-am-tu|qin-gu|ap-su-u₂|e-nu-ma e-liš|e-nu-ma e-li',
    'Erra_Ishum': r'\{d\}ir-ra|\{d\}iš-um|i-šum|se-bet-ti',
    'Anzu': r'\{d\}an-zu|an-zu-u|an-zi-i|IM\.DUGUD',
    'Atrahasis_Flood': r'at-ra-ha-si|a-bu-bi|a-bu-bu|šuruppak',
    'Etana': r'e-ta-na|na-aš-ru|ṣe-e-ru',
    'Ludlul_Wisdom': r'lu-ud-lu-ul|šub-ši-meš-re-e|ur-ni-in-ti',
    'Ishtar_Nergal': r'er-eš-ki-gal|ne-er-gal|nam-ta-ru|kur-nu-gi',
    'Royal_Annals': r'AN\.ŠAR₂-DU₃-A|30-ŠEŠ-MEŠ-SU|aš-šur-ŠEŠ-SUM|LUGAL KIŠ LUGAL KUR aš-šur|LUGAL dan-nu LUGAL KIŠ|man-da-at-tu',
}

def load_bm_dims():
    dims = {}
    with open(EBL_JSON) as f:
        raw = json.load(f)
    for r in raw:
        fid = r.get('_id')
        lv = (r.get('length') or {}).get('value')
        wv = (r.get('width') or {}).get('value')
        if fid and lv and wv:
            try:
                dims[fid] = (float(lv) * 10.0, float(wv) * 10.0)
            except Exception:
                pass
    return dims

def select_wave1_cohort():
    conn = sqlite3.connect(SRC_DB)
    rows = conn.execute("SELECT id, cdli, script, genres, n_lines, atf FROM fragments WHERE cdli!=''").fetchall()
    conn.close()

    by_id = {}
    lit_hist = set()
    epic_tags = defaultdict(list)
    unclass_set = set()
    for fid, cdli, sc, g, nl, atf in rows:
        by_id[fid] = (fid, cdli, sc or '', g or '', nl or 0, atf or '')
        if not g:
            unclass_set.add(fid)
        elif any(k in g for k in ('Literature', 'MONUMENTAL', 'Historiography', 'Chronicle', 'Legal')):
            lit_hist.add(fid)
        txt = (g or '') + ' ' + (atf or '')
        for ename, pat in FAMOUS_PATTERNS.items():
            if re.search(pat, txt):
                epic_tags[fid].append(ename)

    anchors = {fid for fid, _, _, g, _, _ in rows if any(k in (g or '') for k in ('Narrative', 'MONUMENTAL', 'Historiography', 'Chronicle', 'Proverbs', 'Debate', 'Fables', 'Monologues', 'Legal')) or fid in epic_tags}

    # Find UNCLASSIFIED fragments sharing >=2 rare words with Core Epic/Historical anchors
    inv = defaultdict(set)
    for fid, _, _, _, _, atf in rows:
        for ln in (atf or '').splitlines():
            s = ln.strip()
            if not re.match(r"^\d+'?\.", s): continue
            body = re.sub(r"[\[\]#\?\!\<\>\(\)]", "", re.sub(r"^\d+'?\.\s*", "", s))
            for t in body.split():
                if len(t) >= 6 and ('-' in t or '.' in t) and not re.fullmatch(r"[xX\.\-\d]+", t):
                    inv[t].add(fid)

    unclass_score = defaultdict(int)
    for w, fset in inv.items():
        if 2 <= len(fset) <= 18 and (fset & anchors):
            for u in (fset & unclass_set):
                unclass_score[u] += 1

    # Also include 300 completely untransliterated/short unclassified Neo-Assyrian K-fragments so pure-geometry
    # finds have coverage even for zero-text fragments!
    top_linked_unclass = [fid for fid, _ in sorted(unclass_score.items(), key=lambda x: -x[1])[:1250]]
    cohort_ids = sorted(lit_hist | set(epic_tags.keys()) | set(top_linked_unclass))

    # Deduplicate by CDLI photo BEFORE downloading (huge speed win!)
    cdli_best = {}
    for fid in cohort_ids:
        rec = by_id[fid]
        p = rec[1]
        prev = cdli_best.get(p)
        if prev is None or (len(epic_tags[fid]) > 0, rec[4], -len(fid)) > (len(epic_tags[prev]) > 0, by_id[prev][4], -len(prev)):
            cdli_best[p] = fid

    selected = []
    for p, fid in cdli_best.items():
        _, cdli, sc, g, nl, _ = by_id[fid]
        etags = ','.join(epic_tags.get(fid, []))
        selected.append((fid, cdli, sc, g, nl, etags))
    return selected

def init_db():
    conn = sqlite3.connect(FEAT_DB)
    conn.execute('''
        CREATE TABLE IF NOT EXISTS distilled (
            id TEXT PRIMARY KEY,
            cdli TEXT,
            script TEXT,
            genres TEXT,
            epic_tags TEXT,
            n_lines INTEGER,
            mm_per_px REAL,
            scale_src TEXT,
            w_mm REAL,
            h_mm REAL,
            th_med REAL,
            th_json TEXT,
            pitch_mm REAL,
            clay_lab TEXT,
            scorch_std REAL,
            firing_holes INTEGER,
            intact_bits INTEGER,
            contour_json TEXT,
            rev_contour_json TEXT,
            row_phase_json TEXT
        )
    ''')
    conn.commit()
    return conn

def fetch_and_distill(item, bm_dims):
    fid, cdli, sc, g, nl, etags = item
    # Check local cache first if we already downloaded this photo earlier!
    local_p = f'{IMG_DIR}/{cdli}.jpg'
    data = None
    if os.path.exists(local_p) and os.path.getsize(local_p) > 2000:
        with open(local_p, 'rb') as f:
            data = f.read()
    else:
        url = f"https://cdli.earth/dl/photo/{cdli}.jpg"
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'NinevehJoinEngine/2.5'})
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = resp.read()
        except Exception:
            return None
    if not data or len(data) < 2000:
        return None
    bm_l, bm_w = bm_dims.get(fid, (None, None))
    try:
        res = distill_jpeg_bytes_v2(data, bm_len_mm=bm_l, bm_wid_mm=bm_w)
    except Exception:
        return None
    if not res:
        return None
    res.update({'id': fid, 'cdli': cdli, 'script': sc, 'genres': g, 'epic_tags': etags, 'n_lines': nl})
    return res

def main():
    t0 = time.time()
    bm_dims = load_bm_dims()
    cohort = select_wave1_cohort()
    print(f"Wave-1 Nineveh Epic + Historical + Literary + Linked-Unclassified Cohort: {len(cohort)} unique CDLI photos ({len(cohort)*(len(cohort)-1)//2:,} pairs)!", flush=True)

    conn = init_db()
    existing = {r[0] for r in conn.execute("SELECT id FROM distilled").fetchall()}
    todo = [c for c in cohort if c[0] not in existing]
    print(f"Already distilled: {len(existing)}, remaining to stream: {len(todo)}", flush=True)

    frag_ids = []
    curv_feats = []
    curv_pts = []
    curv_meta = []  # (frag_idx, chord_ang, jagged, face_idx)

    done = ok_cnt = fail_cnt = guarded_cnt = 0
    with ThreadPoolExecutor(max_workers=20) as ex:
        futs = [ex.submit(fetch_and_distill, item, bm_dims) for item in todo]
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            if res is None:
                fail_cnt += 1
            else:
                ok_cnt += 1
                if res['scale_src'] != 'bar_verified' and res['scale_src'] != 'bar':
                    guarded_cnt += 1
                if res['thumb_bytes']:
                    with open(os.path.join(THUMB_DIR, f"{res['cdli']}.webp"), 'wb') as f:
                        f.write(res['thumb_bytes'])
                conn.execute('''
                    INSERT OR REPLACE INTO distilled VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ''', (
                    res['id'], res['cdli'], res['script'], res['genres'], res['epic_tags'], res['n_lines'],
                    res['mm_per_px'], res['scale_src'], res['w_mm'], res['h_mm'], res['th_med'], res['th_json'],
                    res['pitch_mm'], res['clay_lab'], res['scorch_std'], res['firing_holes'], res['intact_bits'],
                    res['contour_json'], res['rev_contour_json'], res['row_phase_json']
                ))
                f_idx = len(frag_ids)
                frag_ids.append(res['id'])
                for seg_k, seg_p, c_ang, jag, fside in res['curvelets']:
                    curv_feats.append(seg_k)
                    curv_pts.append(seg_p)
                    curv_meta.append([f_idx, c_ang, jag, fside])

            if done % 150 == 0 or done == len(todo):
                conn.commit()
                dt = time.time() - t0
                rate = done / max(0.1, dt)
                eta = (len(todo) - done) / max(0.1, rate)
                print(f"  [{done:4d}/{len(todo)}] ok={ok_cnt} fail={fail_cnt} bm_guarded={guarded_cnt} curvs={len(curv_feats):,} ({rate:.1f}/s, ETA {eta:.0f}s)", flush=True)

    conn.commit()
    conn.close()

    np.savez_compressed(
        CURV_NPZ,
        frag_ids=np.array(frag_ids, dtype=object),
        feats=np.array(curv_feats, dtype=np.float32),
        pts=np.array(curv_pts, dtype=np.float32),
        meta=np.array(curv_meta, dtype=np.float32),
    )
    print(f"\nWave-1 Streaming Distillation DONE in {time.time()-t0:.1f}s: {ok_cnt} tablets, {len(curv_feats):,} dual-face curvelets, {guarded_cnt} BM-dimension-guarded photos!", flush=True)

if __name__ == '__main__':
    main()
