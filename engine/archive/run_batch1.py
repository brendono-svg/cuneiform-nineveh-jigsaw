import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import json, os, time, urllib.request, sqlite3
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from geo_matcher import extract_tablet_features, match_fracture_pair, render_stitched

IMG_DIR = f'{IMG_DIR}'
OUT_DIR = f'{LEGACY_RESULTS}/batch1_renders'
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

with open(f'{LEGACY_RESULTS}/live_checked_top40.json') as f:
    checked = json.load(f)
novel = checked['novel']

# Fetch unique CDLI photos politely (4 threads, short delay)
needed = {}
for c in novel:
    needed[c['a']] = c['cdli_a']
    needed[c['b']] = c['cdli_b']

def dl_one(item):
    fid, pnum = item
    if not pnum:
        return fid, None
    out = os.path.join(IMG_DIR, f"{pnum}.jpg")
    if os.path.exists(out) and os.path.getsize(out) > 2000:
        return fid, out
    url = f"https://cdli.earth/dl/photo/{pnum}.jpg"
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'NinevehJoinResearch/1.0'})
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = resp.read()
        with open(out, 'wb') as f:
            f.write(data)
        return fid, out
    except Exception as e:
        return fid, None

print(f"Downloading up to {len(needed)} CDLI photos...")
paths = {}
with ThreadPoolExecutor(max_workers=4) as ex:
    for fid, p in ex.map(dl_one, needed.items()):
        paths[fid] = p
ok_cnt = sum(1 for v in paths.values() if v)
print(f"Downloaded/cached {ok_cnt}/{len(needed)} CDLI photos.")

# Extract features once per fragment
feats = {}
for fid, p in paths.items():
    if p:
        feats[fid] = extract_tablet_features(p)

# Also load signs from SQLite for fuzzy duplicate vs complementary check
conn = sqlite3.connect(f'{DATA_DIR}/kuyunjik.sqlite')
cur = conn.cursor()
atf_map = {}
signs_map = {}
for fid in needed:
    row = cur.execute('SELECT atf, signs FROM fragments WHERE id=?', (fid,)).fetchone()
    if row:
        atf_map[fid], signs_map[fid] = row
conn.close()

def abz_line_overlap(sA, sB):
    """Compute fraction of lines in shorter fragment that share >=3 consecutive ABZ signs with a line in the other."""
    def get_3g_per_line(s):
        out = []
        for ln in s.splitlines():
            toks = [t for t in ln.split() if t.startswith('ABZ')]
            if len(toks) >= 3:
                out.append(set((toks[i], toks[i+1], toks[i+2]) for i in range(len(toks)-2)))
        return out
    la, lb = get_3g_per_line(sA), get_3g_per_line(sB)
    if not la or not lb:
        return 0.0
    all_b = set().union(*lb)
    all_a = set().union(*la)
    hit_a = sum(1 for s in la if s & all_b) / len(la)
    hit_b = sum(1 for s in lb if s & all_a) / len(lb)
    return round(max(hit_a, hit_b), 2)

results = []
for c in novel:
    fa = feats.get(c['a'])
    fb = feats.get(c['b'])
    if not fa or not fb:
        continue
    obvA, obvB = fa['faces'][0], fb['faces'][0]
    m_obv = match_fracture_pair(obvA, obvB)
    m_rev = None
    if len(fa['faces']) >= 2 and len(fb['faces']) >= 2:
        m_rev = match_fracture_pair(fa['faces'][1], fb['faces'][1])
    # Also test A obv vs B rev (in case obverse/reverse flipped on one fragment!)
    m_flip = None
    if len(fb['faces']) >= 2:
        m_flip = match_fracture_pair(obvA, fb['faces'][1])
    
    # Physical similarity metrics
    lab_dist = round(float(np.linalg.norm(np.array(obvA['clay_lab']) - np.array(obvB['clay_lab']))), 1)
    pA, pB = obvA['pitch_mm'], obvB['pitch_mm']
    pitch_diff = round(abs(pA - pB), 2) if (pA and pB) else None
    tA, tB = fa['thickness_mm'], fb['thickness_mm']
    thick_diff = round(abs(tA - tB), 1) if (tA and tB) else None
    abz_dup = abz_line_overlap(signs_map.get(c['a'],''), signs_map.get(c['b'],''))

    best_geo = m_obv['score'] if m_obv else 0.0
    if m_rev and m_rev['score'] > best_geo:
        best_geo = max(best_geo, m_rev['score'])
    if m_flip and m_flip['score'] > best_geo:
        best_geo = max(best_geo, m_flip['score'])

    rec = dict(c)
    rec.update({
        'obv_match': m_obv,
        'rev_match': m_rev,
        'flip_match': m_flip,
        'best_geo': best_geo,
        'clay_dE': lab_dist,
        'pitch_a': pA, 'pitch_b': pB, 'pitch_diff': pitch_diff,
        'thick_a': tA, 'thick_b': tB, 'thick_diff': thick_diff,
        'abz_line_dup': abz_dup,
        'size_a_mm': (obvA['w_mm'], obvA['h_mm']),
        'size_b_mm': (obvB['w_mm'], obvB['h_mm']),
    })
    results.append(rec)

results.sort(key=lambda x: x['best_geo'], reverse=True)
print("\n=== BATCH 1 RESULTS (SORTED BY 2D FRACTURE GEOMETRY SCORE) ===")
for idx, r in enumerate(results[:20]):
    om = r['obv_match'] or {}
    rm = r['rev_match'] or {}
    print(f"  #{idx+1:2d} {r['a']:13s} + {r['b']:13s} | geo={r['best_geo']:6.1f} (obv={om.get('score',0):5.1f}/{om.get('contact_mm',0):4.1f}mm, rev={rm.get('score',0):5.1f}) | dE={r['clay_dE']:4.1f} | pitch={r['pitch_a']}/{r['pitch_b']} | th={r['thick_a']}/{r['thick_b']} | abzDup={r['abz_line_dup']} | grp={r['group'][:5]}")

# Render top 10 by geo score!
for idx, r in enumerate(results[:10]):
    fa, fb = feats[r['a']], feats[r['b']]
    m = r['obv_match']
    faceA, faceB, tag = fa['faces'][0], fb['faces'][0], 'obv'
    if r['rev_match'] and (not m or r['rev_match']['score'] > m['score']):
        m, faceA, faceB, tag = r['rev_match'], fa['faces'][1], fb['faces'][1], 'rev'
    if m:
        out = os.path.join(OUT_DIR, f"rank{idx+1:02d}_{r['a'].replace(',','_')}_{r['b'].replace(',','_')}_{tag}.jpg")
        render_stitched(faceA, faceB, m, f"{r['a']} ({r['cdli_a']})", f"{r['b']} ({r['cdli_b']})", out,
                        f"dE={r['clay_dE']} pitch={r['pitch_a']}/{r['pitch_b']} th={r['thick_a']}/{r['thick_b']}")
        print(f"  Rendered {out}")

with open(f'{LEGACY_RESULTS}/batch1_scored.json', 'w') as f:
    json.dump(results, f, indent=2)
