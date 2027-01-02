import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import sqlite3, json, os, time, urllib.request, urllib.parse
import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from geo_matcher import (
    extract_tablet_features, build_fracture_fields, match_fracture_pair,
    render_stitched, PX_PER_MM
)

DB_PATH = f'{DATA_DIR}/kuyunjik.sqlite'
IMG_DIR = f'{IMG_DIR}'
OUT_DIR = f'{LEGACY_RESULTS}/batch2_medical'
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

conn = sqlite3.connect(DB_PATH)
rows = conn.execute('''
    SELECT id, cdli, genres, length, width, thickness, atf, signs, n_lines
    FROM fragments
    WHERE genres LIKE '%Therapeutic%' AND script = 'Neo-Assyrian' AND cdli != ''
    ORDER BY id
''').fetchall()
conn.close()
print(f"Cohort: {len(rows)} Neo-Assyrian Therapeutic Medical fragments from Kuyunjik.")

meta = {}
for r in rows:
    meta[r[0]] = {
        'id': r[0], 'cdli': r[1], 'genres': r[2],
        'length': r[3], 'width': r[4], 'thickness': r[5],
        'atf': r[6], 'signs': r[7], 'n_lines': r[8],
    }

# Step 1: Politely download CDLI fatcross photos (6 threads)
def dl_one(item):
    fid, m = item
    pnum = m['cdli']
    out = os.path.join(IMG_DIR, f"{pnum}.jpg")
    if os.path.exists(out) and os.path.getsize(out) > 2000:
        return fid, out
    url = f"https://cdli.earth/dl/photo/{pnum}.jpg"
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'NinevehJoinResearch/1.0'})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = resp.read()
        with open(out, 'wb') as f:
            f.write(data)
        return fid, out
    except Exception:
        return fid, None

t0 = time.time()
paths = {}
with ThreadPoolExecutor(max_workers=6) as ex:
    for fid, p in ex.map(dl_one, meta.items()):
        if p:
            paths[fid] = p
print(f"Downloaded/cached {len(paths)}/{len(meta)} photos in {time.time()-t0:.1f}s.")

# Step 2: Extract mm-calibrated fatcross features + precompute coarse (2 px/mm) fracture fields
t1 = time.time()
feats = {}
coarse = {}
abz_3grams = {}

def get_3g_lines(signs_str):
    out = []
    for ln in (signs_str or '').splitlines():
        toks = [t for t in ln.split() if t.startswith('ABZ')]
        if len(toks) >= 3:
            out.append(set((toks[i], toks[i+1], toks[i+2]) for i in range(len(toks)-2)))
    return out

def prep_coarse(mask_4px):
    # Downsample 2x -> 2 px/mm (0.5 mm/px) for fast all-pairs sweep
    h, w = mask_4px.shape
    ch, cw = max(8, h // 2), max(8, w // 2)
    m2 = (cv2.resize(mask_4px * 255, (cw, ch), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
    res = build_fracture_fields(m2)
    if res is None:
        return None
    fx, fy, fw, frac_len = res
    if frac_len < 6.0:
        return None
    hfx = cv2.GaussianBlur(fx, (5, 5), 1.1)
    hfy = cv2.GaussianBlur(fy, (5, 5), 1.1)
    inner = cv2.erode(m2, np.ones((3, 3), np.uint8), iterations=1).astype(np.float32)
    return {'m': m2, 'fx': fx, 'fy': fy, 'hfx': hfx, 'hfy': hfy, 'fw': (fw > 0.05).astype(np.float32), 'inner': inner}

for fid, p in paths.items():
    ft = extract_tablet_features(p)
    if not ft or not ft['faces']:
        continue
    # Skip tiny/broken extraction failures or giant >20cm complete tablets
    obv = ft['faces'][0]
    if obv['w_mm'] < 12 or obv['h_mm'] < 12:
        continue
    c0 = prep_coarse(obv['mask'])
    if c0 is None:
        continue
    feats[fid] = ft
    coarse[fid] = c0
    abz_3grams[fid] = get_3g_lines(meta[fid]['signs'])

fids = sorted(feats.keys())
print(f"Extracted features for {len(fids)} fragments in {time.time()-t1:.1f}s ({len(fids)*(len(fids)-1)//2} total pairs).")

def abz_dup_ratio(la, lb):
    if not la or not lb:
        return 0.0
    all_b = set().union(*lb)
    all_a = set().union(*la)
    return max(sum(1 for s in la if s & all_b) / len(la), sum(1 for s in lb if s & all_a) / len(lb))

def fast_coarse_score(cA, cB):
    """Single-angle (0 deg) coarse FFT at 2 px/mm (~0.5 mm/px) to screen all compatible pairs rapidly."""
    hA, wA = cA['m'].shape
    hB, wB = cB['m'].shape
    H = 1 << (hA + hB - 1).bit_length()
    W = 1 << (wA + wB - 1).bit_length()
    align = np.fft.irfft2(
        np.fft.rfft2(cA['hfx'], s=(H, W)) * np.conj(np.fft.rfft2(-cB['fx'], s=(H, W))) +
        np.fft.rfft2(cA['hfy'], s=(H, W)) * np.conj(np.fft.rfft2(-cB['fy'], s=(H, W))),
        s=(H, W)
    )
    overlap = np.fft.irfft2(
        np.fft.rfft2(cA['inner'], s=(H, W)) * np.conj(np.fft.rfft2(cB['inner'], s=(H, W))),
        s=(H, W)
    )
    # Max overlap 12 mm^2 at 2 px/mm = 48 px^2
    score = align - 0.5 * overlap
    score[overlap > 52] = -1e9
    return float(np.max(score))

# Step 3: All-pairs physically filtered coarse geometric sweep!
t2 = time.time()
tested = 0
skipped_pitch = 0
skipped_thick = 0
skipped_clay = 0
skipped_dup = 0
coarse_hits = []

for i in range(len(fids)):
    a = fids[i]
    fa = feats[a]
    obvA = fa['faces'][0]
    pA, labA, thA = obvA['pitch_mm'], np.array(obvA['clay_lab']), fa['thickness_mm']
    for j in range(i + 1, len(fids)):
        b = fids[j]
        fb = feats[b]
        obvB = fb['faces'][0]
        pB, labB, thB = obvB['pitch_mm'], np.array(obvB['clay_lab']), fb['thickness_mm']
        # Physical filters
        dE = float(np.linalg.norm(labA - labB))
        if dE > 26.0:
            skipped_clay += 1
            continue
        if pA and pB and abs(pA - pB) / max(pA, pB) > 0.14:
            skipped_pitch += 1
            continue
        if thA and thB and abs(thA - thB) > 7.5:
            skipped_thick += 1
            continue
        dup = abz_dup_ratio(abz_3grams[a], abz_3grams[b])
        if dup >= 0.45:
            skipped_dup += 1
            continue
        sc = fast_coarse_score(coarse[a], coarse[b])
        tested += 1
        if sc > 18.0:
            coarse_hits.append((sc, a, b, round(dE, 1), pA, pB, thA, thB, round(dup, 2)))

coarse_hits.sort(reverse=True)
print(f"Coarse sweep done in {time.time()-t2:.1f}s: tested={tested}, skipped(clay={skipped_clay}, pitch={skipped_pitch}, thick={skipped_thick}, dup={skipped_dup}), hits>18: {len(coarse_hits)}")

# Step 4: Full-resolution (4 px/mm) multi-angle refinement + Obverse/Reverse check on top 80!
t3 = time.time()
refined = []
for sc0, a, b, dE, pA, pB, thA, thB, dup in coarse_hits[:80]:
    fa, fb = feats[a], feats[b]
    m_obv = match_fracture_pair(fa['faces'][0], fb['faces'][0], angles=(-6, -4, -2, 0, 2, 4, 6))
    if not m_obv:
        continue
    m_rev = None
    if len(fa['faces']) >= 2 and len(fb['faces']) >= 2:
        m_rev = match_fracture_pair(fa['faces'][1], fb['faces'][1], angles=(-6, -4, -2, 0, 2, 4, 6))
    # Bonus if BOTH obverse and reverse interlock cleanly AND have consistent relative placement!
    # Note: on obverse vs reverse (flipped top-to-bottom), horizontal dx should be roughly similar (same left-right shift!)
    rev_bonus = 0.0
    dx_consistent = False
    if m_rev and m_rev['score'] > 40:
        # Compare horizontal shift dx (taking into account width difference)
        if abs(m_obv['dx'] - m_rev['dx']) < 45:  # within ~11mm
            dx_consistent = True
            rev_bonus = 0.65 * m_rev['score']
        else:
            rev_bonus = 0.2 * m_rev['score']
    # Mild bonus for matching line pitch & clay color
    pitch_bonus = 25.0 if (pA and pB and abs(pA - pB) <= 0.25) else 0.0
    clay_bonus = max(0.0, (20.0 - dE) * 1.2)
    combined = round(m_obv['score'] + rev_bonus + pitch_bonus + clay_bonus, 1)
    refined.append({
        'a': a, 'b': b,
        'cdli_a': meta[a]['cdli'], 'cdli_b': meta[b]['cdli'],
        'combined': combined,
        'obv': m_obv, 'rev': m_rev,
        'dx_consistent': dx_consistent,
        'dE': dE, 'pitch_a': pA, 'pitch_b': pB,
        'thick_a': thA, 'thick_b': thB,
        'abz_dup': dup,
        'size_a': (fa['faces'][0]['w_mm'], fa['faces'][0]['h_mm']),
        'size_b': (fb['faces'][0]['w_mm'], fb['faces'][0]['h_mm']),
    })

refined.sort(key=lambda x: x['combined'], reverse=True)
print(f"Refined {len(refined)} pairs at 4 px/mm in {time.time()-t3:.1f}s.")

# Step 5: Check top 30 against LIVE 2026 eBL API!
ebl_cache = {}
def get_ebl(fid):
    if fid in ebl_cache:
        return ebl_cache[fid]
    url = f"https://www.ebl.lmu.de/api/fragments/{urllib.parse.quote(fid)}"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            obj = json.loads(resp.read().decode())
            ebl_cache[fid] = obj
            return obj
    except Exception:
        ebl_cache[fid] = {}
        return {}

def join_status(a, b):
    oa, ob = get_ebl(a), get_ebl(b)
    def parse(obj):
        all_m, groups = set(), []
        for grp in (obj.get('joins') or []):
            g = set()
            for m in grp:
                mn = m.get('museumNumber') or {}
                mid = f"{mn.get('prefix','')}.{mn.get('number','')}" + (f".{mn.get('suffix','')}" if mn.get('suffix') else "")
                all_m.add(mid); g.add(mid)
            groups.append(g)
        return all_m, groups
    ma, ga = parse(oa)
    mb, gb = parse(ob)
    if any((a in g and b in g) for g in ga) or any((a in g and b in g) for g in gb):
        return "DIRECT_JOIN"
    if (b in ma) or (a in mb):
        return "INDIRECT_JOIN"
    return "UNJOINED"

print("\n=== TOP 25 PURE-2D GEOMETRIC LEGO CANDIDATES (NEO-ASSYRIAN THERAPEUTIC MEDICINE) ===")
for idx, r in enumerate(refined[:25]):
    st = join_status(r['a'], r['b'])
    time.sleep(0.1)
    r['live_status'] = st
    om = r['obv']
    rm = r['rev'] or {}
    print(f"  #{idx+1:2d} [{st:13s}] {r['a']:13s} + {r['b']:13s} | comb={r['combined']:5.1f} | obv={om['score']:5.1f} ({om['contact_mm']:4.1f}mm, ov={om['overlap_mm2']}mm2) | rev={rm.get('score',0):5.1f} (dxOK={r['dx_consistent']}) | dE={r['dE']:4.1f} | pitch={r['pitch_a']}/{r['pitch_b']} | th={r['thick_a']}/{r['thick_b']}")
    if idx < 12:
        fa, fb = feats[r['a']], feats[r['b']]
        out_obv = os.path.join(OUT_DIR, f"rank{idx+1:02d}_{st}_{r['a'].replace(',','_')}_{r['b'].replace(',','_')}_obv.jpg")
        render_stitched(fa['faces'][0], fb['faces'][0], om, f"{r['a']} ({r['cdli_a']})", f"{r['b']} ({r['cdli_b']})", out_obv,
                        f"[{st}] dE={r['dE']} p={r['pitch_a']}/{r['pitch_b']} th={r['thick_a']}/{r['thick_b']}")
        if r['rev']:
            out_rev = os.path.join(OUT_DIR, f"rank{idx+1:02d}_{st}_{r['a'].replace(',','_')}_{r['b'].replace(',','_')}_rev.jpg")
            render_stitched(fa['faces'][1], fb['faces'][1], r['rev'], f"{r['a']} REV", f"{r['b']} REV", out_rev,
                            f"[{st}] dxOK={r['dx_consistent']}")

with open(os.path.join(OUT_DIR, 'medical_lego_results.json'), 'w') as f:
    json.dump(refined[:50], f, indent=2)
print(f"\nSaved full results & renders to {OUT_DIR}")
