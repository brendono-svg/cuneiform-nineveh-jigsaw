import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import sqlite3, re, json, math, os, time, urllib.request, urllib.parse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from geo_matcher import extract_tablet_features, match_fracture_pair, render_stitched

DB_PATH = f'{DATA_DIR}/kuyunjik.sqlite'
IMG_DIR = f'{IMG_DIR}'
OUT_DIR = f'{LEGACY_RESULTS}/batch3_hybrid'
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

conn = sqlite3.connect(DB_PATH)
rows = conn.execute('''
    SELECT id, cdli, script, genres, description, length, width, thickness,
           atf, signs, n_lines, left_broken, right_broken
    FROM fragments
    WHERE cdli != '' AND script IN ('Neo-Assyrian', 'Neo-Babylonian') AND n_lines >= 4
''').fetchall()
conn.close()
print(f"Loaded {len(rows)} Kuyunjik fragments (>=4 lines, with CDLI).")

# Extract genuinely rare distinctive words (len >= 5, no generic boilerplate)
STOP = {
    'šum-ma', 'a-na', 'i-na', 'ša₂', 'u₂-ul', 'la-a', 'il-lak', 'i-šak-kan',
    'i-mat', 'i-ba-al-luṭ', 'i-bal-luṭ', 'ta-sak₃', 'ta-ra-bak', 'tuš-bat',
    'ta-ša-hal', 'diš-niš', '1-niš', 'ma-la', 'šum-šu₂', 'a-me-lu', 'amēlu',
    'LUGAL', 'DINGIR', 'KUR-šu₂', 'E₂-šu₂', 'ŠU-šu₂', 'IGI-šu₂', 'SAG.DU-su',
    'ka-la', 'gim-ri', 'an-nu-u₂', 'an-ni-tu₄', 'ul-tu', 'it-ti', 'muh-hi',
    'pa-ni', 'ar-ki', 'ki-ma', 'e-li', 'a-di', 'iš-tu', 'ša-a-šu', 'šu-a-tu',
}

def extract_rare_words(atf):
    words = set()
    for ln in atf.splitlines():
        s = ln.strip()
        if not re.match(r"^\d+'?\.", s):
            continue
        body = re.sub(r"^\d+'?\.\s*", "", s)
        body = re.sub(r"\(\$.*?\$\)", " ", body)
        body = re.sub(r"[\[\]#\?\!\<\>\(\)]", "", body)
        for tok in body.split():
            t = tok.strip(".,;:")
            if len(t) >= 5 and t not in STOP and not re.fullmatch(r"[xX\.\-\d]+", t):
                # Require at least one hyphen or determinative {} or sumerogram compound '.' (distinctive morphological word!)
                if ('-' in t or '{' in t or '.' in t):
                    words.add(t)
    return words

def get_3g_lines(signs_str):
    out = []
    for ln in (signs_str or '').splitlines():
        toks = [t for t in ln.split() if t.startswith('ABZ')]
        if len(toks) >= 3:
            out.append(set((toks[i], toks[i+1], toks[i+2]) for i in range(len(toks)-2)))
    return out

frags = {}
word_inv = defaultdict(list)

for r in rows:
    fid, cdli, script, genres, desc, length, width, thickness, atf, signs, n_lines, lb, rb = r
    wset = extract_rare_words(atf)
    frags[fid] = {
        'id': fid, 'cdli': cdli, 'script': script, 'genres': genres, 'desc': desc,
        'length': length, 'width': width, 'thickness': thickness,
        'atf': atf, 'signs': signs, 'n_lines': n_lines, 'lb': lb, 'rb': rb,
        'words': wset, 'abz3': get_3g_lines(signs),
    }
    for w in wset:
        word_inv[(script, w)].append(fid)

# Score pairs sharing ULTRA-RARE words (appearing in ONLY 2..10 fragments across ALL of Nineveh!)
pair_score = defaultdict(float)
pair_words = defaultdict(list)

for (script, w), fids in word_inv.items():
    df = len(fids)
    if 2 <= df <= 10:
        # Ultra-rare words (df=2 or 3) get huge IDF weight!
        idf = 1.0 / math.log2(df + 0.5)
        for i in range(df):
            a = fids[i]
            for j in range(i + 1, df):
                b = fids[j]
                k = (a, b) if a < b else (b, a)
                pair_score[k] += idf
                if len(pair_words[k]) < 8:
                    pair_words[k].append((w, df))

print(f"Scored {len(pair_score)} pairs sharing ultra-rare (df<=10) words.")

def abz_dup(la, lb):
    if not la or not lb:
        return 0.0
    all_b = set().union(*lb)
    all_a = set().union(*la)
    return max(sum(1 for s in la if s & all_b) / len(la), sum(1 for s in lb if s & all_a) / len(lb))

# Filter STRICTLY for NON-DUPLICATE pairs (abz_dup < 0.22!) with >= 3 rare shared words!
cands = []
for (a, b), sc in pair_score.items():
    ws = pair_words[(a, b)]
    if len(ws) < 3 or sc < 1.8:
        continue
    fa, fb = frags[a], frags[b]
    # Skip if both are huge complete tablets
    if (fa['length'] or 0) > 15 and (fb['length'] or 0) > 15:
        continue
    dup = abz_dup(fa['abz3'], fb['abz3'])
    if dup >= 0.22:
        continue  # Strict anti-duplicate filter!
    # Bonus if complementary broken edges OR at least one is unclassified OR Neo-Babylonian (rarer!)
    horiz = int((fa['lb'] == 0 and fa['rb'] == 1 and fb['lb'] == 1 and fb['rb'] == 0) or
                (fb['lb'] == 0 and fb['rb'] == 1 and fa['lb'] == 1 and fa['rb'] == 0))
    has_unclass = int(fa['genres'] == '' or fb['genres'] == '')
    rank_sc = sc * (1.0 + 0.25 * horiz + 0.15 * has_unclass)
    cands.append({
        'a': a, 'b': b, 'cdli_a': fa['cdli'], 'cdli_b': fb['cdli'],
        'script': fa['script'], 'genre_a': fa['genres'], 'genre_b': fb['genres'],
        'lines_a': fa['n_lines'], 'lines_b': fb['n_lines'],
        'rare_sc': round(sc, 2), 'rank_sc': round(rank_sc, 2),
        'n_rare': len(ws), 'rare_words': [f"{w}(df={d})" for w, d in ws[:5]],
        'abz_dup': round(dup, 2), 'horiz': bool(horiz), 'has_unclass': bool(has_unclass),
    })

cands.sort(key=lambda x: x['rank_sc'], reverse=True)
print(f"Found {len(cands)} STRICT NON-DUPLICATE (abz_dup<0.22, >=3 rare words) Kuyunjik candidates!")

# Step 2: Check top 60 against LIVE 2026 eBL API! (Blind validation + novelty filter!)
ebl_cache = {}
def fetch_ebl(fid):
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

def check_join(a, b):
    oa, ob = fetch_ebl(a), fetch_ebl(b)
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

top60 = cands[:60]
blind_hits = []
novel_list = []
print("\n=== LIVE 2026 eBL CHECK ON TOP 60 NON-DUPLICATE RARE-VOCAB PAIRS ===")
for idx, c in enumerate(top60):
    st = check_join(c['a'], c['b'])
    time.sleep(0.08)
    c['live_status'] = st
    if st != 'UNJOINED':
        blind_hits.append(c)
        print(f"  *** BLIND HIT [{st:13s}] #{idx+1:2d}: {c['a']:13s} + {c['b']:13s} | sc={c['rare_sc']:5.2f} dup={c['abz_dup']} | {c['rare_words'][:3]}")
    else:
        novel_list.append(c)
        if idx < 25:
            print(f"      [UNJOINED     ] #{idx+1:2d}: {c['a']:13s} + {c['b']:13s} | sc={c['rare_sc']:5.2f} dup={c['abz_dup']} H={int(c['horiz'])} | {c['rare_words'][:3]}")

print(f"\nBLIND PROSPECTIVE VALIDATION: {len(blind_hits)}/60 already joined in live 2026 eBL; {len(novel_list)}/60 STILL UNJOINED!")

# Step 3: Download CDLI fatcrosses for top 40 UNJOINED + all blind hits and run FIXED 1:1 2D geo matcher!
to_geo = novel_list[:40] + blind_hits[:10]
needed = {}
for c in to_geo:
    needed[c['a']] = c['cdli_a']
    needed[c['b']] = c['cdli_b']

def dl_one(item):
    fid, pnum = item
    out = os.path.join(IMG_DIR, f"{pnum}.jpg")
    if os.path.exists(out) and os.path.getsize(out) > 2000:
        return fid, out
    try:
        req = urllib.request.Request(f"https://cdli.earth/dl/photo/{pnum}.jpg", headers={'User-Agent': 'NinevehJoinResearch/1.0'})
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = resp.read()
        with open(out, 'wb') as f:
            f.write(data)
        return fid, out
    except Exception:
        return fid, None

paths = {}
with ThreadPoolExecutor(max_workers=6) as ex:
    for fid, p in ex.map(dl_one, needed.items()):
        if p:
            paths[fid] = p

feats = {fid: extract_tablet_features(p) for fid, p in paths.items()}
scored_geo = []
for c in to_geo:
    fa, fb = feats.get(c['a']), feats.get(c['b'])
    if not fa or not fb or not fa['faces'] or not fb['faces']:
        continue
    obvA, obvB = fa['faces'][0], fb['faces'][0]
    m_obv = match_fracture_pair(obvA, obvB, angles=(-6, -3, 0, 3, 6))
    m_rev = None
    if len(fa['faces']) >= 2 and len(fb['faces']) >= 2:
        m_rev = match_fracture_pair(fa['faces'][1], fb['faces'][1], angles=(-6, -3, 0, 3, 6))
    dE = round(float(np.linalg.norm(np.array(obvA['clay_lab']) - np.array(obvB['clay_lab']))), 1)
    pA, pB = obvA['pitch_mm'], obvB['pitch_mm']
    tA, tB = fa['thickness_mm'], fb['thickness_mm']
    pitch_ok = (pA is None or pB is None or abs(pA - pB) / max(pA, pB) <= 0.14)
    thick_ok = (tA is None or tB is None or abs(tA - tB) <= 7.0)
    geo_sc = (m_obv['score'] if m_obv else 0.0) + (0.5 * m_rev['score'] if m_rev else 0.0)
    # Combined hybrid score: rare vocabulary + exact-scale 2D geometry + physical compatibility!
    phys_mult = (1.15 if (pA and pB and abs(pA - pB) <= 0.35) else (0.5 if not pitch_ok else 1.0)) * (1.0 if thick_ok else 0.6)
    hybrid_sc = round((c['rare_sc'] * 18.0 + geo_sc) * phys_mult, 1)
    rec = dict(c)
    rec.update({
        'obv': m_obv, 'rev': m_rev, 'geo_sc': round(geo_sc, 1), 'hybrid_sc': hybrid_sc,
        'dE': dE, 'pitch_a': pA, 'pitch_b': pB, 'pitch_ok': pitch_ok,
        'thick_a': tA, 'thick_b': tB, 'thick_ok': thick_ok,
        'size_a': (obvA['w_mm'], obvA['h_mm']), 'size_b': (obvB['w_mm'], obvB['h_mm']),
    })
    scored_geo.append(rec)

scored_geo.sort(key=lambda x: x['hybrid_sc'], reverse=True)
print("\n=== TOP 20 HYBRID (RARE-VOCAB + NON-DUP + 1:1 2D GEOMETRY + PITCH + THICKNESS) ===")
for idx, r in enumerate(scored_geo[:20]):
    om = r['obv'] or {}
    rm = r['rev'] or {}
    print(f"  #{idx+1:2d} [{r['live_status']:13s}] {r['a']:13s} + {r['b']:13s} | hyb={r['hybrid_sc']:5.1f} (rare={r['rare_sc']:4.1f}, geo={r['geo_sc']:5.1f}/{om.get('contact_mm',0):4.1f}mm) | dE={r['dE']:4.1f} | p={r['pitch_a']}/{r['pitch_b']} | th={r['thick_a']}/{r['thick_b']} | {r['rare_words'][:3]}")
    if idx < 12 and r['obv']:
        fa, fb = feats[r['a']], feats[r['b']]
        out = os.path.join(OUT_DIR, f"rank{idx+1:02d}_{r['live_status']}_{r['a'].replace(',','_')}_{r['b'].replace(',','_')}_obv.jpg")
        render_stitched(fa['faces'][0], fb['faces'][0], r['obv'], f"{r['a']} ({r['cdli_a']})", f"{r['b']} ({r['cdli_b']})", out,
                        f"[{r['live_status']}] rare={r['rare_sc']} dE={r['dE']} p={r['pitch_a']}/{r['pitch_b']} th={r['thick_a']}/{r['thick_b']}")
        if r['rev']:
            out_r = os.path.join(OUT_DIR, f"rank{idx+1:02d}_{r['live_status']}_{r['a'].replace(',','_')}_{r['b'].replace(',','_')}_rev.jpg")
            render_stitched(fa['faces'][1], fb['faces'][1], r['rev'], f"{r['a']} REV", f"{r['b']} REV", out_r, f"[{r['live_status']}]")

with open(os.path.join(OUT_DIR, 'hybrid_results.json'), 'w') as f:
    json.dump({'blind_hits': blind_hits, 'scored_geo': scored_geo}, f, indent=2)
print(f"\nSaved Batch 3 hybrid results to {OUT_DIR}")
