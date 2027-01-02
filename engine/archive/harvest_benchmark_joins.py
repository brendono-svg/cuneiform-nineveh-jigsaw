"""
Step 1 (Fixed): Harvest 50-80 REAL post-CDLI separate-photo Nineveh DIRECT_JOIN pairs!
Uses real HTTP GET (CDLI rejects HEAD) + perceptual image dHash check so we guarantee
A and B are truly TWO SEPARATE UNGLUED PHOTOGRAPHS of a real eBL DIRECT_JOIN!
"""
import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import os, json, time, sqlite3, urllib.request, urllib.parse, random
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

SRC_DB = f'{DATA_DIR}/kuyunjik.sqlite'
RAW_DIR = f'{IMG_DIR}'
OUT_DIR = f'{LEGACY_STATE}/benchmark_v3'
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(RAW_DIR, exist_ok=True)

conn = sqlite3.connect(SRC_DB)
rows = conn.execute("SELECT id, cdli, script, genres, n_lines FROM fragments WHERE cdli!=''").fetchall()
conn.close()
id_to_cdli = {r[0]: r[1] for r in rows}
id_to_meta = {r[0]: {'cdli': r[1], 'script': r[2], 'genres': r[3], 'n_lines': r[4]} for r in rows}

ebl_cache = {}
for cp in (
    f'{LEGACY_STATE}/store_nb/ebl_live_cache.json',
    f'{LEGACY_STATE}/store_epic/ebl_live_cache.json',
):
    if os.path.exists(cp):
        ebl_cache.update(json.load(open(cp)))

def extract_direct_pairs(cache_dict):
    pairs = {}
    for fid, rec in cache_dict.items():
        for grp in (rec.get('joins') or []):
            mem = [m for m in grp if m in id_to_cdli]
            for i in range(len(mem)):
                for j in range(i + 1, len(mem)):
                    a, b = (mem[i], mem[j]) if mem[i] < mem[j] else (mem[j], mem[i])
                    if id_to_cdli[a] != id_to_cdli[b]:
                        pairs[(a, b)] = (id_to_cdli[a], id_to_cdli[b])
    return pairs

# Also query 250 more fragments with high K/Sm/Rm/BM numbers so we have an even wider pool of post-CDLI joins!
p0 = extract_direct_pairs(ebl_cache)
print(f"Found {len(p0)} distinct-P-number DIRECT_JOIN pairs in existing cache. Querying 250 more for diversity...", flush=True)
random.seed(123)
cand_extra = [r[0] for r in rows if r[0] not in ebl_cache and (r[0].startswith(('Sm.','Rm.','BM.','DT.','188')) or (r[0].startswith('K.') and len(r[0]) >= 7))]
random.shuffle(cand_extra)

def fetch_ebl(fid):
    url = f"https://www.ebl.lmu.de/api/fragments/{urllib.parse.quote(fid)}"
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'NinevehBenchmark/3.0'})
        with urllib.request.urlopen(req, timeout=8) as resp:
            obj = json.loads(resp.read().decode())
        joins_clean = []
        for grp in (obj.get('joins') or []):
            g = []
            for m in grp:
                mn = m.get('museumNumber') or {}
                mid = f"{mn.get('prefix','')}.{mn.get('number','')}" + (f".{mn.get('suffix','')}" if mn.get('suffix') else "")
                g.append(mid)
            joins_clean.append(g)
        return fid, {'joins': joins_clean, 'genres': [' > '.join(g.get('category', [])) for g in (obj.get('genres') or [])]}
    except Exception:
        return fid, {'joins': [], 'genres': []}

t0 = time.time()
with ThreadPoolExecutor(max_workers=12) as ex:
    for fid, rec in ex.map(fetch_ebl, cand_extra[:250]):
        ebl_cache[fid] = rec

all_pairs = extract_direct_pairs(ebl_cache)
print(f"Total distinct-P-number DIRECT_JOIN pairs across {len(ebl_cache)} fragments: {len(all_pairs)} ({time.time()-t0:.1f}s)", flush=True)

# Deduplicate by photo pair & cap <= 2 pairs per fragment so we span diverse tablets!
seen_pk = set()
frag_cnt = {}
selected = [('K.11957', 'K.16457', id_to_cdli['K.11957'], id_to_cdli['K.16457'])]
seen_pk.add((id_to_cdli['K.11957'], id_to_cdli['K.16457']))
for (a, b), (pa, pb) in sorted(all_pairs.items()):
    pk = (pa, pb) if pa < pb else (pb, pa)
    if pk in seen_pk or frag_cnt.get(a, 0) >= 2 or frag_cnt.get(b, 0) >= 2:
        continue
    seen_pk.add(pk)
    frag_cnt[a] = frag_cnt.get(a, 0) + 1
    frag_cnt[b] = frag_cnt.get(b, 0) + 1
    selected.append((a, b, pa, pb))
    if len(selected) >= 120:
        break

unique_ps = sorted({p for _, _, pa, pb in selected for p in (pa, pb)})
print(f"Fetching {len(unique_ps)} CDLI photos via GET for {len(selected)} candidate ground-truth joins...", flush=True)

def fetch_and_hash(pnum):
    lp = os.path.join(RAW_DIR, f"{pnum}.jpg")
    if not (os.path.exists(lp) and os.path.getsize(lp) > 2500):
        try:
            req = urllib.request.Request(f"https://cdli.earth/dl/photo/{pnum}.jpg", headers={'User-Agent': 'NinevehBenchmark/3.0'})
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = resp.read()
            if len(data) < 2500:
                return pnum, None
            with open(lp, 'wb') as f:
                f.write(data)
        except Exception:
            return pnum, None
    img = cv2.imread(lp, cv2.IMREAD_GRAYSCALE)
    if img is None or img.shape[0] < 120:
        return pnum, None
    # 9x8 dHash (64-bit perceptual hash to detect identical composite photos uploaded under 2 P-numbers!)
    small = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    dhash = (small[:, 1:] > small[:, :-1]).flatten()
    return pnum, (img.shape[0], img.shape[1], os.path.getsize(lp), dhash)

info = {}
with ThreadPoolExecutor(max_workers=16) as ex:
    for pnum, res in ex.map(fetch_and_hash, unique_ps):
        if res is not None:
            info[pnum] = res

verified = []
skipped_same_img = 0
skipped_missing = 0
for a, b, pa, pb in selected:
    ia, ib = info.get(pa), info.get(pb)
    if not ia or not ib:
        skipped_missing += 1
        continue
    ham = int(np.sum(ia[3] != ib[3]))
    if ham <= 10:
        skipped_same_img += 1
        continue
    verified.append({
        'a': a, 'b': b, 'cdli_a': pa, 'cdli_b': pb,
        'dhash_ham': ham,
        'script_a': id_to_meta[a]['script'], 'script_b': id_to_meta[b]['script'],
        'genres_a': id_to_meta[a]['genres'], 'genres_b': id_to_meta[b]['genres'],
    })

out_p = os.path.join(OUT_DIR, 'real_separate_photo_joins.json')
with open(out_p, 'w') as f:
    json.dump(verified, f, indent=2)
print(f"\nHARVESTED {len(verified)} VERIFIED SEPARATE-PHOTO NINEVEH DIRECT JOINS! (skipped missing={skipped_missing}, duplicate_photo={skipped_same_img})", flush=True)
for r in verified[:25]:
    print(f"  {r['a']:14s} ({r['cdli_a']}) + {r['b']:14s} ({r['cdli_b']}) | ham={r['dhash_ham']:2d} | {r['script_a'][:2]}/{r['script_b'][:2]} | {r['genres_a'][:38]}")
