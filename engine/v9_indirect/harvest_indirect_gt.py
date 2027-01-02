"""
Precision v9.0 — Step 1: Harvest Real Ground-Truth Indirect Same-Tablet Joins (+)
and Confirmed Parallel-Copy Hard Negatives (//) from eBL!

Strictly separated from the touching-join (+) pipeline (`engine/v8_precision/`).
Extracts:
  1. Confirmed non-touching indirect joins `(+)` from `ebl_fragments.json` (`notes`/`introduction`)
     AND multi-group `joins` in `store_nb`/`store_epic` live eBL caches.
  2. Confirmed parallel duplicate copies (`// K.xxxx`, `// F ...`) from `ebl_fragments.json` & `kuyunjik.sqlite`
     as Gold-Standard Hard Negatives (different tablets of the EXACT SAME canonical text!).
  3. Complete `known_indirect_pairs` exclusion set so our novel discovery sweep only proposes 100% new leads.
"""
import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import os, re, json, sqlite3

import ebl_client
from common import img_path_for, load_ebl_cache

EBL_JSON = f'{DATA_DIR}/ebl_fragments.json'
KUY_DB   = f'{DATA_DIR}/kuyunjik.sqlite'
OUT_DIR  = f'{V9_RESULTS}'
os.makedirs(OUT_DIR, exist_ok=True)

FID_PAT = re.compile(r'\b((?:K|Sm|Rm|Rm-II|DT|BM|Th|Bu|Ki|81-2-4|82-5-22|83-1-18|79-7-8|1879,0708|1881,0204|1882,0323|1882,0522|1883,0118)\.\d+[a-zA-Z]?)\b')

def fmt_mn(mn):
    if isinstance(mn, dict):
        p, n, s = mn.get('prefix', ''), mn.get('number', ''), mn.get('suffix', '')
        return (f"{p}.{n}" + (f".{s}" if s else '')) if p and n else ''
    return str(mn or '')

def norm_fid(raw, valid_ids):
    raw = raw.strip().rstrip('+')
    if raw in valid_ids: return raw
    if raw + '+' in valid_ids: return raw + '+'
    # Handle 83-1-18 -> 1883,0118 etc.
    m = re.match(r'^(\d{2})-(\d{1,2})-(\d{1,2})\.(\d+)$', raw)
    if m:
        yr, mo, dy, num = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
        cand = f"18{yr:02d},{mo:02d}{dy:02d}.{num}"
        if cand in valid_ids: return cand
        if cand + '+' in valid_ids: return cand + '+'
    return None

def main():
    conn = sqlite3.connect(KUY_DB)
    db_map = {}
    for fid, cdli, script, genres, n_lines, atf in conn.execute("SELECT id, cdli, script, genres, n_lines, atf FROM fragments"):
        db_map[fid] = {'id': fid, 'cdli': cdli or '', 'script': script or '', 'genres': genres or '', 'n_lines': n_lines, 'atf': atf or ''}
    conn.close()
    valid_ids = set(db_map.keys())
    print(f"Loaded {len(valid_ids):,} fragments from kuyunjik.sqlite")

    ebl_raw = json.load(open(EBL_JSON))
    gt_indirect_clean = set()   # High-confidence confirmed (+) indirect joins (no '?' uncertainty!)
    all_known_indirect = set()  # All (+) mentions (even uncertain) to exclude from novel discovery
    gt_parallel_dups = set()    # Confirmed parallel duplicate copies (// F or // K.xxxx)

    for f in ebl_raw:
        fid0 = norm_fid(fmt_mn(f.get('museumNumber')), valid_ids)
        if not fid0:
            continue
        notes_txt = ''
        for k in ('notes', 'introduction'):
            val = f.get(k)
            if isinstance(val, dict):
                notes_txt += '\n' + (val.get('text') or '')
            elif isinstance(val, str):
                notes_txt += '\n' + val

        # 1. Extract (+) indirect joins line by line!
        for ln in notes_txt.splitlines():
            if '(+)' in ln:
                is_uncertain = ('?' in ln or 'probably' in ln.lower() or 'perhaps' in ln.lower() or 'cf.' in ln.lower())
                # Look specifically at IDs appearing after '(+)'
                parts = ln.split('(+)')
                for seg in parts[1:]:
                    # Stop at semicolon or '//' so we don't mix parallel citations into (+)
                    seg_clean = re.split(r'[;]|//', seg)[0]
                    for m in FID_PAT.finditer(seg_clean):
                        other = norm_fid(m.group(1), valid_ids)
                        if other and other != fid0:
                            pk = tuple(sorted((fid0, other)))
                            all_known_indirect.add(pk)
                            if not is_uncertain:
                                gt_indirect_clean.add(pk)
            if '//' in ln and '(+)' not in ln:
                seg = ln.split('//', 1)[1]
                for m in FID_PAT.finditer(seg):
                    other = norm_fid(m.group(1), valid_ids)
                    if other and other != fid0:
                        gt_parallel_dups.add(tuple(sorted((fid0, other))))

    # 2. Separate join groups in eBL records (live caches) are indirect joins; pieces inside ONE
    #    group are direct joins and must not be positives here.
    direct_pairs = set()
    for rec in load_ebl_cache().values():
        groups = [[g for g in (norm_fid(x, valid_ids) for x in grp) if g] for grp in rec['joins']]
        for gi, ga in enumerate(groups):
            direct_pairs |= {tuple(sorted((a, b))) for a in ga for b in ga if a != b}
            if len(groups) < 2:
                continue
            for gb in groups[gi + 1:]:
                for a in ga:
                    for b in gb:
                        if a != b:
                            pk = tuple(sorted((a, b)))
                            all_known_indirect.add(pk)
                            gt_indirect_clean.add(pk)
    gt_indirect_clean -= direct_pairs

    # 3. Also harvest explicit // F parallel copies directly from kuyunjik.sqlite ATF!
    for fid, info in db_map.items():
        for ln in info['atf'].splitlines():
            s = ln.strip()
            if s.startswith('// F '):
                for m in FID_PAT.finditer(s):
                    other = norm_fid(m.group(1), valid_ids)
                    if other and other != fid:
                        gt_parallel_dups.add(tuple(sorted((fid, other))))

    # Remove any pair that appears in both sets from parallel_dups
    gt_parallel_dups -= all_known_indirect

    # Filter benchmark pairs to n_lines >= 2 on both sides!
    gt_pos = sorted([p for p in gt_indirect_clean if db_map[p[0]]['n_lines'] >= 2 and db_map[p[1]]['n_lines'] >= 2])
    gt_neg_par = sorted([p for p in gt_parallel_dups if db_map[p[0]]['n_lines'] >= 2 and db_map[p[1]]['n_lines'] >= 2])

    print(f"\nHarvested Clean Ground-Truth Indirect Joins (+): {len(gt_pos):,} pairs (total known (+): {len(all_known_indirect):,})")
    print(f"Harvested Confirmed Parallel Duplicate Copies (//): {len(gt_neg_par):,} pairs")

    # Select balanced photo-ready benchmark subset: up to 160 clean GT indirect (+) + up to 240 parallel-copy hard negatives!
    # Prioritize pairs that already have local photos first, then download remaining up to cap!
    def has_both_local(p):
        return (os.path.exists(img_path_for(p[0], db_map[p[0]]['cdli'])) and
                os.path.exists(img_path_for(p[1], db_map[p[1]]['cdli'])))

    gt_pos.sort(key=lambda p: (not has_both_local(p), p))
    gt_neg_par.sort(key=lambda p: (not has_both_local(p), p))
    bench_pos = gt_pos[:160]
    bench_neg = gt_neg_par[:240]

    uniq = sorted(set((f, db_map[f]['cdli']) for p in (bench_pos + bench_neg) for f in p))
    miss = [u for u in uniq if not (os.path.exists(img_path_for(u[0], u[1])) and os.path.getsize(img_path_for(u[0], u[1])) > 4000)]
    print(f"Benchmark photos: {len(uniq)} unique shards ({len(uniq)-len(miss)} cached, {len(miss)} to download via eBL API)...", flush=True)
    for fid, cdli in miss:
        err = ebl_client.fetch_photo(fid, img_path_for(fid, cdli))
        if err:
            print(f"  no photo for {fid}: {err}")

    bench_pos_ok = [p for p in bench_pos if has_both_local(p)]
    bench_neg_ok = [p for p in bench_neg if has_both_local(p)]
    print(f"Photo-ready Benchmark: {len(bench_pos_ok)} Confirmed Indirect (+) | {len(bench_neg_ok)} Confirmed Parallel-Copy Hard Negatives!")

    out_path = os.path.join(OUT_DIR, 'indirect_gt_benchmark.json')
    json.dump({
        'n_all_known_indirect': len(all_known_indirect),
        'all_known_indirect': sorted([list(p) for p in all_known_indirect]),
        'bench_pos': [list(p) for p in bench_pos_ok],
        'bench_neg_parallel': [list(p) for p in bench_neg_ok],
    }, open(out_path, 'w'), indent=2)
    print(f"Saved -> {out_path}")

if __name__ == '__main__':
    main()
