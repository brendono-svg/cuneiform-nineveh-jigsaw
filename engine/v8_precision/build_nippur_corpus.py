"""
Step 1 of Precision v8.0 Cross-Museum Jigsaw Engine:
Build a clean SQLite database of ALL Nippur (mod. Nuffar) cuneiform tablets & fragments
from the global CDLI catalog (`cdli_cat.csv`) + full ATF dump (`cdliatf_unblocked.atf`),
normalized by museum/continent, period, genre, physical caliper dimensions (height/width/thickness),
broken-edge flags, excavation findspot/square, photo availability, and known join groups!
"""
import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import os, csv, re, sqlite3, time
from collections import Counter, defaultdict

CAT_CSV = f'{DATA_DIR}/cdli_cat.csv'
ATF_TXT = f'{DATA_DIR}/cdliatf_unblocked.atf'
OUT_DB  = f'{DATA_DIR}/nippur_cross_museum.sqlite'


def norm_museum(coll):
    c = (coll or '').strip()
    cl = c.lower()
    if 'pennsylvania' in cl or 'university museum' in cl: return 'PENN_PHILADELPHIA'
    if 'hilprecht' in cl or 'jena' in cl: return 'HILPRECHT_JENA'
    if 'istanbul' in cl or 'arkeoloji' in cl or 'eski şark' in cl: return 'ISTANBUL_AM'
    if 'oriental institute' in cl or 'chicago' in cl: return 'OIM_CHICAGO'
    if 'iraq' in cl or 'baghdad' in cl: return 'IRAQ_BAGHDAD'
    if 'yale' in cl or 'nies' in cl: return 'YALE_NEWHAVEN'
    if 'british museum' in cl: return 'BRITISH_MUSEUM'
    if 'vorderasiatisch' in cl or 'berlin' in cl: return 'VAM_BERLIN'
    if 'louvre' in cl: return 'LOUVRE_PARIS'
    if 'free library' in cl: return 'FLP_PHILADELPHIA'
    if 'ashmolean' in cl: return 'ASHMOLEAN_OXFORD'
    if 'banca' in cl: return 'BANCA_ROME'
    if 'horn' in cl: return 'HORN_ANDREWS'
    if not c or 'unlocated' in cl or 'private' in cl: return 'OTHER_UNLOCATED'
    return 'OTHER_' + re.sub(r'[^A-Z0-9]+', '_', c[:24].upper()).strip('_')


def norm_period(per):
    p = (per or '').lower()
    if 'old babylonian' in p or 'early old babylonian' in p or 'isin-larsa' in p: return 'OLD_BABYLONIAN'
    if 'ur iii' in p: return 'UR_III'
    if 'middle babylonian' in p or 'kassite' in p: return 'MIDDLE_BABYLONIAN'
    if 'old akkadian' in p: return 'OLD_AKKADIAN'
    if 'ed iii' in p or 'early dynastic' in p: return 'EARLY_DYNASTIC'
    if 'neo-babylonian' in p or 'achaemenid' in p or 'hellenistic' in p or 'late babylonian' in p: return 'LATE_BABYLONIAN'
    if 'neo-assyrian' in p: return 'NEO_ASSYRIAN'
    return 'OTHER'


def parse_float(v):
    if not v: return 0.0
    m = re.search(r'(\d+(?:\.\d+)?)', str(v))
    return float(m.group(1)) if m else 0.0


def analyze_atf_structure(atf):
    """Extract preserved line counts, obverse/reverse counts, and exact broken-edge topology from ATF."""
    lines = [ln.strip() for ln in (atf or '').splitlines() if ln.strip()]
    obv_l = rev_l = n_rulings = 0
    face = 'obv'
    top_broken = bot_broken = left_broken = right_broken = 0
    n_left_brk_lines = n_right_brk_lines = n_text_lines = 0
    first_ln_num = ''
    for ln in lines:
        low = ln.lower()
        if low.startswith('@reverse'): face = 'rev'; continue
        if low.startswith('@obverse'): face = 'obv'; continue
        if low.startswith('$') and 'ruling' in low: n_rulings += 1; continue
        if low.startswith('$') and ('beginning' in low or 'top' in low) and ('broken' in low or 'missing' in low):
            if face == 'obv': top_broken = 1
        if low.startswith('$') and ('rest' in low or 'end' in low or 'bottom' in low) and ('broken' in low or 'missing' in low):
            if face == 'obv': bot_broken = 1
        m = re.match(r"^([0-9a-zA-Z']+)\.\s+(.*)$", ln)
        if m:
            lnum, body = m.group(1), m.group(2).strip()
            if not first_ln_num and face == 'obv':
                first_ln_num = lnum
                if "'" in lnum: top_broken = 1
            n_text_lines += 1
            if face == 'obv': obv_l += 1
            else: rev_l += 1
            if body.startswith('[') or body.startswith('...'):
                n_left_brk_lines += 1
            if body.endswith(']') or body.endswith('...') or body.endswith('x'):
                n_right_brk_lines += 1
    if n_text_lines > 0:
        if n_left_brk_lines / n_text_lines >= 0.35: left_broken = 1
        if n_right_brk_lines / n_text_lines >= 0.35: right_broken = 1
    is_broken = 1 if (top_broken or bot_broken or left_broken or right_broken or ('[' in atf)) else 0
    return n_text_lines, obv_l, rev_l, n_rulings, top_broken, bot_broken, left_broken, right_broken, is_broken


def main():
    t0 = time.time()
    # 1. Load ALL Nippur catalog rows first
    nip_meta = {}
    with open(CAT_CSV, errors='replace') as f:
        for r in csv.DictReader(f):
            if (r.get('provenience') or '').strip() != 'Nippur (mod. Nuffar)':
                continue
            raw_id = (r.get('id_text') or '').strip()
            if not raw_id.isdigit():
                continue
            pid = f"P{int(raw_id):06d}"
            nip_meta[pid] = {
                'pid': pid,
                'museum_no': (r.get('museum_no') or '').strip(),
                'designation': (r.get('designation') or '').strip(),
                'collection': (r.get('collection') or '').strip(),
                'museum_grp': norm_museum(r.get('collection')),
                'period_raw': (r.get('period') or '').strip(),
                'period_grp': norm_period(r.get('period')),
                'genre': (r.get('genre') or '').strip(),
                'subgenre': (r.get('subgenre') or '').strip(),
                'language': (r.get('language') or '').strip(),
                'object_type': (r.get('object_type') or '').strip(),
                'preservation': (r.get('object_preservation') or '').strip(),
                'condition': (r.get('condition_description') or '').strip(),
                'height_mm': parse_float(r.get('height')),
                'width_mm': parse_float(r.get('width')),
                'thick_mm': parse_float(r.get('thickness')),
                'excavation_no': (r.get('excavation_no') or '').strip(),
                'findspot': (r.get('findspot_square') or '').strip(),
                'strat_level': (r.get('stratigraphic_level') or '').strip(),
                'composite_id': (r.get('composite_id') or '').strip(),
                'join_info': (r.get('join_information') or '').strip(),
                'photo_up': 1 if (r.get('photo_up') or '').strip() else 0,
            }
    print(f"Indexed {len(nip_meta):,} Nippur catalog entries in {time.time()-t0:.1f}s", flush=True)

    # 2. Stream full CDLI ATF dump and attach ATF to every Nippur tablet!
    atf_map = {}
    cur_p = None; buf = []
    with open(ATF_TXT, errors='replace') as f:
        for ln in f:
            if ln.startswith('&P'):
                if cur_p in nip_meta and buf:
                    atf_map[cur_p] = ''.join(buf)
                pid = ln[1:8].strip()
                cur_p = pid if pid in nip_meta else None
                buf = [ln] if cur_p else []
            elif cur_p is not None:
                buf.append(ln)
    if cur_p in nip_meta and buf:
        atf_map[cur_p] = ''.join(buf)
    print(f"Attached ATF to {len(atf_map):,} Nippur tablets in {time.time()-t0:.1f}s", flush=True)

    # 3. Write clean SQLite DB
    if os.path.exists(OUT_DB):
        os.remove(OUT_DB)
    conn = sqlite3.connect(OUT_DB)
    conn.execute("""
        CREATE TABLE tablets (
            pid TEXT PRIMARY KEY,
            museum_no TEXT, designation TEXT, collection TEXT, museum_grp TEXT,
            period_raw TEXT, period_grp TEXT, genre TEXT, subgenre TEXT, language TEXT,
            object_type TEXT, preservation TEXT, condition TEXT,
            height_mm REAL, width_mm REAL, thick_mm REAL,
            excavation_no TEXT, findspot TEXT, strat_level TEXT,
            composite_id TEXT, join_info TEXT, photo_up INTEGER,
            n_lines INTEGER, obv_lines INTEGER, rev_lines INTEGER, n_rulings INTEGER,
            top_broken INTEGER, bot_broken INTEGER, left_broken INTEGER, right_broken INTEGER,
            is_broken INTEGER, atf TEXT
        )
    """)

    rows_ins = []
    stats_mus = Counter(); stats_per = Counter(); stats_brk = 0; stats_known_j = 0
    for pid, m in nip_meta.items():
        atf = atf_map.get(pid, '')
        nl, ol, rl, nr, tb, bb, lb, rb, is_b = analyze_atf_structure(atf)
        # Also mark broken if catalog explicitly says fragment/broken
        pres_l = (m['preservation'] + ' ' + m['condition']).lower()
        if any(k in pres_l for k in ('frag', 'broken', 'missing', 'half', 'corner', 'flake', 'piece')):
            is_b = 1
        elif 'complete' in pres_l and nl > 0 and not (tb or bb or lb or rb):
            is_b = 0
        if nl >= 3 and is_b:
            stats_brk += 1
            stats_mus[m['museum_grp']] += 1
            stats_per[m['period_grp']] += 1
        if m['join_info'] or '+' in m['museum_no']:
            stats_known_j += 1
        rows_ins.append((
            pid, m['museum_no'], m['designation'], m['collection'], m['museum_grp'],
            m['period_raw'], m['period_grp'], m['genre'], m['subgenre'], m['language'],
            m['object_type'], m['preservation'], m['condition'],
            m['height_mm'], m['width_mm'], m['thick_mm'],
            m['excavation_no'], m['findspot'], m['strat_level'],
            m['composite_id'], m['join_info'], m['photo_up'],
            nl, ol, rl, nr, tb, bb, lb, rb, is_b, atf
        ))

    conn.executemany("INSERT INTO tablets VALUES (" + ",".join(["?"]*32) + ")", rows_ins)
    conn.execute("CREATE INDEX idx_mus_per ON tablets(museum_grp, period_grp, is_broken, n_lines)")
    conn.commit()
    conn.close()

    print(f"\nSaved {len(rows_ins):,} Nippur tablets -> {OUT_DB} in {time.time()-t0:.1f}s")
    print(f"Broken fragments with >=3 ATF lines: {stats_brk:,} (known joins in catalog: {stats_known_j:,})")
    print("  By Museum Group (broken >=3 lines):")
    for mg, c in stats_mus.most_common(12):
        print(f"    {mg:22s}: {c:5,}")
    print("  By Period Group (broken >=3 lines):")
    for pg, c in stats_per.most_common(8):
        print(f"    {pg:22s}: {c:5,}")


if __name__ == '__main__':
    main()
