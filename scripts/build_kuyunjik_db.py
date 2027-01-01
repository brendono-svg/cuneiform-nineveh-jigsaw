#!/usr/bin/env python3
"""
Build data/kuyunjik.sqlite from the eBL Zenodo dump (data/ebl_fragments.json).

This rebuilds the `fragments` table used by every engine (v5 -> v9). The column
rules below were checked against the original database used in the research
runs:

    n_lines, has_obv, has_rev, has_left_edge, has_right_edge,
    left_broken, right_broken, bot_broken, metadata ....... 100% identical
    top_broken ............................................ 99.6% identical
        (65 / 15,537 rows differ; the original flag came from a lost
         ad-hoc script; this column is only a weak v5-v7 feature and is
         not used by the v9 indirect engine)

Usage:
    python scripts/build_kuyunjik_db.py [--ebl data/ebl_fragments.json] [--out data/kuyunjik.sqlite]
                                        [--compare /path/to/original.sqlite]
"""
import argparse, json, os, re, sqlite3, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'engine'))
from jigsaw_paths import DATA_DIR  # noqa: E402

SCHEMA = """
CREATE TABLE fragments (
    id TEXT PRIMARY KEY,
    cdli TEXT,
    script TEXT,
    genres TEXT,
    description TEXT,
    length REAL,
    width REAL,
    thickness REAL,
    atf TEXT,
    signs TEXT,
    n_lines INTEGER,
    has_obv INTEGER,
    has_rev INTEGER,
    has_left_edge INTEGER,
    has_right_edge INTEGER,
    top_broken INTEGER,
    bot_broken INTEGER,
    left_broken INTEGER,
    right_broken INTEGER
);
CREATE INDEX idx_script ON fragments(script);
CREATE INDEX idx_cdli ON fragments(cdli);
"""
COLS = ['id', 'cdli', 'script', 'genres', 'description', 'length', 'width', 'thickness', 'atf', 'signs',
        'n_lines', 'has_obv', 'has_rev', 'has_left_edge', 'has_right_edge',
        'top_broken', 'bot_broken', 'left_broken', 'right_broken']
LINE = re.compile(r"^(\d+)('?)\.\s*(.*)$")


def _val(d):
    return d.get('value') if isinstance(d, dict) else None


def derive(atf):
    atf = atf or ''
    low = atf.lower()
    tl = [m for m in (LINE.match(l.strip()) for l in atf.split('\n')) if m]
    n = len(tl)
    bodies = [m.group(3) for m in tl]
    l_ell = sum(b.startswith('[...') for b in bodies) / n if n else 0.0
    r_ell = sum(b.endswith('...]') for b in bodies) / n if n else 0.0
    return {
        'n_lines': n,
        'has_obv': int('@obverse' in low),
        'has_rev': int('@reverse' in low),
        'has_left_edge': int('@left' in low),
        'has_right_edge': int('@right' in low),
        'top_broken': int(bool(tl and tl[0].group(2))),   # first numbered line is primed (1'. ...)
        'bot_broken': 0,                                   # never set in the original build
        'left_broken': int(l_ell > 0.3),                   # >30% of lines open with "[..."
        'right_broken': int(r_ell > 0.3),                  # >30% of lines close with "...]"
    }


def row_for(f):
    genres = '; '.join(' > '.join(g.get('category', [])) for g in (f.get('genres') or []))
    script = (f.get('script') or {}).get('period')
    r = {
        'id': f['_id'],
        'cdli': ((f.get('externalNumbers') or {}).get('cdliNumber') or ''),
        'script': script if script is not None else 'None',
        'genres': genres,
        'description': f.get('description') or '',
        'length': _val(f.get('length')),
        'width': _val(f.get('width')),
        'thickness': _val(f.get('thickness')),
        'atf': f.get('atf') or '',
        'signs': f.get('signs') or '',
    }
    r.update(derive(r['atf']))
    return r


def build(ebl_path, out_path):
    data = json.load(open(ebl_path, encoding='utf-8'))
    kuy = [f for f in data if f.get('collection') == 'Kuyunjik']
    if os.path.exists(out_path):
        os.remove(out_path)
    con = sqlite3.connect(out_path)
    con.executescript(SCHEMA)
    q = f"INSERT OR REPLACE INTO fragments ({','.join(COLS)}) VALUES ({','.join('?' * len(COLS))})"
    con.executemany(q, ([row_for(f)[c] for c in COLS] for f in kuy))
    con.commit()
    n = con.execute('SELECT COUNT(*) FROM fragments').fetchone()[0]
    con.close()
    print(f'Wrote {n:,} Kuyunjik fragments -> {out_path}')
    return out_path


def compare(new_path, old_path):
    def load(p):
        c = sqlite3.connect(p)
        return {r[0]: dict(zip(COLS, r)) for r in c.execute(f"SELECT {','.join(COLS)} FROM fragments")}
    a, b = load(new_path), load(old_path)
    print(f'rows new={len(a):,} old={len(b):,} common={len(a.keys() & b.keys()):,}')
    for c in COLS[1:]:
        diff = sum(1 for k in a.keys() & b.keys() if (a[k][c] or None) != (b[k][c] or None))
        print(f'  {c:15s} {"OK" if diff == 0 else f"{diff} rows differ"}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ebl', default=os.path.join(DATA_DIR, 'ebl_fragments.json'))
    ap.add_argument('--out', default=os.path.join(DATA_DIR, 'kuyunjik.sqlite'))
    ap.add_argument('--compare', help='optional reference DB to diff against')
    a = ap.parse_args()
    build(a.ebl, a.out)
    if a.compare:
        compare(a.out, a.compare)
