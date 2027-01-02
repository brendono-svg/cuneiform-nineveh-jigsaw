import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import sqlite3, re, json, math, os
from collections import Counter, defaultdict

DB_PATH = f'{DATA_DIR}/kuyunjik.sqlite'
OUT_DIR = f'{LEGACY_RESULTS}'
os.makedirs(OUT_DIR, exist_ok=True)

conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()

rows = cur.execute('''
    SELECT id, cdli, script, genres, description, length, width, thickness,
           atf, signs, n_lines, has_obv, has_rev, top_broken, bot_broken, left_broken, right_broken
    FROM fragments
    WHERE cdli != '' AND script IN ('Neo-Assyrian', 'Neo-Babylonian')
''').fetchall()
print(f"Loaded {len(rows)} Kuyunjik fragments with CDLI numbers and NA/NB script.")

def parse_abz_lines(signs_str):
    """Parse ABZ sign codes per line, ignoring X (damaged) and empty tokens."""
    lines = []
    for ln in signs_str.splitlines():
        toks = [t for t in ln.strip().split() if t.startswith('ABZ')]
        if toks:
            lines.append(toks)
    return lines

def extract_rulings_signature(atf):
    """Extract sequence of line-gap counts between '$ single ruling' / '$ double ruling'."""
    gaps = []
    cur_cnt = 0
    for ln in atf.splitlines():
        s = ln.strip()
        if re.match(r"^\d+'?\.", s):
            cur_cnt += 1
        elif 'ruling' in s and s.startswith('$'):
            if cur_cnt > 0:
                gaps.append(cur_cnt)
            cur_cnt = 0
    return gaps

def extract_edge_tokens(atf):
    """Extract clean transliterated word tokens (ignoring damaged x, [...], markers)."""
    toks = []
    for ln in atf.splitlines():
        s = ln.strip()
        if not re.match(r"^\d+'?\.", s):
            continue
        body = re.sub(r"^\d+'?\.\s*", "", s)
        # remove brackets, damage markers, comments
        body = re.sub(r"\(\$.*?\$\)", " ", body)
        body = re.sub(r"[\[\]#\?\!\<\>]", "", body)
        for w in body.split():
            w_clean = w.strip(".,;:")
            if len(w_clean) >= 3 and w_clean not in ('...', 'x', 'x-x', 'x-x-x', 'DIŠ', 'ana', 'ina', 'ša', 'u₃', 'ul', 'la', 'ki', 'lu', 'šum-ma', 'BE'):
                if not re.fullmatch(r"[x\.]+", w_clean):
                    toks.append(w_clean)
    return toks

# Build data structures
frags = {}
ngram_index = defaultdict(list)   # (script, 3-gram) -> list of frag ids
word_index = defaultdict(list)    # (script, rare word) -> list of frag ids

for r in rows:
    fid, cdli, script, genres, desc, length, width, thickness, atf, signs, n_lines, has_obv, has_rev, tb, bb, lb, rb = r
    abz_lines = parse_abz_lines(signs)
    flat_abz = [t for ln in abz_lines for t in ln]
    # 3-grams within each line (not crossing line breaks!)
    ngrams = set()
    for ln in abz_lines:
        for i in range(len(ln) - 2):
            ngrams.add((ln[i], ln[i+1], ln[i+2]))
        for i in range(len(ln) - 3):
            ngrams.add((ln[i], ln[i+1], ln[i+2], ln[i+3]))
    words = set(extract_edge_tokens(atf))
    rulings = extract_rulings_signature(atf)
    frags[fid] = {
        'id': fid, 'cdli': cdli, 'script': script, 'genres': genres, 'desc': desc,
        'length': length, 'width': width, 'thickness': thickness,
        'n_lines': n_lines, 'has_obv': has_obv, 'has_rev': has_rev,
        'tb': tb, 'bb': bb, 'lb': lb, 'rb': rb,
        'n_abz': len(flat_abz), 'ngrams': ngrams, 'words': words, 'rulings': rulings,
        'atf': atf,
    }
    for ng in ngrams:
        ngram_index[(script, ng)].append(fid)
    for w in words:
        word_index[(script, w)].append(fid)

print(f"Indexed {len(ngram_index)} ABZ 3/4-grams and {len(word_index)} lexical words.")

# Filter out overly common n-grams (> 25 fragments) and words (> 20 fragments)
# Rare n-grams/words appearing in 2..15 fragments are strong signal of same composition/tablet!
pair_ng_score = defaultdict(float)
pair_shared_ng = defaultdict(int)
pair_word_score = defaultdict(float)
pair_shared_words = defaultdict(list)

for (script, ng), fids in ngram_index.items():
    df = len(fids)
    if 2 <= df <= 20:
        w = (1.5 if len(ng) == 4 else 1.0) / math.log2(df + 1.0)
        for i in range(df):
            a = fids[i]
            for j in range(i + 1, df):
                b = fids[j]
                k = (a, b) if a < b else (b, a)
                pair_ng_score[k] += w
                pair_shared_ng[k] += 1

for (script, word), fids in word_index.items():
    df = len(fids)
    if 2 <= df <= 12 and len(word) >= 6:  # distinctive long/compound Akkadian/Sumerian words!
        w = 1.0 / math.log2(df + 1.0)
        for i in range(df):
            a = fids[i]
            for j in range(i + 1, df):
                b = fids[j]
                k = (a, b) if a < b else (b, a)
                pair_word_score[k] += w
                if len(pair_shared_words[k]) < 6:
                    pair_shared_words[k].append(word)

print(f"Scored {len(pair_ng_score)} ABZ-overlapping pairs and {len(pair_word_score)} rare-word-overlapping pairs.")

# Now find TWO high-interest classes of candidates:
# CLASS 1: "Complementary Horizontal Split Candidates" (one left-intact/right-broken, one left-broken/right-intact)
#          sharing rare words or rare ABZ n-grams AND compatible line counts / ruling patterns!
# CLASS 2: "Unclassified -> Known/Unclassified" pairs with strong rare-word + rare-ABZ overlap
#          (where at least one fragment has NO genre yet, and they aren't huge verbatim duplicates!)

def line_dup_ratio(atfA, atfB):
    """Estimate if two fragments are verbatim duplicate copies (bad for physical joins) vs complementary."""
    def norm_lines(atf):
        out = set()
        for ln in atf.splitlines():
            s = re.sub(r"^\d+'?\.\s*", "", ln.strip())
            s = re.sub(r"[\[\]#\?\!\.\s]+", " ", s).strip()
            if len(s) >= 18:
                out.add(s)
        return out
    lA, lB = norm_lines(atfA), norm_lines(atfB)
    if not lA or not lB:
        return 0.0
    inter = len(lA & lB)
    return inter / min(len(lA), len(lB))

all_pairs = set(pair_ng_score.keys()) | set(pair_word_score.keys())

horiz_cands = []
unclass_cands = []
general_cands = []

for (a, b) in all_pairs:
    fa, fb = frags[a], frags[b]
    ng_sc = pair_ng_score.get((a, b), 0.0)
    wd_sc = pair_word_score.get((a, b), 0.0)
    tot = ng_sc + 1.4 * wd_sc
    if tot < 2.2:
        continue
    # Skip if both are giant complete tablets (>15cm)
    if (fa['length'] or 0) > 16 and (fb['length'] or 0) > 16:
        continue
    # Check thickness compatibility if both known
    if fa['thickness'] and fb['thickness'] and abs(fa['thickness'] - fb['thickness']) > 1.0:
        continue
    
    # Horizontal complementary?
    horiz_comp = (
        (fa['lb'] == 0 and fa['rb'] == 1 and fb['lb'] == 1 and fb['rb'] == 0) or
        (fb['lb'] == 0 and fb['rb'] == 1 and fa['lb'] == 1 and fa['rb'] == 0)
    )
    # At least one unclassified?
    has_unclass = (fa['genres'] == '' or fb['genres'] == '')
    # Exact duplicate ratio
    dup = line_dup_ratio(fa['atf'], fb['atf'])
    
    rec = {
        'a': a, 'b': b,
        'cdli_a': fa['cdli'], 'cdli_b': fb['cdli'],
        'script': fa['script'],
        'genre_a': fa['genres'], 'genre_b': fb['genres'],
        'lines_a': fa['n_lines'], 'lines_b': fb['n_lines'],
        'ng_score': round(ng_sc, 2), 'wd_score': round(wd_sc, 2), 'total': round(tot, 2),
        'shared_words': pair_shared_words.get((a, b), []),
        'horiz_comp': horiz_comp, 'dup_ratio': round(dup, 2),
        'dims_a': (fa['length'], fa['width'], fa['thickness']),
        'dims_b': (fb['length'], fb['width'], fb['thickness']),
    }
    if horiz_comp and dup < 0.25 and tot >= 2.5:
        horiz_cands.append(rec)
    if has_unclass and dup < 0.4 and tot >= 3.2:
        unclass_cands.append(rec)
    if dup < 0.25 and tot >= 4.0:
        general_cands.append(rec)

horiz_cands.sort(key=lambda x: x['total'], reverse=True)
unclass_cands.sort(key=lambda x: x['total'], reverse=True)
general_cands.sort(key=lambda x: x['total'], reverse=True)

print(f"\nFound {len(horiz_cands)} horizontal-split candidates, {len(unclass_cands)} unclassified-link candidates, {len(general_cands)} high-score non-dup candidates.")

print("\n=== TOP 15 HORIZONTAL-COMPLEMENTARY CANDIDATES (Left-intact + Right-intact!) ===")
for c in horiz_cands[:15]:
    print(f"  {c['a']:13s} + {c['b']:13s} | sc={c['total']:5.2f} (ng={c['ng_score']:4.1f}, wd={c['wd_score']:4.1f}) | {c['script'][:2]} | L={c['lines_a']}/{c['lines_b']} | dup={c['dup_ratio']} | words={c['shared_words'][:4]} | gA={c['genre_a'][:22]} | gB={c['genre_b'][:22]}")

print("\n=== TOP 15 UNCLASSIFIED-FRAGMENT CANDIDATES ===")
for c in unclass_cands[:15]:
    print(f"  {c['a']:13s} + {c['b']:13s} | sc={c['total']:5.2f} (ng={c['ng_score']:4.1f}, wd={c['wd_score']:4.1f}) | {c['script'][:2]} | L={c['lines_a']}/{c['lines_b']} | dup={c['dup_ratio']} | words={c['shared_words'][:4]} | gA={c['genre_a'][:22]} | gB={c['genre_b'][:22]}")

with open(f'{OUT_DIR}/text_candidates.json', 'w') as f:
    json.dump({
        'horiz_cands': horiz_cands[:200],
        'unclass_cands': unclass_cands[:200],
        'general_cands': general_cands[:200],
    }, f, indent=2)
print(f"\nSaved candidates to {OUT_DIR}/text_candidates.json")
