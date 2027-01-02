"""Parse eBL transliteration into signs with their state of preservation, line by line."""
import re

LINE = re.compile(r"^([0-9a-zA-Z'′+\-.]*\d[0-9a-zA-Z'′+\-]*)\.\s+(.*)$")
MARKS = re.compile(r'%\w+|\(\$_+\$\)|\$_+\$|@\w+(?:\{[^}]*\})?|<<[^>]*>>')
DROP = str.maketrans('', '', '#?!*°<>()⸢⸣\\')
SPLIT = ' -.{}+:/|×'


def parse_line(text):
    """-> [(sign, state, word)] with state 'full' | 'part' (the break runs through it) | 'lost'; '...' and x are lost."""
    text = MARKS.sub(' ', text)
    text = re.sub(r'@[a-z0-9]+', '', text)
    out, cur, word, depth, seen = [], '', 0, 0, set()

    def flush():
        nonlocal cur
        s = cur.translate(DROP)
        if s and s not in ('&', ',', ';'):
            state = 'part' if len(seen) == 2 else ('lost' if seen == {1} else 'full')
            if s in ('...', '…') or re.fullmatch(r'[xX]+|[oO]', s):
                state = 'gap' if state == 'lost' or '.' in s or '…' in s else 'x'
            out.append((s, state, word))
        cur = ''
        seen.clear()

    text = text.replace('...', '…')
    for ch in text:
        if ch == '[':
            depth = 1
        elif ch == ']':
            depth = 0
        elif ch in SPLIT:
            flush()
            if ch == ' ':
                word += 1
        else:
            cur += ch
            if ch not in '#?!*°<>()⸢⸣':
                seen.add(depth)
    flush()
    return out


def parse_atf(atf):
    """-> list of lines: dict(signs, left, right, rule) ; left/right = is the line broken on that side; rule = ruling follows."""
    lines = []
    for raw in (atf or '').splitlines():
        raw = raw.strip()
        if raw.startswith('@') and lines:
            lines.append(None)                       # new face or column: line positions do not carry over
        if raw.startswith('$') and 'ruling' in raw and lines and lines[-1]:
            lines[-1]['rule'] = True
        m = LINE.match(raw)
        if not m:
            continue
        s = parse_line(m.group(2))
        ok = [i for i, t in enumerate(s) if t[1] in ('full', 'part', 'x')]
        if not ok:
            lines.append({'signs': [], 'left': True, 'right': True, 'rule': False, 'lemma': s})
            continue
        i, j = ok[0], ok[-1]
        lines.append({'signs': s[i:j + 1], 'left': i > 0 or s[i][1] == 'part', 'right': j < len(s) - 1 or s[j][1] == 'part',
                      'rule': False, 'lemma': s,
                      'cut_left': (i > 0 and s[i - 1][2] == s[i][2]) or s[i][1] == 'part',
                      'cut_right': (j < len(s) - 1 and s[j + 1][2] == s[j][2]) or s[j][1] == 'part'})
    while lines and lines[-1] is None:
        lines.pop()
    return lines
