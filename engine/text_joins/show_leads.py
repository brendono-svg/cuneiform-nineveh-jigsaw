"""
Turn the join shortlist into a short list a person can read: results/text_joins/leads.json and docs/TEXT_LEADS.md.

Keeps pairs whose broken lines run on in at least three different lines and whose texts do not repeat each other,
then checks each against eBL's current joins and notes. Pairs eBL already joins or mentions are listed apart: they
were not used to train the re-ranker, so they show how often the list is right.
Run rank_joins.py first.   --offline uses only records already saved.
--photos also saves photographs of the strongest pairs without a link in eBL, and of the known joins shown for
comparison, to viewer/lead_media.json.
"""
import json
import os
import sys
import time

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')]
import broken_lines as B  # noqa: E402
import common  # noqa: E402
from ebl_client import library_url  # noqa: E402
from jigsaw_paths import REPO_ROOT, RESULTS_DIR  # noqa: E402

OUT = os.path.join(RESULTS_DIR, 'text_joins')
DOC = os.path.join(REPO_ROOT, 'docs', 'TEXT_LEADS.md')


def wanted(x):
    e = x['evidence']
    return bool(x['left']) and e['distinct_strong'] >= 3 and e['overlap'] < 2


def spell(signs):
    """Signs as readable text. A sign broken through is marked with °."""
    out, prev = '', None
    for sign, state, word in signs:
        out += ('' if prev is None else '-' if word == prev else ' ') + sign + ('°' if state == 'part' else '')
        prev = word
    return out


def lost_signs(ln, side):
    lem, kept = ln.get('lemma') or [], [i for i, t in enumerate(ln.get('lemma') or []) if t[1] in ('full', 'part', 'x')]
    return [t for t in (lem[kept[-1] + 1:] if side == 'right' else lem[:kept[0]]) if t[1] == 'lost'] if kept else []


def restored(ln, side):
    """What an eBL editor supplied in the break on that side. It is a guess from context, not preserved text."""
    return spell(lost_signs(ln, side))


def editor_predicted(left, right):
    """True if the editor of one piece restored, next to the break, two or more signs that the other piece really has."""
    a, b = [t[0] for t in lost_signs(left, 'right')], [t[0] for t in right['signs']]
    c, d = [t[0] for t in left['signs']], [t[0] for t in lost_signs(right, 'left')]
    if left['signs'][-1][1] == 'part' == right['signs'][0][1] and c[-1] == b[0]:      # the break runs through one sign: compare around it
        a, d = [c[-1]] + a, d + [b[0]]
    return (len(a) > 1 and len(b) > 1 and a[:2] == b[:2]) or (len(c) > 1 and len(d) > 1 and c[-2:] == d[-2:])


class Parallels:
    """Finds a third tablet that preserves a passage from before the break to after it."""
    MAX_GAP = 12

    def __init__(self, docs, group):
        self.docs, self.group, self.at = docs, group, {}
        for f, lines in docs.items():
            for k, ln in enumerate(lines):
                for i, (x, y) in enumerate(zip(ln['signs'], ln['signs'][1:]) if ln else ()):
                    if 'x' not in (x[1], y[1]):
                        self.at.setdefault((x[0], y[0]), []).append((f, k, i))

    def bridge(self, left, right, avoid):
        """-> (museum numbers, text in the gap) or None. Needs the last two signs of the left line, then the first two of the right."""
        a, b = ([t for t in left['signs']][-2:], right['signs'][:2])
        if len(a) < 2 or len(b) < 2 or any(t[1] == 'x' for t in a + b):
            return None
        shared = a[1][0] == b[0][0] and a[1][1] == b[0][1] == 'part'       # the break runs through this sign
        key_a, key_b = (a[0][0], a[1][0]), (b[0][0], b[1][0])
        skip = {self.group.get(f, f) for f in avoid}
        found = {}
        for f, k, i in self.at.get(key_a, ()):
            if self.group.get(f, f) in skip:
                continue
            signs = self.docs[f][k]['signs']
            for j in ([i + 1] if shared else range(i + 2, min(i + 3 + self.MAX_GAP, len(signs) - 1))):
                if j + 1 < len(signs) and (signs[j][0], signs[j + 1][0]) == key_b:
                    gap = [] if shared else signs[i + 2:j]
                    if all(t[1] != 'x' for t in gap):
                        found.setdefault(spell([(t[0], 'full', t[2]) for t in gap]), set()).add(f)
                    break
        if not found:
            return None
        text = max(found, key=lambda t: (len(found[t]), -len(t)))
        return sorted(found[text]), text


def read_across(left, right, parallels=None):
    """Both pieces with their lines paired at the offset that scores best."""
    import rank_joins as R
    full, best = R.S['ends'], None
    for i, sa in enumerate(full[left]):
        for j, sb in enumerate(full[right]):
            R.S['ends'] = {left: [sa], right: [sb]}
            e = R.align(left, right)
            if e and (best is None or e[0] > best[0]):
                best = (e[0], i, j, e[-1])
    R.S['ends'] = full
    if not best:
        return []
    _, i, j, d = best
    sa, sb = B.G['segs'][R.S['seg_of'][left][i]], B.G['segs'][R.S['seg_of'][right][j]]
    rows = []
    for k in range(min(0, -d), max(len(sa), len(sb) - d)):
        x, y = (sa[k] if 0 <= k < len(sa) else None), (sb[k + d] if 0 <= k + d < len(sb) else None)
        row = {'l': spell(x['signs']) if x else '', 'r': spell(y['signs']) if y else '',
               'l_open': bool(x and x['right']), 'r_open': bool(y and y['left']),
               'l_restored': restored(x, 'right') if x else '', 'r_restored': restored(y, 'left') if y else ''}
        if x and y and x['signs'] and y['signs'] and x['right'] and y['left']:
            p, q = x['signs'][-1], y['signs'][0]
            row['split'] = p[0] == q[0] and p[1] == q[1] == 'part'
            row['predicted'] = editor_predicted(x, y)
            hit = parallels and parallels.bridge(x, y, (left, right))
            if hit:
                row['parallel'] = {'ids': hit[0][:5], 'n': len(hit[0]), 'gap': hit[1]}
        rows.append({a: v for a, v in row.items() if v not in ('', False)})
    return rows


def plain(rows, width=44):
    """The same rows as monospaced text, for the lines preserved on both pieces."""
    out = []
    for r in rows:
        if r.get('l') and r.get('r'):
            a, b = r['l'] + (' […' if r.get('l_open') else ' ‖'), ('…] ' if r.get('r_open') else '‖ ') + r['r']
            out.append((a if len(a) <= width else '…' + a[-width + 1:]).rjust(width) + ' | ' + (b if len(b) <= width else b[:width - 1] + '…'))
            if r.get('parallel'):
                p = r['parallel']
                out.append(' ' * width + ' ^ ' + (f"{p['gap']}" if p['gap'] else 'nothing missing') + f" ({p['ids'][0]}" + (f" and {p['n'] - 1} more" if p['n'] > 1 else '') + ')')
    return out


def load_segments():
    import rank_joins as R
    from jigsaw_paths import WORK_DIR
    C = json.load(open(os.path.join(WORK_DIR, 'broken_lines_candidates.json')))
    docs = B.load_corpus()
    B.build(docs, exclude=set(C['group']))
    R.S['seg_of'] = {}
    for k, f in enumerate(B.G['owner']):
        R.S['seg_of'].setdefault(str(f), []).append(k)
    return R, C, Parallels(docs, C['group'])


def known_examples(R, C, n=6):
    """Real joins that run on in several different lines, one per tablet, so a reader can see what a true match looks like."""
    pairs = [tuple(sorted(p)) for p in C['pairs']]
    R.S['ends'] = {f: R.ends(f) for p in pairs for f in p if f in R.S['seg_of']}
    found = []
    for a, b in pairs:
        if a not in R.S['ends'] or b not in R.S['ends']:
            continue
        for l, r in ((a, b), (b, a)):
            e = R.align(l, r)
            if e:
                ev = dict(zip(R.LINE_F, e[:1] + (None,) + e[1:]))
                found.append({'a': a, 'b': b, 'left': l, 'rivals': [], 'ebl_status': 'joined',
                              'evidence': {'distinct_strong': ev['distinct_strong'], 'overlap': ev['overlap'], 'distinct': ev['distinct']}})
    found = sorted((x for x in found if wanted(x)), key=lambda x: (-x['evidence']['distinct_strong'], -x['evidence']['distinct'], x['a']))
    out, seen = [], set()
    for x in found:
        g = C['group'][x['a']]
        if g not in seen:
            seen.add(g)
            out.append(x)
    return out[:n]


def document(leads, metrics, checked):
    std, groups = metrics['lead_standard'], {}
    for x in leads:
        groups.setdefault(x['ebl_status'], []).append(x)
    n = {k: len(groups.get(k, [])) for k in ('unjoined', 'noted', 'joined', 'unknown')}
    L = ['# Leads from broken lines', '',
         'Made by `engine/text_joins/show_leads.py`. Do not edit by hand.', '',
         'Each pair below has at least three different lines that seem to run from one piece to the other. Nobody has checked them against the tablets or their photographs.', '',
         f"**Expect most to be wrong.** Among fragments whose joins are known, {std['known_tablets_real']} of the {std['known_tablets_pairs']} pairs that met the same standard were real joins. "
         'Some of the rest may be undiscovered joins, but most will be two copies of the same text, or stock phrases.', '',
         f"Of {len(leads)} pairs, eBL already joins {n['joined']} and mentions {n['noted']} in its notes; {n['unjoined']} have no link there"
         + (f", and {n['unknown']} could not be checked" if n['unknown'] else '') + f'. Checked {checked}.', '',
         '`°` marks a sign cut by the break, `[…` a broken edge, `‖` a preserved end of line. '
         'A line starting `^` gives the words between the two pieces as another tablet preserves them, with that tablet’s number. The viewer shows the same pairs under "Joined text".', '']
    if n['joined']:
        L[6:6] = [f"**A blind check:** {n['joined']} of these pairs are joins eBL already lists, and the program was not told about them. The other leads have not been confirmed.", '']
    for key, title in (('unjoined', 'No link in eBL'), ('noted', 'Already mentioned in an eBL note'), ('joined', 'Already joined in eBL'), ('unknown', 'Not checked')):
        if not groups.get(key):
            continue
        L += [f'## {title}', '']
        for x in groups[key]:
            a = x['left']
            b = x['b'] if a == x['a'] else x['a']
            L += [f'### [{a}]({library_url(a)}) + [{b}]({library_url(b)})', '',
                  f"{int(x['evidence']['distinct_strong'])} different lines run on." + (f" {len(x['rivals'])} other fragment{'s fit' if len(x['rivals']) > 1 else ' fits'} nearly as well: {', '.join(x['rivals'][:5])}." if x['rivals'] else ''), '',
                  *[f'> eBL note on {f}: ' + ' / '.join(t.split('\n')) + '\n' for f, t in (x.get('notes') or {}).items()],
                  '```', *plain(x['rows']), '```', '']
    return '\n'.join(L).rstrip() + '\n'


def save_photos(leads, n=12, size=640):
    """Small copies for the viewer. A missing photo is left out, and the viewer says so."""
    import base64
    import sqlite3
    import cv2
    import ebl_client
    from jigsaw_paths import DATA_DIR, VIEWER_DIR
    cdli = dict(sqlite3.connect(os.path.join(DATA_DIR, 'kuyunjik.sqlite')).execute('SELECT id, cdli FROM fragments'))
    chosen = [x for x in leads if x['ebl_status'] == 'unjoined'][:n] + [x for x in leads if 'score' not in x]
    out = {}
    for f in dict.fromkeys(x[k] for x in chosen for k in ('a', 'b')):
        path = common.img_path_for(f, cdli.get(f) or '')
        err = ebl_client.fetch_photo(f, path)
        im = None if err else cv2.imread(path)
        if im is None:
            print('no photo', f, err)
            continue
        k = size / max(im.shape[:2])
        im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im
        out[f] = 'data:image/jpeg;base64,' + base64.b64encode(cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 72])[1]).decode()
    json.dump(out, open(os.path.join(VIEWER_DIR, 'lead_media.json'), 'w'), indent=0)
    print(len(out), 'photos saved')


def main():
    short = [x for x in json.load(open(os.path.join(OUT, 'join_shortlist.json'))) if wanted(x)]
    _, records = common.split_by_status(short, offline='--offline' in sys.argv)
    for x in short:
        if x['ebl_status'] in ('noted', 'joined'):       # an eBL note can also say that two pieces do NOT join, so show its words
            x['notes'] = {x[k]: records[x[k]]['notes'].strip() for k in ('a', 'b') if (records.get(x[k]) or {}).get('notes')}
    R, C, parallels = load_segments()
    examples = known_examples(R, C)
    R.S['ends'] = {f: R.ends(f) for f in {x[k] for x in short + examples for k in ('a', 'b')}}
    for x in short + examples:
        x['rows'] = read_across(x['left'], x['b'] if x['left'] == x['a'] else x['a'], parallels)
    checked = time.strftime('%Y-%m-%d', time.gmtime())
    json.dump({'checked': checked, 'leads': short, 'known_joins': examples}, open(os.path.join(OUT, 'leads.json'), 'w'), ensure_ascii=False, indent=1)
    open(DOC, 'w').write(document(short, json.load(open(os.path.join(OUT, 'join_metrics.json'))), checked))
    print(len(short), 'leads ->', DOC)
    if '--photos' in sys.argv:
        save_photos(short + examples)


if __name__ == '__main__':
    main()
