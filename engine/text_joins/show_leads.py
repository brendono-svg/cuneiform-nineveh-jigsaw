"""
Turn the join shortlist into a short list a person can read: results/text_joins/leads.json and docs/TEXT_LEADS.md.

Keeps pairs that meet checks.RULE, then checks each against eBL's current joins and notes. Pairs eBL already joins or mentions are listed apart: they
were not used to train the re-ranker, so they show how often the list is right.
Run rank_joins.py first.   --offline uses only records already saved.
Verdicts from reading the pairs by hand are kept in seed/reviewed_leads.json; pairs that passed are in seed/joins.json.
"""
import json
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')]
import broken_lines as B  # noqa: E402
import checks  # noqa: E402
import common  # noqa: E402
from ebl_client import library_url  # noqa: E402
from jigsaw_paths import REPO_ROOT, RESULTS_DIR  # noqa: E402

OUT = os.path.join(RESULTS_DIR, 'text_joins')
DOC = os.path.join(REPO_ROOT, 'docs', 'TEXT_LEADS.md')


def wanted(x):
    e = x['evidence']
    return bool(x['left']) and bool(checks.worth_reading(e)) and checks.problem(x['a'], x['b']) is None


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


def read_across(left, right, parallels=None, shift=None):
    """Both pieces with their lines paired at the offset that scores best, or at `shift` (right line number minus left) if given."""
    import rank_joins as R
    full, best = R.S['ends'], None if shift is None else (0, 0, 0, shift)
    for i, sa in enumerate(full[left] if best is None else ()):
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


def verdicts():
    """What reading each pair by hand concluded, by pair."""
    seed = os.path.join(REPO_ROOT, 'seed')
    out = {frozenset(k.split(' + ')): v for k, v in json.load(open(os.path.join(seed, 'reviewed_leads.json'))).items()}
    for p in json.load(open(os.path.join(seed, 'joins.json')))['pairs']:
        out[frozenset((p['a'], p['b']))] = 'In the app.'
    return out


def evidence(e):
    n, side, gap = int(e['distinct_strong']), int(e.get('p_side', 0)), e.get('p_stack_gap', 99)
    out = [f"{n} different line{'s run' if n != 1 else ' runs'} on."]
    if e.get('p_overlap') == 0 and e['p_sure'] >= 15:
        if side >= 2:
            out.append(f'In a better preserved copy, {side} lines place them side by side.')
        elif gap < 99:
            out.append('In a better preserved copy, one sits just above the other.')
    return ' '.join(out)


def document(leads, metrics, checked, reviewed=None):
    reviewed = reviewed or {}
    std, groups = metrics['lead_standard'], {}
    for x in leads:
        groups.setdefault(x['ebl_status'], []).append(x)
    n = {k: len(groups.get(k, [])) for k in ('unjoined', 'noted', 'joined', 'unknown')}
    L = ['# Leads from the text search', '',
         'Made by `engine/text_joins/show_leads.py`. Do not edit by hand.', '',
         'Each pair below either has three different lines that seem to run from one piece to the other, or both pieces can be placed next to each other in a better preserved copy of the text. Nobody has checked them against the tablets. Leads from earlier runs are kept. Where a pair was reviewed by hand, the verdict is given.', '',
         f"**Expect most to be wrong.** Among fragments whose joins are known, {std['known_tablets_real']} of the {std['known_tablets_pairs']} pairs that met the same standard were real joins. "
         'Some of the rest may be undiscovered joins, but most will be two copies of the same text, or stock phrases.', '',
         f"Of {len(leads)} pairs, eBL already joins {n['joined']} and mentions {n['noted']} in its notes; {n['unjoined']} have no link there"
         + (f", and {n['unknown']} could not be checked" if n['unknown'] else '') + f'. Checked {checked}.', '',
         '`°` marks a sign cut by the break, `[…` a broken edge, `‖` a preserved end of line. '
         'A line starting `^` gives the words between the two pieces as another tablet preserves them, with that tablet’s number.', '']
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
                  x['why'] + (f" {len(x['rivals'])} other fragment{'s fit' if len(x['rivals']) > 1 else ' fits'} nearly as well: {', '.join(x['rivals'][:5])}." if x['rivals'] else ''), '',
                  *([f"**Review:** {reviewed[frozenset((a, b))]}", ''] if frozenset((a, b)) in reviewed else []),
                  *[f'> eBL note on {f}: ' + ' / '.join(t.split('\n')) + '\n' for f, t in (x.get('notes') or {}).items()],
                  '```', *plain(x['rows']), '```', '']
    return '\n'.join(L).rstrip() + '\n'


def main():
    short = [x for x in json.load(open(os.path.join(OUT, 'join_shortlist.json'))) if wanted(x)]
    # a small change in the ranking can push a good lead just under the cut, so leads from earlier runs are kept
    path = os.path.join(OUT, 'leads.json')
    have = {frozenset((x['a'], x['b'])) for x in short}
    earlier = json.load(open(path))['leads'] if os.path.exists(path) else []
    short += [x for x in earlier if frozenset((x['a'], x['b'])) not in have and checks.problem(x['a'], x['b']) is None]
    _, records = common.split_by_status(short, offline='--offline' in sys.argv)
    for x in short:
        if x['ebl_status'] in ('noted', 'joined'):       # an eBL note can also say that two pieces do NOT join, so show its words
            x['notes'] = {x[k]: records[x[k]]['notes'].strip() for k in ('a', 'b') if (records.get(x[k]) or {}).get('notes')}
    R, C, parallels = load_segments()
    R.S['ends'] = {f: R.ends(f) for f in {x[k] for x in short for k in ('a', 'b')}}
    for x in short:
        x['rows'] = read_across(x['left'], x['b'] if x['left'] == x['a'] else x['a'], parallels)
        x['why'] = evidence(x['evidence'])
    checked = min((records[x[k]].get('checked_at') or 'date unknown')[:10] for x in short for k in 'ab' if records.get(x[k]))
    json.dump({'checked': checked, 'leads': short}, open(path, 'w'), ensure_ascii=False, indent=1)
    metrics = json.load(open(os.path.join(OUT, 'join_metrics.json')))
    open(DOC, 'w').write(document(short, metrics, checked, verdicts()))
    print(len(short), 'leads ->', DOC)


if __name__ == '__main__':
    main()
