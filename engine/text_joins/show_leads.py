"""
Turn the join shortlist into a short list a person can read: results/text_joins/leads.json and docs/TEXT_LEADS.md.

Keeps pairs whose broken lines run on in at least three different lines and whose texts do not repeat each other,
then checks each against eBL's current joins and notes. Pairs eBL already joins or mentions are listed apart: they
were not used to train the re-ranker, so they show how often the list is right.
Run rank_joins.py first.   --offline uses only records already saved.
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


def words(ln):
    """One line as readable text. A sign broken through is marked with °."""
    out, prev = '', None
    for sign, state, word in ln['signs']:
        out += ('' if prev is None else '-' if word == prev else ' ') + sign + ('°' if state == 'part' else '')
        prev = word
    return out


def side_by_side(left, right, width=44):
    """Both pieces with their lines paired at the offset that scores best. Only lines preserved on at least one piece."""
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
    for k in range(max(0, -d), min(len(sa), len(sb) - d)):
        x, y = sa[k], sb[k + d]
        a, b = words(x) + (' […' if x['right'] else ' ‖'), ('…] ' if y['left'] else '‖ ') + words(y)
        rows.append((a if len(a) <= width else '…' + a[-width + 1:]).rjust(width) + ' | ' + (b if len(b) <= width else b[:width - 1] + '…'))
    return rows


def load_segments():
    import rank_joins as R
    from jigsaw_paths import WORK_DIR
    C = json.load(open(os.path.join(WORK_DIR, 'broken_lines_candidates.json')))
    B.build(B.load_corpus(), exclude=set(C['group']))
    R.S['seg_of'] = {}
    for k, f in enumerate(B.G['owner']):
        R.S['seg_of'].setdefault(str(f), []).append(k)
    return R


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
         '`°` marks a sign cut by the break, `[…` a broken edge, `‖` a preserved end of line.', '']
    for key, title in (('unjoined', 'No link in eBL'), ('noted', 'Already mentioned in an eBL note'), ('joined', 'Already joined in eBL'), ('unknown', 'Not checked')):
        if not groups.get(key):
            continue
        L += [f'## {title}', '']
        for x in groups[key]:
            a = x['left']
            b = x['b'] if a == x['a'] else x['a']
            L += [f'### [{a}]({library_url(a)}) + [{b}]({library_url(b)})', '',
                  f"{int(x['evidence']['distinct_strong'])} different lines run on." + (f" {len(x['rivals'])} other fragment{'s fit' if len(x['rivals']) > 1 else ' fits'} nearly as well: {', '.join(x['rivals'][:5])}." if x['rivals'] else ''), '',
                  '```', *x['text'], '```', '']
    return '\n'.join(L).rstrip() + '\n'


def main():
    short = [x for x in json.load(open(os.path.join(OUT, 'join_shortlist.json'))) if wanted(x)]
    groups, _ = common.split_by_status(short, offline='--offline' in sys.argv)
    R = load_segments()
    R.S['ends'] = {f: R.ends(f) for f in {x[k] for x in short for k in ('a', 'b')}}
    for x in short:
        x['text'] = side_by_side(x['left'], x['b'] if x['left'] == x['a'] else x['a'])
    checked = time.strftime('%Y-%m-%d', time.gmtime())
    json.dump({'checked': checked, 'leads': short}, open(os.path.join(OUT, 'leads.json'), 'w'), ensure_ascii=False, indent=1)
    open(DOC, 'w').write(document(short, json.load(open(os.path.join(OUT, 'join_metrics.json'))), checked))
    print(len(short), 'leads ->', DOC)


if __name__ == '__main__':
    main()
