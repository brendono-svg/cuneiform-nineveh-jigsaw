"""Build the app, one self-contained page, from the committed data: python engine/build_app.py"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'viewer', 'index.html')
GROUPS = ('new', 'proposed', 'possible', 'known')


def load(*parts):
    with open(os.path.join(ROOT, *parts), encoding='utf-8') as f:
        return json.load(f)


def check(p):
    """Refuse to publish a pair whose group contradicts eBL, or that leaves out an earlier scholar."""
    who = f"{p['a']} + {p['b']}"
    allowed = {'new': ('unjoined',), 'proposed': ('noted',), 'possible': ('unjoined', 'noted'), 'known': ('joined',)}[p['group']]
    if p['status'] not in allowed:
        raise ValueError(f"{who} is listed as {p['group']} but eBL says {p['status']}")
    if (p['group'] in ('proposed', 'known') or p['status'] == 'noted') and not p['credit']:
        raise ValueError(f'{who}: say who proposed it')
    if p['group'] != 'known' and not p['doubts']:
        raise ValueError(f'{who}: say what could prove it wrong')


def merge(pair, text, pictures):
    p = {**pair, **text}
    for words, english in p['english']:
        rows = [r for r in p['rows'] if words in r.get('l', '') or words in r.get('r', '')]
        if len(rows) != 1:
            raise ValueError(f"{p['a']} + {p['b']}: {len(rows)} lines contain {words!r}")
        rows[0]['english'] = english
    for words, note in p.get('row_notes', ()):
        next(r for r in p['rows'] if words in r.get('l', ''))['note'] = note
    p['pictures'] = [pictures[f'{f}/{v}'] for f, v in zip((p['a'], p['b']), p['place']['views'])]
    check(p)
    return p


def other_leads(leads, pairs, reviewed):
    """Every lead that is not in the app as a pair: still open, turned down with a reason, or already joined in eBL."""
    shown, known = {frozenset((p['a'], p['b'])) for p in pairs}, {frozenset((x['a'], x['b'])) for x in leads}
    reasons = {frozenset(k.split(' + ')): v for k, v in reviewed.items()}
    if reasons.keys() - known or reasons.keys() & shown:
        raise ValueError(f'reviewed pairs that are not leads, or are also in the app: {[sorted(k) for k in reasons.keys() - known | reasons.keys() & shown]}')
    out = []
    for x in leads:
        k = frozenset((x['a'], x['b']))
        if k in shown:
            continue
        kind = 'joined' if x['ebl_status'] == 'joined' else 'down' if k in reasons and not reasons[k].startswith('Undecided') else 'open'
        out.append({'a': x['a'], 'b': x['b'], 'left': x['left'], 'claim': 'touching', 'kind': kind, 'status': x['ebl_status'], 'why': x['why'],
                    'reason': reasons.get(k, ''), 'rivals': x['rivals'], 'notes': x.get('notes') or {}, 'rows': x['rows']})
    return out


def method(pairs, leads):
    metrics = load('results', 'text_joins', 'join_metrics.json')
    neural = load('results', 'text_joins', 'neural_test.json')['models']
    edge = load('results', 'geometry_calibration.json')
    std = metrics['lead_standard']
    best = metrics['models']['everything (the model)']
    found = {frozenset((x['a'], x['b'])) for x in leads}
    searched = [p for p in pairs if frozenset((p['a'], p['b'])) in found]
    count = [x['ebl_status'] for x in leads].count
    return {'fragments': metrics['n_fragments'], 'tested': best['fragments_tested'], 'first': best['fragments_with_partner_first'],
            'top10': best['fragments_with_partner_in_top10'], 'top100': best['correct_in_top']['100'],
            'standard_real': std['known_tablets_real'], 'standard_pairs': std['known_tablets_pairs'],
            'dropped': sum(std['known_joins_wrongly_dropped'].values()), 'known': std['known_joins_checked'],
            'neural': [neural[k]['fragments_with_partner_in_top10'] for k in ('lines, text, third tablet', 'those + neural')],
            'edge_joins': edge['n_joins'], 'edge_others': edge['n_mismatched'],
            'leads': len(leads), 'joined': count('joined'), 'open': count('unjoined'),
            'new': sum(p['group'] == 'new' for p in searched), 'other': len(pairs) - len(searched)}


def build():
    text = {(t['a'], t['b']): t for t in load('results', 'text_joins', 'app_pairs.json')}
    pictures = load('viewer', 'cutouts.json')
    pairs = [merge(p, text[p['a'], p['b']], pictures) for p in load('seed', 'joins.json')['pairs']]
    pairs.sort(key=lambda p: GROUPS.index(p['group']))
    found = load('results', 'text_joins', 'leads.json')
    leads = other_leads(found['leads'], pairs, load('seed', 'reviewed_leads.json'))
    data = json.dumps({'pairs': pairs, 'leads': leads, 'checked': found['checked'], 'method': method(pairs, found['leads'])}, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
    with open(os.path.join(ROOT, 'engine', 'app_template.html'), encoding='utf-8') as f:
        return f.read().replace('/*DATA*/', data)


if __name__ == '__main__':
    page = build()
    with open(OUT, 'w', encoding='utf-8') as f:
        f.write(page)
    print(OUT, f'{len(page) / 1e6:.1f} MB')
