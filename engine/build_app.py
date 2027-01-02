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


def method(pairs):
    metrics, leads = load('results', 'text_joins', 'join_metrics.json'), load('results', 'text_joins', 'leads.json')['leads']
    best = metrics['models']['everything (the model)']
    found = {frozenset((x['a'], x['b'])) for x in leads}
    searched = [p for p in pairs if frozenset((p['a'], p['b'])) in found]
    count = [x['ebl_status'] for x in leads].count
    return {'fragments': metrics['n_fragments'], 'tested': best['fragments_tested'], 'first': best['fragments_with_partner_first'],
            'top10': best['fragments_with_partner_in_top10'], 'leads': len(leads), 'joined': count('joined'), 'open': count('unjoined'),
            'new': sum(p['group'] == 'new' for p in searched), 'other': len(pairs) - len(searched)}


def build():
    text = {(t['a'], t['b']): t for t in load('results', 'text_joins', 'app_pairs.json')}
    pictures = load('viewer', 'cutouts.json')
    pairs = [merge(p, text[p['a'], p['b']], pictures) for p in load('seed', 'joins.json')['pairs']]
    pairs.sort(key=lambda p: GROUPS.index(p['group']))
    data = json.dumps({'pairs': pairs, 'method': method(pairs)}, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
    with open(os.path.join(ROOT, 'engine', 'app_template.html'), encoding='utf-8') as f:
        return f.read().replace('/*DATA*/', data)


if __name__ == '__main__':
    page = build()
    with open(OUT, 'w', encoding='utf-8') as f:
        f.write(page)
    print(OUT, f'{len(page) / 1e6:.1f} MB')
