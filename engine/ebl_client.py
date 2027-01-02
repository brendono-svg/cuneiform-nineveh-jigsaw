"""
Single, polite, honest client for the eBL API. Every script that talks to eBL goes through here.

Rules this module enforces (each one fixes a bug in the v5-v9 scripts):
  * A failed lookup is never the same thing as "no joins". Failures have ok=False, joins=None,
    are never written to a cache, and make `join_status` return 'unknown'.
  * Museum numbers are queried without the display suffix '+' (K.3912+ is a 404; K.3912 is not).
  * Requests are spaced by MIN_INTERVAL seconds, the Crawl-delay in eBL's robots.txt.
"""
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

API = 'https://www.ebl.lmu.de/api/fragments/'
MIN_INTERVAL = float(os.environ.get('JIGSAW_EBL_DELAY', '10'))
UA = {'User-Agent': 'research-cache/1.0'}

CDLI_INTERVAL = float(os.environ.get('JIGSAW_CDLI_DELAY', '60'))     # Crawl-delay in CDLI's robots.txt

_lock = threading.Lock()
_next = {}                # host -> earliest time of the next request


def bare(fid):
    """Database / API form of a museum number: 'K.3912+' -> 'K.3912'."""
    return (fid or '').strip().rstrip('+')


def library_url(fid):
    return 'https://www.ebl.lmu.de/library/' + urllib.parse.quote(bare(fid), safe='')


def _wait(host, interval):
    with _lock:
        now = time.time()
        at = max(now, _next.get(host, 0.0))
        _next[host] = at + interval
    time.sleep(at - now)


def _get(url, timeout=60, tries=3, interval=MIN_INTERVAL):
    err, host = None, urllib.parse.urlsplit(url).netloc
    for k in range(tries):
        _wait(host, interval)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read(), None
        except urllib.error.HTTPError as e:
            err = f'HTTP {e.code}'
            if e.code in (400, 401, 403, 404):
                break
        except Exception as e:  # network errors are retried, then reported
            err = str(e)
        time.sleep(2 ** k)
    return None, err


def _mn(item):
    mn = item.get('museumNumber') if isinstance(item, dict) else item
    if isinstance(mn, dict):
        s = f"{mn.get('prefix', '')}.{mn.get('number', '')}"
        return s + (f".{mn['suffix']}" if mn.get('suffix') else '')
    return mn if isinstance(mn, str) else ''


def parse_join_groups(joins):
    """eBL `joins` -> [[direct group], [indirectly joined group], ...] of museum numbers.
    A flat list of strings (old seed caches) is returned as one group."""
    if not joins:
        return []
    if all(isinstance(x, str) for x in joins):
        return [list(joins)]
    return [[_mn(i) for i in grp] for grp in joins]


def _text(v):
    return (v.get('text') or '') if isinstance(v, dict) else (v or '')


def parse_record(obj):
    return {
        'ok': True,
        'joins': parse_join_groups(obj.get('joins')),
        'notes': _text(obj.get('notes')).strip(),
        'introduction': _text(obj.get('introduction')).strip(),
        'genres': [' > '.join(g.get('category', [])) for g in (obj.get('genres') or [])],
        'atf': obj.get('atf') or '',
        'checked_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }


def fetch_record(fid):
    data, err = _get(API + urllib.parse.quote(bare(fid)))
    if data is None:
        return {'ok': False, 'joins': None, 'err': err}
    return parse_record(json.loads(data.decode('utf-8')))


def is_usable(rec):
    """False for failed lookups, including those stored by old scripts as joins=[] + ok=False."""
    return bool(rec) and rec.get('ok') is not False and not rec.get('err') and rec.get('joins') is not None


def fetch_many(fids, cache):
    """Fill `cache` in place with successful lookups only. Returns {fid: error} for failures."""
    failed = {}
    for f in sorted({bare(x) for x in fids}):
        if is_usable(cache.get(f)):
            continue
        rec = fetch_record(f)
        if rec['ok']:
            cache[f] = rec
        else:
            cache.pop(f, None)
            failed[f] = rec['err']
    return failed


def joined_ids(rec):
    return {bare(x) for g in parse_join_groups((rec or {}).get('joins')) for x in g if x}


def is_multi_piece(fid, rec=None):
    """True if the museum photo/caliper of `fid` may belong to a multi-piece join."""
    return (fid or '').endswith('+') or len(joined_ids(rec)) > 1


def _num_re(fid):
    return re.compile(r'(?<![\w.,-])' + re.escape(bare(fid)) + r'(?![\w])')


def join_status(a, b, rec_a, rec_b):
    """
    'joined'   eBL lists them together (direct or indirect)
    'noted'    not joined, but an eBL note on one names the other: prior scholarship, credit it
    'unjoined' both lookups succeeded, no join and no mention
    'unknown'  at least one lookup failed or is missing. Never report this as unjoined.
    """
    a, b = bare(a), bare(b)
    if (is_usable(rec_a) and b in joined_ids(rec_a)) or (is_usable(rec_b) and a in joined_ids(rec_b)):
        return 'joined'
    for me, other in ((rec_a, b), (rec_b, a)):
        if is_usable(me) and _num_re(other).search((me.get('notes') or '') + '\n' + (me.get('introduction') or '')):
            return 'noted'
    if not (is_usable(rec_a) and is_usable(rec_b)):
        return 'unknown'
    return 'unjoined'


def _save_photo(url, out_path, interval):
    if os.path.exists(out_path) and os.path.getsize(out_path) > 4000:
        return None
    data, err = _get(url, timeout=120, interval=interval)
    if data is None:
        return err
    if len(data) < 4000 or data[:2] != b'\xff\xd8':
        return 'not a JPEG'
    tmp = out_path + '.part'
    with open(tmp, 'wb') as f:
        f.write(data)
    os.replace(tmp, out_path)
    return None


def fetch_photo(fid, out_path):
    """Save the eBL photo. Returns None on success, else the error."""
    return _save_photo(API + urllib.parse.quote(bare(fid)) + '/photo', out_path, MIN_INTERVAL)


def fetch_cdli_photo(pnum, out_path):
    """Save the CDLI photo (only needed for tablets outside eBL). Returns None on success, else the error."""
    return _save_photo(f'https://cdli.earth/dl/photo/{pnum}.jpg', out_path, CDLI_INTERVAL)
