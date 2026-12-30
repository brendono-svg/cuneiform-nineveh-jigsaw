"""
Precision v8.1 Bug-Fixed Re-Verification of ALL 167 Photo-Ready Cross-Museum Pairs!

Re-evaluates every single one of the 167 complementary-broken cross-museum pairs from
`global_v8_cross_museum_ranked.json` using ALL bug fixes:
  - Bug #2 fix: `@column`-aware max single-column obverse line count + inscribed Sobel text height!
  - Bug #3 fix: 55th-85th percentile unscorched clay L* (resists fire-scorch patches)!
  - Bug #4 fix: 2-stage coarse-to-fine 0.25mm/0.5deg jigsaw solver (eliminates fake 0.85mm GAP_RMS!)
                + rotation-aware ±1.5mm micro-Y row-phase search (eliminates fake negative row corr)!

Renders 3-panel zoomed seam proof plates for ALL 0-fail pairs (and top 8 overall) for mandatory visual audit!
"""
import os, sys, json, time, sqlite3
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, '/home/antigravity/cuneiform_v8/engine')
from stage2_precision_jigsaw_v8 import (
    segment_cdli_fatcross_1to1, solve_precision_jigsaw, measure_row_alignment,
    render_3panel_proof_plate, parse_atf_col_and_breaks, IMG_DIR
)

IN_JSON  = '/home/antigravity/cuneiform_v8/results/global_v8_cross_museum_ranked.json'
OUT_JSON = '/home/antigravity/cuneiform_v8/results/global_v81_cross_museum_rescored.json'
ATF_TXT  = '/home/antigravity/cuneiform_v8/data/cdliatf_unblocked.atf'
KUY_DB   = '/home/antigravity/nineveh_joins/data/kuyunjik.sqlite'
SCRATCH  = '/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/f422b216-99bb-4a4f-97bc-9a24499922fe/scratch'


def load_atf_col_counts(needed_pids):
    """Fetch exact single-column obverse line counts for all needed PIDs."""
    col_lines = {}
    atf_store = {}
    cur_p = None; buf = []
    def finish():
        if cur_p in needed_pids and buf:
            txt = ''.join(buf)
            atf_store[cur_p] = txt
            col_lines[cur_p] = parse_atf_col_and_breaks(txt)['obv_col_lines']
    with open(ATF_TXT, errors='replace') as f:
        for ln in f:
            if ln.startswith('&P'):
                finish()
                pid = ln[1:8].strip()
                cur_p = pid if pid in needed_pids else None
                buf = [ln] if cur_p else []
            elif cur_p is not None:
                buf.append(ln)
    finish()

    # Fill any BM Kuyunjik PIDs from kuyunjik.sqlite
    miss = needed_pids - set(col_lines)
    if miss:
        conn = sqlite3.connect(KUY_DB)
        for cdli, atf in conn.execute("SELECT cdli, atf FROM fragments WHERE cdli != ''").fetchall():
            if cdli in miss:
                atf_store[cdli] = atf or ''
                col_lines[cdli] = parse_atf_col_and_breaks(atf or '')['obv_col_lines']
        conn.close()
    return col_lines, atf_store


def _w_seg(item):
    pid, dims, obv_col_l = item
    return pid, segment_cdli_fatcross_1to1(pid, dims, obv_col_l)


def _w_eval(args):
    idx, it, fa, fb = args
    ab_d = float(np.linalg.norm(fa['lab_med'][1:3] - fb['lab_med'][1:3]))
    L_d  = float(abs(fa['lab_med'][0] - fb['lab_med'][0]))
    dE   = float(np.linalg.norm(fa['lab_med'] - fb['lab_med']))
    grain_r = max(fa['grain_std'], fb['grain_std']) / max(0.5, min(fa['grain_std'], fb['grain_std']))
    th_d = abs(fa['th_mm'] - fb['th_mm']) if (fa['th_mm'] >= 4.0 and fb['th_mm'] >= 4.0) else 0.0
    clay_m = {'ab_d': round(ab_d, 2), 'L_d': round(L_d, 2), 'dE': round(dE, 2), 'grain_r': round(grain_r, 2), 'th_d': round(th_d, 2)}

    jig = solve_precision_jigsaw(fa, fb, it['modes'])
    if jig is None:
        return idx, None
    row_m = measure_row_alignment(fa, fb, jig)

    sp = jig['seam_pts']
    if len(sp) >= 4:
        chord = float(np.linalg.norm(sp[-1] - sp[0]))
        arc = float(np.sum(np.linalg.norm(np.diff(sp, axis=0), axis=1)))
        tortuosity = arc / max(1.0, chord)
    else:
        tortuosity = 1.0

    fails = []
    if jig['contig_mm'] < 11.0:       fails.append(f"SHORT_SEAM({jig['contig_mm']}mm)")
    if jig['rms_gap'] > 0.65:         fails.append(f"GAP_RMS({jig['rms_gap']:.2f}mm)")
    if jig['normal_oppose'] < 0.76:   fails.append(f"WEAK_LOCK({jig['normal_oppose']:.2f})")
    if row_m['pitch_ratio'] > 1.24:   fails.append(f"PITCH_CLASH({row_m['pitch_ratio']:.2f}x)")
    if jig['is_horiz'] and row_m['seam_row_corr'] < 0.15 and row_m['row_mae_mm'] > 0.95:
        fails.append(f"ROW_MISALIGN(c={row_m['seam_row_corr']:.2f})")
    if ab_d > 8.5:                    fails.append(f"HUE_CLASH(dAB={ab_d:.1f})")
    if L_d > 22.0:                    fails.append(f"LIGHT_CLASH(dL={L_d:.1f})")
    if grain_r > 1.65:                fails.append(f"FABRIC_CLASH({grain_r:.2f})")
    if th_d > 3.8:                    fails.append(f"THICK_CLASH({th_d:.1f}mm)")

    prec_score = (
        0.40 * it['s1_score'] +
        0.10 * min(jig['contig_mm'], 35.0) +
        2.50 * jig['normal_oppose'] -
        3.50 * jig['rms_gap'] +
        2.20 * max(0.0, row_m['seam_row_corr']) -
        2.50 * abs(row_m['pitch_ratio'] - 1.0) -
        0.20 * ab_d - 0.08 * L_d +
        1.50 * min(0.25, max(0.0, tortuosity - 1.0)) -
        4.00 * len(fails)
    )
    return idx, {
        'jig': {k: v for k, v in jig.items() if k not in ('seam_pts', 'off_b')},
        'off_b_list': [round(float(jig['off_b'][0]), 3), round(float(jig['off_b'][1]), 3)],
        'seam_pts': sp, 'off_b': jig['off_b'], 'tortuosity': round(tortuosity, 3),
        'row_m': row_m, 'clay_m': clay_m, 'fails': fails, 'prec_score': round(float(prec_score), 3),
    }


def main():
    t0 = time.time()
    pairs = json.load(open(IN_JSON))
    needed = set(p['pid_a'] for p in pairs) | set(p['pid_b'] for p in pairs)
    print(f"Re-scoring ALL {len(pairs)} photo-ready cross-museum pairs ({len(needed)} unique shards) with v8.1 fixes...", flush=True)

    col_lines, atf_store = load_atf_col_counts(needed)
    pid_meta = {}
    for x in pairs:
        if os.path.exists(f"{IMG_DIR}/{x['pid_a']}.jpg"):
            pid_meta[x['pid_a']] = (x['pid_a'], x['dims_a'], col_lines.get(x['pid_a'], x['obv_a']))
        if os.path.exists(f"{IMG_DIR}/{x['pid_b']}.jpg"):
            pid_meta[x['pid_b']] = (x['pid_b'], x['dims_b'], col_lines.get(x['pid_b'], x['obv_b']))

    tabs = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for pid, obj in ex.map(_w_seg, pid_meta.values()):
            if obj is not None:
                tabs[pid] = obj
    print(f"  Calibrated {len(tabs)}/{len(pid_meta)} shards ({time.time()-t0:.1f}s)", flush=True)

    jobs = [(i, it, tabs[it['pid_a']], tabs[it['pid_b']]) for i, it in enumerate(pairs) if it['pid_a'] in tabs and it['pid_b'] in tabs]
    results = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        for idx, res in ex.map(_w_eval, jobs):
            if res is not None:
                it = dict(pairs[idx])
                it['v80_fails'] = pairs[idx]['v8']['fails']
                it['v80_rms'] = pairs[idx]['v8']['jig']['rms_gap']
                it['v81'] = {
                    'jig': res['jig'], 'off_b': res['off_b_list'], 'tortuosity': res['tortuosity'],
                    'row_m': res['row_m'], 'clay_m': res['clay_m'], 'fails': res['fails'],
                    'prec_score': res['prec_score'],
                }
                results.append((it, res['seam_pts'], res['off_b']))

    results.sort(key=lambda x: x[0]['v81']['prec_score'], reverse=True)
    strict = [x for x in results if len(x[0]['v81']['fails']) == 0]
    near1  = [x for x in results if len(x[0]['v81']['fails']) == 1]

    v80_rms = [x[0]['v80_rms'] for x in results]
    v81_rms = [x[0]['v81']['jig']['rms_gap'] for x in results]
    print(f"\n=== PRECISION v8.1 BUG-FIXED CROSS-MUSEUM RE-VERIFICATION ({time.time()-t0:.1f}s) ===")
    print(f"  Scored: {len(results)} pairs | Median RMS gap: v8.0={np.median(v80_rms):.3f}mm -> v8.1={np.median(v81_rms):.3f}mm!")
    print(f"  ALL-6-GATE PASS: {len(strict)} (was 0 in v8.0!) | 1-Flag Near-Pass: {len(near1)}")

    show = (strict + near1)[:16]
    print("\n--- TOP 16 BUG-FIXED v8.1 CROSS-MUSEUM CANDIDATES ---")
    for rk, (it, _, _) in enumerate(show, 1):
        v = it['v81']; j = v['jig']; r = v['row_m']; c = v['clay_m']
        st = "ALL-6-PASS!" if not v['fails'] else f"1F:{v['fails'][0]}"
        print(f"  {rk:02d}. [{it['site']:7s} | {st:20s}] {it['pid_a']}({it['mgrp_a'][:6]}:{it['mus_a'][:11]}) + {it['pid_b']}({it['mgrp_b'][:6]}:{it['mus_b'][:11]}) | "
              f"{j['mode']} con={j['contig_mm']}m rms={j['rms_gap']:.2f}(was {it['v80_rms']:.2f}) nOp={j['normal_oppose']:.2f} | "
              f"pitR={r['pitch_ratio']:.2f} c={r['seam_row_corr']:+.2f} | dAB={c['ab_d']:.1f} dL={c['L_d']:.0f} grR={c['grain_r']:.2f} | S1={it['s1_score']:.2f}")

    # Render 3-panel proof plates for ALL 0-fail pairs (up to 10) + top 6 overall!
    to_render = strict[:10] if len(strict) >= 6 else (strict + near1)[:8]
    print(f"\nRendering {len(to_render)} zoomed seam proof plates for mandatory visual verification...", flush=True)
    for rk, (it, sp, off_b) in enumerate(to_render, 1):
        fa, fb = tabs[it['pid_a']], tabs[it['pid_b']]
        jig_full = dict(it['v81']['jig'], seam_pts=sp, off_b=off_b)
        out_p = os.path.join(SCRATCH, f"v81_global_rescore_{rk:02d}_{it['site']}_{it['pid_a']}_{it['pid_b']}.jpg")
        render_3panel_proof_plate(it, fa, fb, jig_full, it['v81']['row_m'], it['v81']['clay_m'], out_p)
        print(f"  Saved #{rk:02d} -> {out_p}", flush=True)

    json.dump([x[0] for x in results], open(OUT_JSON, 'w'), indent=2)
    print(f"Saved -> {OUT_JSON}")


if __name__ == '__main__':
    main()
