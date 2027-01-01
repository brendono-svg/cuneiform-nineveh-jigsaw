import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import os, json, base64, cv2, numpy as np, urllib.request, urllib.parse
from geo_matcher import extract_tablet_features, match_fracture_pair, PX_PER_MM

PAIRS = [
    {
        'key': 'k18918_k8678',
        'title': 'K.18918+ & K.8678+',
        'subtitle': 'Top Novel Candidate · 8-Piece Neo-Babylonian Medical Tablet',
        'badge': 'Strong Indirect / Possible Direct Join',
        'a': 'K.18918', 'pA': 'P239675', 'groupA': 'K.18918 + K.18977 + K.20195',
        'b': 'K.8678',  'pB': 'P238756', 'groupB': 'K.8678 + K.10567 + K.13901 + K.16461 + K.19344',
        'script': 'Neo-Babylonian',
        'dE': 4.6, 'pitchA': 3.92, 'pitchB': 3.57,
        'default_thA': 24.0, 'default_thB': 26.2,
    },
    {
        'key': '1881_bm99101',
        'title': '1881,0204.201+ & BM.99101+',
        'subtitle': 'Same-Scribe Sister Tablets · Diviner Bēl-aḫu-iddina (Extispicy)',
        'badge': 'Same Workshop / Sister Tablets',
        'a': '1881,0204.201', 'pA': 'P236999', 'groupA': '1881,0204.201 + 1881,0727.91',
        'b': 'BM.99101',      'pB': 'P366015', 'groupB': 'BM.99101 + 1880,0719.295',
        'script': 'Neo-Babylonian',
        'dE': 7.9, 'pitchA': 3.79, 'pitchB': 3.48,
        'default_thA': 29.3, 'default_thB': 30.8,
    },
    {
        'key': 'k14864_k6322',
        'title': 'K.14864 & K.6322+',
        'subtitle': 'Pure 2D Geometric Sweep Hit · Neo-Assyrian Rectal Treatise',
        'badge': 'Geometric Candidate (In-Hand Check)',
        'a': 'K.14864', 'pA': 'P401044', 'groupA': 'K.14864',
        'b': 'K.6322',  'pB': 'P396454', 'groupB': 'K.6322 + K.8836 + K.11212 + 1879,0708.149',
        'script': 'Neo-Assyrian',
        'dE': 15.9, 'pitchA': 3.08, 'pitchB': 3.45,
        'default_thA': 15.0, 'default_thB': 14.9,
    },
    {
        'key': 'k11957_k16457',
        'title': 'K.11957 & K.16457',
        'subtitle': 'Calibration Benchmark · Known Direct Join (612 BCE Fire Scorch)',
        'badge': 'Verified Known Join (Benchmark)',
        'a': 'K.11957', 'pA': 'P399541', 'groupA': 'K.11957 (+ K.11568 + K.13500)',
        'b': 'K.16457', 'pB': 'P399322', 'groupB': 'K.16457',
        'script': 'Neo-Assyrian',
        'dE': 38.4, 'pitchA': 3.49, 'pitchB': 4.16,
        'default_thA': 16.7, 'default_thB': 18.0,
    },
]

IMG_DIR = f'{IMG_DIR}'

def encode_face_tex(bgr, mask, max_dim=360, quality=76):
    """Encode cropped clay face as compact JPEG base64 with black background cleanly masked."""
    h, w = bgr.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    nw, nh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
    r_img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    r_msk = cv2.resize(mask * 255, (nw, nh), interpolation=cv2.INTER_NEAREST)
    # Dilate mask slightly for texture padding so UV edges never bleed pure black!
    # Paint nearest clay color into 4px outer border using inpainting/dilation
    dil = cv2.dilate(r_img, np.ones((5, 5), np.uint8), iterations=2)
    out = np.where(r_msk[:, :, None] > 127, r_img, dil)
    ok, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode('ascii')

def extract_contour_mm(mask, max_pts=110):
    """Extract clean ordered 2D outer contour polygon in millimeters (origin at top-left of bbox)."""
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float32)
    # Simplify with small epsilon (~0.45mm = 1.8px) to preserve every jagged fracture detail cleanly
    eps = 1.6
    approx = cv2.approxPolyDP(cnt, eps, True)[:, 0, :]
    while len(approx) > max_pts and eps < 8.0:
        eps += 0.5
        approx = cv2.approxPolyDP(cnt, eps, True)[:, 0, :]
    # Ensure counterclockwise winding in standard math coords (y-up) -> in image y-down coords, area > 0 is CW
    pts_mm = [[round(float(x) / PX_PER_MM, 2), round(float(y) / PX_PER_MM, 2)] for x, y in approx]
    return pts_mm

def compute_seam_points(maskA, maskB, match):
    """Find the exact 2D seam points (in A's millimeter coords) where A and B interlock."""
    ang, dx, dy = match['angle'], match['dx'], match['dy']
    hA, wA = maskA.shape
    hB, wB = maskB.shape
    if ang != 0:
        M = cv2.getRotationMatrix2D((wB / 2.0, hB / 2.0), ang, 1.0)
        mB = (cv2.warpAffine(maskB * 255, M, (wB, hB), flags=cv2.INTER_NEAREST) > 127).astype(np.uint8)
    else:
        mB = maskB
    # Shift mB into A's canvas
    min_x, min_y = min(0, dx), min(0, dy)
    max_x, max_y = max(wA, dx + wB), max(hA, dy + hB)
    W, H = max_x - min_x + 20, max_y - min_y + 20
    cA = np.zeros((H, W), dtype=np.uint8)
    cB = np.zeros((H, W), dtype=np.uint8)
    oxA, oyA = -min_x + 10, -min_y + 10
    oxB, oyB = dx - min_x + 10, dy - min_y + 10
    cA[oyA:oyA+hA, oxA:oxA+wA] = maskA
    cB[oyB:oyB+hB, oxB:oxB+wB] = mB
    # Seam = dilated A intersected with dilated B
    dA = cv2.dilate(cA, np.ones((7, 7), np.uint8), iterations=1)
    dB = cv2.dilate(cB, np.ones((7, 7), np.uint8), iterations=1)
    seam = (dA > 0) & (dB > 0)
    ys, xs = np.where(seam)
    if len(xs) == 0:
        return []
    # Subsample ~40 representative seam points in A's mm coordinates
    step = max(1, len(xs) // 45)
    pts = []
    for x, y in zip(xs[::step], ys[::step]):
        pts.append([round((float(x) - oxA) / PX_PER_MM, 2), round((float(y) - oyA) / PX_PER_MM, 2)])
    return pts

def fetch_atf(fid):
    try:
        url = f"https://www.ebl.lmu.de/api/fragments/{urllib.parse.quote(fid)}"
        with urllib.request.urlopen(url, timeout=10) as r:
            d = json.loads(r.read().decode())
        return d.get('atf', '')
    except Exception:
        return ''

bundle = []
for p in PAIRS:
    fA = extract_tablet_features(os.path.join(IMG_DIR, f"{p['pA']}.jpg"))
    fB = extract_tablet_features(os.path.join(IMG_DIR, f"{p['pB']}.jpg"))
    obvA, obvB = fA['faces'][0], fB['faces'][0]
    revA = fA['faces'][1] if len(fA['faces']) >= 2 else None
    revB = fB['faces'][1] if len(fB['faces']) >= 2 else None
    m = match_fracture_pair(obvA, obvB, angles=(-8, -6, -4, -2, 0, 2, 4, 6, 8))
    thA = fA['thickness_mm'] or p['default_thA']
    thB = fB['thickness_mm'] or p['default_thB']

    # Build fragment entries
    def pack_frag(fid, pnum, grp, obv, rev, th, lab):
        # Compute clay RGB from Lab for extruded fracture side walls
        lab_px = np.uint8([[lab]])
        bgr_px = cv2.cvtColor(lab_px, cv2.COLOR_LAB2BGR)[0, 0]
        clay_rgb = [int(bgr_px[2]), int(bgr_px[1]), int(bgr_px[0])]
        # Reverse texture: if available, flip vertically? In BM fatcross, reverse is flipped top-to-bottom (tumbled around horizontal x-axis!)
        # So when viewed from the back in 3D, UV mapping handles it cleanly!
        rev_tex = encode_face_tex(rev['bgr'], rev['mask'], max_dim=320, quality=72) if rev else None
        return {
            'id': fid, 'cdli': pnum, 'group': grp,
            'w_mm': obv['w_mm'], 'h_mm': obv['h_mm'], 'th_mm': round(float(th), 1),
            'clay_rgb': clay_rgb,
            'contour': extract_contour_mm(obv['mask']),
            'obv_tex': encode_face_tex(obv['bgr'], obv['mask'], max_dim=360, quality=78),
            'rev_tex': rev_tex,
            'has_rev': rev is not None,
        }

    # Explode direction vector: from centroid of A to centroid of B (in mm!)
    cAx, cAy = obvA['w_mm'] / 2.0, obvA['h_mm'] / 2.0
    dx_mm = m['dx'] / PX_PER_MM
    dy_mm = m['dy'] / PX_PER_MM
    cBx, cBy = dx_mm + obvB['w_mm'] / 2.0, dy_mm + obvB['h_mm'] / 2.0
    vx, vy = cBx - cAx, cBy - cAy
    vn = max(1e-3, (vx**2 + vy**2) ** 0.5)

    entry = {
        **p,
        'fragA': pack_frag(p['a'], p['pA'], p['groupA'], obvA, revA, thA, obvA['clay_lab']),
        'fragB': pack_frag(p['b'], p['pB'], p['groupB'], obvB, revB, thB, obvB['clay_lab']),
        'match': {
            'dx_mm': round(dx_mm, 2),
            'dy_mm': round(dy_mm, 2),
            'angle_deg': m['angle'],
            'score': m['score'],
            'contact_mm': m['contact_mm'],
            'overlap_mm2': m['overlap_mm2'],
            'explode_dir': [round(vx / vn, 3), round(vy / vn, 3)],
            'seam_pts': compute_seam_points(obvA['mask'], obvB['mask'], m),
        },
    }
    bundle.append(entry)
    print(f"Packed {p['key']}: A={entry['fragA']['w_mm']}x{entry['fragA']['h_mm']}x{entry['fragA']['th_mm']}mm ({len(entry['fragA']['contour'])} pts) + B={entry['fragB']['w_mm']}x{entry['fragB']['h_mm']}x{entry['fragB']['th_mm']}mm ({len(entry['fragB']['contour'])} pts) | contact={m['contact_mm']}mm | seam_pts={len(entry['match']['seam_pts'])}")

out_path = f'{LEGACY_RESULTS}/viewer_bundle.json'
with open(out_path, 'w') as f:
    json.dump(bundle, f)
print(f"Saved {out_path} ({os.path.getsize(out_path)/1024:.1f} KB)")

# Also fetch K.11957 and K.16457 full ATFs for accurate translation!
for fid in ['K.11957', 'K.16457']:
    print(f"\n=== ATF {fid} ===")
    print(fetch_atf(fid)[:1500])
