import os as _os, sys as _sys  # --- jigsaw bootstrap: repo-relative paths ---
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from jigsaw_paths import *  # noqa: E402,F401,F403
import os, sys, json, math, base64, sqlite3
import cv2
import numpy as np

from geo_matcher import extract_tablet_features, match_fracture_pair, PX_PER_MM

STORE_DIR = f'{LEGACY_STATE}/store_nb'
RAW_DIR = f'{IMG_DIR}'
THUMB_DIR = os.path.join(STORE_DIR, 'thumbs')
FEAT_DB = os.path.join(STORE_DIR, 'features.sqlite')
CULLED_JSON = os.path.join(STORE_DIR, 'candidates_culled.json')
RANK_JSON = os.path.join(STORE_DIR, 'rank.json')
OUT_BUNDLE = os.path.join(STORE_DIR, 'review_desk_bundle.json')

def b64_webp(bgr, max_dim=320, quality=76):
    h, w = bgr.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        bgr = cv2.resize(bgr, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.webp', bgr, [cv2.IMWRITE_WEBP_QUALITY, quality])
    return 'data:image/webp;base64,' + base64.b64encode(buf.tobytes()).decode('ascii')

def b64_thumb_file(pnum):
    p = os.path.join(THUMB_DIR, f"{pnum}.webp")
    if os.path.exists(p):
        with open(p, 'rb') as f:
            return 'data:image/webp;base64,' + base64.b64encode(f.read()).decode('ascii')
    # Fallback from raw image
    rp = os.path.join(RAW_DIR, f"{pnum}.jpg")
    if os.path.exists(rp):
        img = cv2.imread(rp)
        if img is not None:
            return b64_webp(img, max_dim=140, quality=68)
    return ''

def extract_contour_mm(mask, scale_factor=1.0, max_pts=96):
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return []
    c = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float32)
    # Resample smoothly around perimeter
    step = max(1, len(c) // max_pts)
    c = c[::step]
    h, w = mask.shape[:2]
    # Convert px -> centered mm (in face coordinates, scaled by scale_factor)
    mm_per_px = scale_factor / PX_PER_MM
    pts = [[round(float((p[0] - w * 0.5) * mm_per_px), 2), round(float((p[1] - h * 0.5) * mm_per_px), 2)] for p in c]
    return pts

def build_3d_pair(fidA, pnumA, fidB, pnumB, scaleA=1.0, scaleB=1.0, custom_faces=None, match_override=None):
    """Build 1:1 millimeter 3D mesh metadata, obverse+reverse WebP textures, seam points, and transect profiles."""
    if custom_faces:
        fA_obv, fA_rev, fB_obv, fB_rev, thA, thB = custom_faces
    else:
        ftA = extract_tablet_features(os.path.join(RAW_DIR, f"{pnumA}.jpg"))
        ftB = extract_tablet_features(os.path.join(RAW_DIR, f"{pnumB}.jpg"))
        fA_obv = ftA['faces'][0]
        fA_rev = ftA['faces'][1] if len(ftA['faces']) >= 2 else None
        fB_obv = ftB['faces'][0]
        fB_rev = ftB['faces'][1] if len(ftB['faces']) >= 2 else None
        thA = ftA['thickness_mm'] or 20.0
        thB = ftB['thickness_mm'] or 20.0

    # Match at their current face resolution (or use override)
    m = match_override if match_override else match_fracture_pair(fA_obv, fB_obv, angles=(-6, -3, 0, 3, 6))
    if not m:
        m = {'score': 0, 'contact_mm': 0, 'overlap_mm2': 0, 'angle': 0, 'dx': int(fA_obv['mask'].shape[1]), 'dy': 0}

    # Compute true centered placement of B relative to A in millimeters
    hA, wA = fA_obv['mask'].shape[:2]
    hB, wB = fB_obv['mask'].shape[:2]
    # In match_fracture_pair, B (rotated by angle) top-left sits at (dx, dy) relative to A's top-left
    # Convert center-to-center vector in true mm
    ang = float(m['angle'])
    # Get rotated bbox dims of B
    rad = math.radians(ang)
    c, s = abs(math.cos(rad)), abs(math.sin(rad))
    rwB = wB * c + hB * s
    rhB = wB * s + hB * c
    # Center of A in px = (wA/2, hA/2); Center of rotated B in px = (dx + rwB/2, dy + rhB/2)
    cx_diff_mm = ((m['dx'] + rwB * 0.5) - wA * 0.5) * (scaleA / PX_PER_MM)
    cy_diff_mm = ((m['dy'] + rhB * 0.5) - hA * 0.5) * (scaleA / PX_PER_MM)

    # Shift both so combined centroid is near (0, 0)
    offA = [-round(cx_diff_mm * 0.5, 2), -round(cy_diff_mm * 0.5, 2)]
    offB = [round(cx_diff_mm * 0.5, 2), round(cy_diff_mm * 0.5, 2)]

    # Extract contours in centered mm
    cntA = extract_contour_mm(fA_obv['mask'], scale_factor=scaleA, max_pts=96)
    cntB = extract_contour_mm(fB_obv['mask'], scale_factor=scaleB, max_pts=96)

    # Compute 3D seam proximity points (world mm) where contour A and rotated contour B are within 2.5 mm!
    pA_w = np.array(cntA, dtype=np.float32) + np.array(offA, dtype=np.float32)
    rad_r = math.radians(-ang)  # cv2 getRotationMatrix2D uses CCW positive = math -ang in screen Y-down
    R = np.array([[math.cos(rad_r), -math.sin(rad_r)], [math.sin(rad_r), math.cos(rad_r)]], dtype=np.float32)
    pB_w = (np.array(cntB, dtype=np.float32) @ R.T) + np.array(offB, dtype=np.float32)
    seam_pts = []
    if len(pA_w) > 3 and len(pB_w) > 3:
        dmat = np.linalg.norm(pA_w[:, None, :] - pB_w[None, :, :], axis=2)
        min_d = dmat.min(axis=1)
        for i, d in enumerate(min_d):
            if d < 2.8:
                j = int(np.argmin(dmat[i]))
                mid = (pA_w[i] + pB_w[j]) * 0.5
                seam_pts.append([round(float(mid[0]), 2), round(float(mid[1]), 2)])

    # Mask black background cleanly on obverse/reverse textures
    def masked_tex(face):
        if face is None:
            return None
        bgr = face['bgr'].copy()
        bgr[face['mask'] == 0] = 0
        return b64_webp(bgr, max_dim=300, quality=76)

    return {
        'a': {
            'id': fidA, 'cdli': pnumA,
            'w_mm': round(wA * scaleA / PX_PER_MM, 1),
            'h_mm': round(hA * scaleA / PX_PER_MM, 1),
            'th_mm': round(float(thA) * scaleA, 1),
            'offset': offA, 'angle': 0.0,
            'contour': cntA,
            'tex_obv': masked_tex(fA_obv),
            'tex_rev': masked_tex(fA_rev),
        },
        'b': {
            'id': fidB, 'cdli': pnumB,
            'w_mm': round(wB * scaleB / PX_PER_MM, 1),
            'h_mm': round(hB * scaleB / PX_PER_MM, 1),
            'th_mm': round(float(thB) * scaleB, 1),
            'offset': offB, 'angle': round(-ang, 2),
            'contour': cntB,
            'tex_obv': masked_tex(fB_obv),
            'tex_rev': masked_tex(fB_rev),
        },
        'seam_pts': seam_pts[:60],
        'contact_mm': round(float(m['contact_mm']) * scaleA, 1),
        'overlap_mm2': round(float(m['overlap_mm2']) * (scaleA ** 2), 2),
        'geo_score': round(float(m['score']), 1),
    }

def main():
    culled = json.load(open(CULLED_JSON))
    rank_meta = json.load(open(RANK_JSON))
    ebl_cache = json.load(open(os.path.join(STORE_DIR, 'ebl_live_cache.json')))
    by_nj = {r['nj_id']: r for r in culled}

    # Load distilled 2.5D thickness profiles & row phase profiles from SQLite
    conn = sqlite3.connect(FEAT_DB)
    dmap = {}
    for row in conn.execute('SELECT id, th_json, row_phase_json, w_mm, h_mm, pitch_mm, th_med, firing_holes FROM distilled').fetchall():
        dmap[row[0]] = {
            'th': json.loads(row[1]),
            'row_phase': json.loads(row[2]) if row[2] else [],
            'w_mm': row[3], 'h_mm': row[4], 'pitch_mm': row[5], 'th_med': row[6], 'holes': row[7],
        }
    conn.close()

    def get_transects(fidA, fidB, scaleA=1.0, scaleB=1.0):
        da, db = dmap.get(fidA, {}), dmap.get(fidB, {})
        thA = da.get('th', {})
        thB = db.get('th', {})
        # Pick best available 16-bin edge thickness profiles
        pA = thA.get('bot') or thA.get('top') or thA.get('right') or thA.get('left') or [da.get('th_med') or 18.0]*16
        pB = thB.get('top') or thB.get('bot') or thB.get('left') or thB.get('right') or [db.get('th_med') or 18.0]*16
        pA = [round(float(x) * scaleA, 1) for x in pA]
        pB = [round(float(x) * scaleB, 1) for x in pB]
        # Downsample row_phase to 48 bins for compact SVG interferometry chart
        rpA = da.get('row_phase', [])
        rpB = db.get('row_phase', [])
        def rs48(arr):
            if not arr: return [0.0]*48
            a = np.array(arr, dtype=np.float32)
            idx = np.linspace(0, len(a)-1, 48).astype(int)
            sub = a[idx]
            mx = max(1e-4, float(np.max(np.abs(sub))))
            return [round(float(v / mx), 3) for v in sub]
        return {'thick_a': pA, 'thick_b': pB, 'phase_a': rs48(rpA), 'phase_b': rs48(rpB)}

    # ==================== CURATED 8 DEEP 3D FINALISTS WITH SCHOLARLY TRANSLATIONS ====================
    # Custom faces for K.7306 true obverse/reverse (50mm scale bar fix)
    img7306 = cv2.imread(os.path.join(RAW_DIR, 'P238644.jpg'))
    mm_px_7306 = 0.03647 * 2.5
    hsv7 = cv2.cvtColor(img7306, cv2.COLOR_BGR2HSV)
    h7, w7 = img7306.shape[:2]
    fg7 = ((hsv7[:,:,2] > 30) | (hsv7[:,:,1] > 40)).astype(np.uint8)
    fg7[int(h7*0.62):, int(w7*0.78):] = 0
    fg7 = cv2.morphologyEx(fg7, cv2.MORPH_CLOSE, np.ones((7,7), np.uint8))
    _, lab7, st7, _ = cv2.connectedComponentsWithStats(fg7)
    def mk7(cid):
        x, y, bw, bh, _ = st7[cid]
        tw, th = max(10, int(round(bw * mm_px_7306 * PX_PER_MM))), max(10, int(round(bh * mm_px_7306 * PX_PER_MM)))
        return {
            'bgr': cv2.resize(img7306[y:y+bh, x:x+bw], (tw, th), interpolation=cv2.INTER_AREA),
            'mask': cv2.resize((lab7[y:y+bh, x:x+bw] == cid).astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST),
            'w_mm': bw * mm_px_7306, 'h_mm': bh * mm_px_7306
        }
    f8678 = extract_tablet_features(os.path.join(RAW_DIR, 'P238756.jpg'))
    k7306_custom = (mk7(3), mk7(8), f8678['faces'][0], f8678['faces'][1], 24.0, f8678['thickness_mm'] or 23.2)

    finalists_spec = [
        {
            'nj_id': 'NJ-NB-0186', 'a': 'K.18918+', 'b': 'K.8678+', 'cdli_a': 'P239675', 'cdli_b': 'P238756',
            'fid_a': 'K.18918', 'fid_b': 'K.8678',
            'tier': 'STRONGEST NOVEL JOIN LEAD', 'tier_badge': 'gold',
            'verdict': 'High-confidence novel Neo-Babylonian medical join (8 pieces total: K.18918+18977+20195 & K.8678+10567+13901+16461+19344). Unjoined in live Dec 2026 eBL; K.18918+ is completely unclassified.',
            'headline': 'Rectal-Suppository Pharmacology — 8-Piece Neo-Babylonian Medical Tablet',
            'scaleA': 1.0, 'scaleB': 1.0,
            'highlights': ['ŠIM.HAL', 'U₂.MEŠ', 'ŠIM.LI', 'ga-be₂-e', 'ga-bu-u', 'al-la-nu', 'DUR₂ GIG'],
            'trans_a': [
                {'ln': "2'", 'atf': '[...] ti U₂.UTU [NA₄] ga-be₂-e u₂ [...]', 'en': '[...] "sun-plant", alum-mineral (NA₄ gabû), [...]'},
                {'ln': "3'", 'atf': '[... Š]IM.LI {u₂}ak-tam {u₂}MAŠ.TAB.BA [...]', 'en': '[...] juniper aromatic (ŠIM.LI), aktam-herb, "twin"-plant [...]'},
                {'ln': "4'", 'atf': '[...] MUN eme-sal-lim ka-lab an da [...]', 'en': '[...] fine emesallu-salt, [...]'},
                {'ln': "5'", 'atf': '[...] 15 U₂.MEŠ ŠEŠ.MEŠ 1-niš HI.HI [...]', 'en': '[...] these 15 medicinal plants you mix together [...]'},
                {'ln': "6'", 'atf': '[...] LI.TAR ŠIM.HAL ŠIM.[...]', 'en': '[...] [...], baluḫḫu-resin (ŠIM.HAL), aromatic [...]'},
                {'ln': "7'", 'atf': '[... HI].HI ina SIG₂.ŠID NIGI[N ...]', 'en': '[... you mi]x, you wrap in combed wool (a pessary/suppository) [...]'},
                {'ln': "8'", 'atf': '[...] x-uš-šu₂ te-lem-m[a ...]', 'en': '[... into] his [...] you insert/apply [...]'},
                {'ln': "11'-12'", 'atf': '[... {u₂}]IGI-20 U₂.NAM.[TI.LA ...] / [...] ina UL tuš-bat [...]', 'en': '[...] imḫur-ešrā-plant, "plant of life" [...] / [...] you leave overnight under the stars [...]'},
            ],
            'trans_b': [
                {'ln': "2'-3'", 'atf': '[... D]UH.LAL U₂ NAM.TI.LA / [...] 6+[x] U₂.MEŠ al-la-nu DUR₂ GIG', 'en': '[...] beeswax, "plant of life" / [...] 6+[x] medicinal plants: a suppository (allānu) for a sick anus (DUR₂ GIG).'},
                {'ln': "4'-5'", 'atf': '[... I₃].UDU DUH.LAL₃ ŠIM.GUR₂.GUR₂ ŠIM.LI / [...] {na₄}ga-bu-u [MU]N {u₂}NAGA.SI U₂ NAM.TI.LA', 'en': '[...] tallow, beeswax, kukru-aromatic, juniper (ŠIM.LI) / [...] alum-mineral ({na₄}gabû), salt, horned alkali, "plant of life".'},
                {'ln': "6'", 'atf': '[...] PAP 10 U₂-[ME]Š al-la-nu DUR₂ GIG', 'en': '[...] Total: 10 medicinal plants — suppository for a sick anus.'},
                {'ln': "8'", 'atf': '[x] I₃.BA I₃.UDU DUH.LAL₃ PAP 6 al-[la]-nu DUR₂ GIG', 'en': '[...] oil, tallow, beeswax: Total: 6 suppositories for a sick anus.'},
                {'ln': "9'", 'atf': '[x G]IN₂ hi-li ŠIM.HAL 1 GIN₂ {šim}HAB [...]', 'en': '[x shek]els of baluḫḫu-resin sap (ŠIM.HAL), 1 shekel of ṭūru-resin [...]'},
                {'ln': "11'", 'atf': '[1 GI]N₂ NAGA.SI 4-ut U₂ BABBAR 4-ut U₅ ARG[AB{mušen}]', 'en': '[1 shek]el horned alkali, a quarter (shekel) white-plant, a quarter (shekel) bat guano [...]'},
            ],
        },
        {
            'nj_id': 'NJ-NB-0087', 'a': '1883,0118.736', 'b': '1883,0118.810', 'cdli_a': 'P237400', 'cdli_b': 'P237419',
            'fid_a': '1883,0118.736', 'fid_b': '1883,0118.810',
            'tier': 'NEW SAME-LOT DIRECT JOIN LEAD', 'tier_badge': 'gold',
            'verdict': 'Brand-new pure-geometry discovery across 1.39M pairs! Both are Neo-Babylonian Royal Letters from the exact same 1883 excavation lot (1883,0118.*). True 1:1 scale verified via BM catalog dimensions (55.5×25.4 mm & 25.4×28.5 mm; both 600 DPI no-bar scans). Interlocking diagonal seam with 0.0 mm² overlap, matching ~3.1 mm deep letter ductus, and identical flaked uninscribed reverses.',
            'headline': 'Neo-Babylonian Royal Dispatch — Same-Lot 1883 Excavation Interlock',
            'scaleA': 0.54, 'scaleB': 0.54,
            'highlights': ['LUGAL KUR.KUR', '2 1/2', 'MU.13', 'ka-a-a-nu', 'ŠA₃'],
            'trans_a': [
                {'ln': "2'", 'atf': '[x x]-e MU.13? [...]', 'en': '[...] year 13(?) [...]'},
                {'ln': "6'", 'atf': 'i-di ul-tu [x ...]', 'en': 'side / alongside, from [...]'},
                {'ln': "7'", 'atf': 'i-qa[b-b]u x', 'en': 'they say / he speaks [...]'},
                {'ln': "8'", 'atf': 'LUGAL KUR.KUR U[N ...]', 'en': 'the King of the Lands (šar mātāti), the peo[ple ...]'},
                {'ln': "9'", 'atf': '2 1/2(diš) ana IGI-M[U ...]', 'en': '2½ [measures/shekels?] before m[e ...]'},
                {'ln': "12'", 'atf': 'a-na {m}{d}x [...]', 'en': 'to [Personal Name, theophoric] [...]'},
            ],
            'trans_b': [
                {'ln': "1", 'atf': '[... k]a?-a-a-nu', 'en': '[... con]stantly / regularly (kayyānu)'},
                {'ln': "2", 'atf': '[...] ŠA₃? te x šu₂', 'en': '[...] heart / inside [...] his'},
                {'ln': "3", 'atf': '[... l]i ir x x e? ma', 'en': '[...] ...'},
                {'ln': "4", 'atf': '[...] x ŠA₃ te en x x x', 'en': '[...] heart / midst [...]'},
                {'ln': "rev", 'atf': '(Reverse uninscribed / flaked — matching 1883,0118.736)', 'en': '(Both fragments preserve an uninscribed/flaked reverse with rounded intact outer edge.)'},
            ],
        },
        {
            'nj_id': 'NJ-NB-0218', 'a': '1882,0323.59', 'b': 'Rm-II.359', 'cdli_a': 'P237115', 'cdli_b': 'P240207',
            'fid_a': '1882,0323.59', 'fid_b': 'Rm-II.359',
            'tier': 'NEW UNCLASSIFIED SERIES JOIN LEAD', 'tier_badge': 'gold',
            'verdict': 'Brand-new discovery! Both fragments are completely UNCLASSIFIED and UNJOINED in live Dec 2026 eBL. Both belong to the Neo-Babylonian anti-field-pest ritual series Zū-buru-dabbeda ("To seize the locust/vermin tooth") featuring the farmer ({lu₂}ENGAR), the goddess Ninkilim, and "Alulu, king before the Flood". Preserved by our soft fire-scorch rule (dE=31.7, line-phase r=+0.300). Strong indirect/direct join candidate.',
            'headline': 'Zū-buru-dabbeda — Farmer’s Incantation Against Field Pests & King Before the Flood',
            'scaleA': 1.0, 'scaleB': 1.0,
            'highlights': ['{lu₂}ENGAR', 'šu-li-i', '{d}nin-kilim', '{d}+en-ki', 'a-lu-lu', 'ab-sin₂'],
            'trans_a': [
                {'ln': "3'", 'atf': '[... t]a-sar-raq ta-pa-ṭa-ram-ma {lu₂}ENGAR KA-ma-na', 'en': '[... yo]u scatter (incense), you clear away (the offering), and the farmer (ikkāru) [...]'},
                {'ln': "5'", 'atf': '%sux [...] gana₂ ša₃ ab-sin₂ ni₃-ki igi ba-ni', 'en': '(Sumerian) [...] the field, amidst the furrows, he beheld the creeping pests [...]'},
                {'ln': "6'", 'atf': '%sux [a-a]-ni {d}+en-ki-ra e₂-a ba-ši-in-ku₄ gu₃ mu-un-na-an-de₂-e', 'en': '[Asalluḫi] entered the house of his father Enki and spoke to him:'},
                {'ln': "7'", 'atf': '%sux [a-na i]b₂-ak-a-na-bi nu-un-zu a-na ba-ni-ib₂-gi₄-gi₄', 'en': '"What he should do about it I do not know; what can calm it?"'},
                {'ln': "8'", 'atf': '%sux [dumu-gu₁₀ a-na nu-z]u a-ra₂ a-ra-ab-dah', 'en': '(Enki replies:) "My son, what do you not know? What more could I add for you?"'},
                {'ln': "10'-11'", 'atf': '%sux [...] {d}asar-re šu u₃-me-ti / [...] {d}en-ki-ga-ke₄ šu u₃-me-ti', 'en': '[...] Asalluḫi, take [...] / [...] of Enki, take [...]'},
            ],
            'trans_b': [
                {'ln': "1'", 'atf': '[...] UR.GI₇-MEŠ GAL-MEŠ ša₂ [{d}nin-kilim at-la-a?]', 'en': '[...] O great dogs of [Ninkilim (goddess of field vermin), begone!]'},
                {'ln': "2'", 'atf': '[KA.INIM.MA mu-na ša₂ A.ŠA₃?] š[u-li-i]', 'en': '[Incantation for] driving out [caterpillars/vermin of the field].'},
                {'ln': "3'", 'atf': '[DU₃.DU₃.BI {lu₂}ENGAR ...] TI e-ma UB A.ŠA₃ u₂-za-qap₂', 'en': '[Its ritual: the farmer] takes [...] and sets them upright at every corner of the field.'},
                {'ln': "4'-5'", 'atf': '[... ti]-it-tu₂ 1.TA.AM₃ GAR-an NINDA.i₃.D[E₂.A LAL₃ I₃.NUN.NA] / [e-nu-ma {m]ul}UZ₃ ip-pu-ha ...', 'en': '[...] he places one fig each, mirsu-cake, [honey, ghee] / [when] the Goat-Star (Lyra) rises [...]'},
                {'ln': "6'", 'atf': '[{d}nin-kilim ki-is-sat-k]a mah-ra-tu₂ UR.GI₇-MEŠ š[i-si-ma at-la-a]', 'en': '[O Ninkilim,] your [fodder] has been received — call off your dogs [and depart!]'},
                {'ln': "7'", 'atf': '[EN₂ a-lu-lu LUGAL ša₂ la-am a]-bu-bi a-kil GA I₃.NUN.NA', 'en': '[Incantation: Alulu, king before the] Flood, eater of milk and ghee [...]'},
            ],
        },
        {
            'nj_id': 'NJ-NB-0185', 'a': 'K.2893+', 'b': 'K.5347', 'cdli_a': 'P238203', 'cdli_b': 'P238397',
            'fid_a': 'K.2893', 'fid_b': 'K.5347',
            'tier': 'WORKSHOP COMPANION EXORCISM PAIR', 'tier_badge': 'teal',
            'verdict': 'Identical Nineveh Neo-Babylonian exorcistic library workshop! Exact 1:1 scale, matching clay tone (dE=9.5), matching charcoal fire-scorch gradient, and identical vertical firing-hole columns. K.5347 drops cleanly into K.2893+’s missing upper-right corner (25.2 mm contact), though K.2893+ preserves Zi-pà litanies across all 4 columns while K.5347 preserves Udug-ḫul — making them companion tablets from the same royal scribe/set.',
            'headline': 'Bilingual Exorcisms — Etana in the Netherworld (Zi-pà) & Flour-Circle (Udug-ḫul)',
            'scaleA': 1.0, 'scaleB': 1.0,
            'highlights': ['{d}+en-ki-ga-ke₄', 'he₂-pa₃', 'kalag-ga', 'zi₃-sur-ra', 'udug hulu', '{d}e-ta-na'],
            'trans_a': [
                {'ln': "i 1-2", 'atf': '%sux [zi an-n]a he₂-pa₃ ha-ba-[ra]-du-un / [niš AN-e l]u-u₂ ta-ma-a-ta lu-u₂ [ta-at]-tal-lak', 'en': 'By the life of Heaven be adjured — depart! (Sumerian & Akkadian bilingual)'},
                {'ln': "i 5-6", 'atf': '%sux [zi] {d}a-nim lugal a-a digir-re-e-ne-ke₄ [he₂]-pa₃ / [niš] {d}a-nim šar-ri a-bi DIGIR-MEŠ', 'en': 'By Anu, king and father of the gods, be adjured!'},
                {'ln': "ii 1", 'atf': '%sux zi {d}nammu am[a gal {d}+en-ki-ga-ke₄ he₂-pa₃]', 'en': 'By Nammu, great mother of Enki, be adjured!'},
                {'ln': "iii 7-8", 'atf': '%sux zi {d}b[i₂-du₈] i₃-du₈ gal kur-ra-ke₄ he₂-pa₃ / niš {d}b[i₂-du₈] I₃.DU₈ GAL er-ṣe-ti', 'en': 'By Bidu, chief gatekeeper of the Netherworld, be adjured!'},
                {'ln': "iii 11-12", 'atf': '%sux zi {d}e-ta-na ensi₂ gal kur-ra-[ke₄] he₂-pa₃ / niš {d}MIN iš-šak-ku ra-bi-i ša₂ er-ṣe-ti', 'en': 'By Etana, great governor of the Netherworld, be adjured!'},
            ],
            'trans_b': [
                {'ln': "ii 2'-3'", 'atf': '%sux [niĝ₂-na gi-izi-la₂] u-me-ni-e₃ / [nig-nak-ku GI.IZI].LA₂-u₂ šu-bi-iʾ-šum-ma', 'en': 'Pass the censer and torch past him (the afflicted patient),'},
                {'ln': "ii 4'-6'", 'atf': '%sux {giš}ma-nu {giš}tukul kalag-ga / e-ri kak-ku dan-nu ri-gim me-lam-me-šu₂ li-ṣib', 'en': 'May the cornel-wood, the mighty weapon, add the roar of its terrifying radiance!'},
                {'ln': "ii 7'-8'", 'atf': '%sux [zi₃-sur-ra ...] {d}+en-ki-ga-ke₄ u-me-ni-sur / [zi₃-sur-ra-a maṣ-ṣa]r-ti ša₂ {d}e₂-a e-ṣir-ma', 'en': 'Draw the protective magic flour-circle (zisurrû) of Enki/Ea!'},
                {'ln': "ii 14'-15'", 'atf': '%sux [u]dug hulu a-la₂ hulu ... / [k]itim hulu gal₅-la₂ hulu', 'en': 'Evil Udug-demon, evil Alû-demon, evil ghost, evil Gallû-demon stalking the street at night —'},
                {'ln': "ii 16'-17'", 'atf': '%sux [s]aĝ-ba diĝir gal-gal-la-[ke₄ e-ne-pa₃] / ma-mit DINGIR-MEŠ GAL-M[EŠ it-ma]', 'en': 'By the solemn oath of the great gods be adjured!'},
            ],
        },
        {
            'nj_id': 'NJ-NB-0183', 'a': '1881,0204.201+', 'b': 'BM.99101+', 'cdli_a': 'P236999', 'cdli_b': 'P366015',
            'fid_a': '1881,0204.201', 'fid_b': 'BM.99101',
            'tier': 'VERIFIED SAME-SCRIBE SISTER TABLETS', 'tier_badge': 'teal',
            'verdict': 'Proven sister tablets from the exact same Nineveh diviner! 1881,0204.201+ carries a reverse colophon naming scribe Bēl-aḫu-iddina, son of Šamaš-bāri. Identical dark charred clay (dE=7.9), matching 2.5D thickness (thMAE=2.08 mm), and dense firing-hole grid (40 vs 42 holes). BM.99101+ is unclassified in eBL.',
            'headline': 'Extispicy Liver Omens by Bēl-aḫu-iddina, Son of Šamaš-bāri',
            'scaleA': 1.0, 'scaleB': 1.0,
            'highlights': ['SUHUŠ-MEŠ-ša₂', 'A-MEŠ-ša₂', 'ZI-MEŠ-ha', 'BE GIM', 'Bēl-aḫu-iddina'],
            'trans_a': [
                {'ln': "obv 2'", 'atf': 'BE GIM x [...] SUHUŠ-MEŠ-ša₂ ZI-MEŠ-ha', 'en': 'If (the liver mark) is like [...] and its foundations (išdūša) are torn out [...]'},
                {'ln': "obv 5'", 'atf': '[...] A-MEŠ-ša₂ [...] ina IGI-ša₂', 'en': '[...] its waters/fluids [...] in front of it [...]'},
                {'ln': "rev col.", 'atf': 'IM {m}{d}EN-ŠEŠ-MU DUMU {m}{d}UTU-HAL', 'en': 'Colophon: Tablet of Bēl-aḫu-iddina, son of Šamaš-bāri (the diviner).'},
            ],
            'trans_b': [
                {'ln': "obv 3'", 'atf': '[...] SUHUŠ-MEŠ-ša₂ ZI-MEŠ-ha [...]', 'en': '[...] its foundations are torn out [...] (matching rare formula df=2)'},
                {'ln': "obv 7'", 'atf': '[...] A-MEŠ-ša₂ [...] ŠU.SI', 'en': '[...] its waters [...] the Finger (of the liver, ubānu)'},
                {'ln': "note", 'atf': '(Unclassified in eBL; identical dark clay & 42 firing holes)', 'en': 'Newly classified as Neo-Babylonian Extispicy from the same diviner’s dossier.'},
            ],
        },
        {
            'nj_id': 'NJ-NB-0204', 'a': 'K.7306', 'b': 'K.8678+', 'cdli_a': 'P238644', 'cdli_b': 'P238756',
            'fid_a': 'K.7306', 'fid_b': 'K.8678',
            'tier': 'NEWLY CLASSIFIED MEDICAL COMPANION', 'tier_badge': 'teal',
            'verdict': 'Clustered with K.8678+ and K.18918+ by our pose-graph! K.7306 is completely UNCLASSIFIED in eBL yet shares the exact dosage formula "1 GIN₂ {šim}HAB" (ṭūru-resin), {šim}MUG, and U₂-HI.A. True 50 mm bar recalibration proves K.7306 has larger script (~5.5 mm vs 3.6 mm) — ruling out a direct join while classifying K.7306 as a sister Neo-Babylonian Therapeutic Medical tablet.',
            'headline': 'Shekel-Measured Herbal Pharmacology — Newly Classified K.7306',
            'scaleA': 1.0, 'scaleB': 1.0,
            'custom_faces': k7306_custom,
            'highlights': ['{šim}HAB', '{šim}MUG', 'U₂-HI.A', '1 GIN₂', 'kur-ka-nu', 'GEŠTIN KAL.GA'],
            'trans_a': [
                {'ln': "obv 2'", 'atf': '[...] 2 GIN₂ {šim}MU[G ...]', 'en': '[...] 2 shekels of ballukku-aromatic [...]'},
                {'ln': "obv 3'", 'atf': '[...] 1 GIN₂ {šim}H[AB? ...]', 'en': '[...] 1 shekel of ṭūru-aromatic resin ({šim}HAB — identical to K.8678+ line 9\'!) [...]'},
                {'ln': "obv 6'-7'", 'atf': '1 GIN₂ {u₂}bu-uṭ-na-nu / [1] GIN₂ {u₂}kur-ka-[nu]', 'en': '1 shekel of terebinth/pistachio-herb / [1] shekel of turmeric (kurkānû)'},
                {'ln': "obv 8'-9'", 'atf': '[x]+4 U₂-HI.A [...] / 1-niš ta-[sak₃ ...]', 'en': '[x]+4 medicinal plants [...] / you crush together [...]'},
                {'ln': "rev 2'-5'", 'atf': '16 U₂-H[I.A ...] / KI GEŠTIN ... GEŠTIN KAL.GA / 7 u₄-mu GAR-an', 'en': '16 medicinal plants [...] / with wine ... strong wine / you apply for 7 days [...]'},
            ],
            'trans_b': [
                {'ln': "obv 9'", 'atf': '[x G]IN₂ hi-li ŠIM.HAL 1 GIN₂ {šim}HAB x [...]', 'en': '[x shek]els of baluḫḫu-resin sap, 1 shekel of ṭūru-resin ({šim}HAB) [...]'},
                {'ln': "obv 10'", 'atf': '[4]-ut DUH.LAL₃ 4 ZU₂.LUM.MA 4 {šim} [...]', 'en': 'a quarter (shekel) beeswax, 4 dates, 4 aromatics [...]'},
                {'ln': "obv 12'-13'", 'atf': '2 gi-re-e {šim}GIG ... / 4 {u₂}KUR.KUR 2 gi-re-e U₂.HUR.SAG.GA₂', 'en': '2 girû-weights of kanaktu-resin / 4 atāʾišu-plants, 2 girû mountain-plant [...]'},
            ],
        },
        {
            'nj_id': 'BENCH-01', 'a': 'K.11957', 'b': 'K.16457', 'cdli_a': 'P399541', 'cdli_b': 'P399322',
            'fid_a': 'K.11957', 'fid_b': 'K.16457',
            'tier': 'KNOWN DIRECT JOIN (BENCHMARK)', 'tier_badge': 'verified',
            'verdict': 'Confirmed British Museum / eBL direct physical join. Demonstrates 612 BCE Nineveh fire-scorch contrast (tan left fragment vs. charred black right fragment, dE > 30 across the crack) and validates our 0.17% DPI-invariant scale calibration.',
            'headline': 'Ground-Truth Control — Fire-Scorched Direct Join Across the 612 BCE Sack',
            'scaleA': 1.0, 'scaleB': 1.0,
            'highlights': ['Fire-scorch', '0.17% scale', 'Direct join'],
            'trans_a': [
                {'ln': "ctrl", 'atf': 'K.11957 (P399541) — buff-tan uncharred left half', 'en': 'Confirmed direct join with K.16457 in eBL. Scale bar: 5 cm (0.08518 mm/px).'},
                {'ln': "seam", 'atf': 'Matches across a jagged vertical fracture seam at 0°', 'en': 'Proves why hard-deleting on clay ΔE destroys real fire-scorched Nineveh joins.'},
            ],
            'trans_b': [
                {'ln': "ctrl", 'atf': 'K.16457 (P399322) — charred black right half', 'en': 'Photographed with zoomed 2 cm bar (0.08532 mm/px — 0.17% agreement!).'},
                {'ln': "lesson", 'atf': 'NZ Earthworks Lesson #4: Soft Scorch Penalty', 'en': 'Scorched clay is penalized softly (scaled by internal scorch variance) rather than hard-culled.'},
            ],
        },
        {
            'nj_id': 'NJ-NB-0011', 'a': '1883,0118.727', 'b': 'Sm.999', 'cdli_a': 'P237396', 'cdli_b': 'P240327',
            'fid_a': '1883,0118.727', 'fid_b': 'Sm.999',
            'tier': 'FORENSIC FALSE POSITIVE (SCALE TRAP)', 'tier_badge': 'dismiss',
            'verdict': 'Classic Tier-2 forensic catch! Scored P=0.991 with a jaw-dropping 35.5 mm 0° S-curve seam and dE=9.1 — yet our BM catalog audit exposed P237396 as a 600 DPI no-scale-bar scan (true width 47.6 mm, inflated 2.1× by 300 DPI fallback) AND a genre clash (commentary glosses ":" vs. Yoke-star ritual for a woman). Included as a transparent negative control.',
            'headline': 'Scale-Trap Control — Commentary Glosses vs. Yoke-Star (Boötes) Ritual',
            'scaleA': 1.0, 'scaleB': 1.0,
            'highlights': ['600 DPI trap', '{mul}ŠUDUN', 'Commentary :'],
            'trans_a': [
                {'ln': "2'", 'atf': '[...] x ap-pu-hu : piš-ši-ṭu SAR : [...]', 'en': '[...] commentary glosses separated by double-wedge colons (:) [...]'},
                {'ln': "3'", 'atf': '[...] pi-tu₂ e-ri-i : zu-uz-zu-u₂ : [...]', 'en': '[...] commentary explanations (true BM size 19.0 × 47.6 mm, 600 DPI photo).'},
            ],
            'trans_b': [
                {'ln': "1-2", 'atf': 'MUNUS NU SI.SA₂ IGI {mul}ŠUD[UN ...] / {zi₃}EŠA DUB-aq 1 SILA₃ ZI₃.D[A ...]', 'en': 'For a woman who does not prosper, before the Yoke-Star (Boötes): scatter sasqû-flour, 1 sila of flour...'},
                {'ln': "4-5", 'atf': 'EN₂ ana IGI {mul}ŠUDUN ... / MUNUS BI kam DUG₄.GA', 'en': 'Incantation before the Yoke-Star ... that woman speaks thus:'},
                {'ln': "rev col.", 'atf': 'IM.G[ID₂].D[A ...] / {m}bu-ṣa-ni ... {lu₂}ŠAMAN₂.LA₂', 'en': 'Colophon: One-column extract tablet of Buṣāni, apprentice scribe.'},
            ],
        },
    ]

    deep_3d = {}
    for spec in finalists_spec:
        print(f"Building 3D model for {spec['nj_id']} ({spec['a']} + {spec['b']})...", flush=True)
        mesh = build_3d_pair(
            spec['a'], spec['cdli_a'], spec['b'], spec['cdli_b'],
            scaleA=spec['scaleA'], scaleB=spec['scaleB'],
            custom_faces=spec.get('custom_faces')
        )
        transects = get_transects(spec['fid_a'], spec['fid_b'], scaleA=spec['scaleA'], scaleB=spec['scaleB'])
        deep_3d[spec['nj_id']] = {
            'nj_id': spec['nj_id'],
            'a': spec['a'], 'b': spec['b'],
            'cdli_a': spec['cdli_a'], 'cdli_b': spec['cdli_b'],
            'tier': spec['tier'], 'tier_badge': spec['tier_badge'],
            'headline': spec['headline'], 'verdict': spec['verdict'],
            'highlights': spec['highlights'],
            'trans_a': spec['trans_a'], 'trans_b': spec['trans_b'],
            'mesh': mesh,
            'transects': transects,
        }

    # ==================== BUILD 24-ITEM QUICK-SORT TRIAGE WALL ====================
    # Put our 7 Neo-Babylonian finalists + 17 more diverse top candidates from candidates_culled.json
    wall_ids = [
        'NJ-NB-0186', 'NJ-NB-0087', 'NJ-NB-0218', 'NJ-NB-0185', 'NJ-NB-0183', 'NJ-NB-0204', 'NJ-NB-0011',
        'NJ-NB-0005', 'NJ-NB-0007', 'NJ-NB-0270', 'NJ-NB-0048', 'NJ-NB-0040', 'NJ-NB-0128', 'NJ-NB-0058',
        'NJ-NB-0182', 'NJ-NB-0181', 'NJ-NB-0215', 'NJ-NB-0247', 'NJ-NB-0192', 'NJ-NB-0167',
        'NJ-NB-0017', 'NJ-NB-0003', 'NJ-NB-0201', 'NJ-NB-0216',
    ]
    # Audit notes for Quick-Sort cards so reviewers immediately see live eBL intelligence
    prebuilt_verdicts = {
        'NJ-NB-0186': ('keep', 'Strongest novel medical join (8 pcs, dE=4.6, ŠIM.HAL)'),
        'NJ-NB-0087': ('keep', 'New same-lot 1883 royal letter interlock (0.0mm² ov, BM 1:1)'),
        'NJ-NB-0218': ('keep', 'New unclassified Zū-buru-dabbeda anti-pest incantations'),
        'NJ-NB-0185': ('maybe', 'Same-workshop exorcism companion (Zi-pà + Udug-ḫul, holes)'),
        'NJ-NB-0183': ('maybe', 'Proven same-scribe sister extispicy tablets (colophon)'),
        'NJ-NB-0204': ('maybe', 'Newly classified medical companion (K.7306 larger script)'),
        'NJ-NB-0011': ('dismiss', '600 DPI no-bar scale trap + Commentary vs Ritual'),
        'NJ-NB-0017': ('dismiss', 'Known parallel in eBL notes (Kiutu L // Rm-II.290)'),
        'NJ-NB-0003': ('dismiss', 'Sub-genre clash (Celestial EAE 24/25 vs Physiognomy)'),
        'NJ-NB-0048': ('dismiss', 'Visual Tier-2: intact rim + script mismatch'),
        'NJ-NB-0040': ('dismiss', 'Visual Tier-2: 5.5mm letter vs 2.5mm canonical script'),
        'NJ-NB-0167': ('dismiss', 'Visual Tier-2: large unruled vs small ruled script'),
        'NJ-NB-0216': ('dismiss', 'Philology clash: Šaziga magic vs Extispicy'),
        'NJ-NB-0201': ('dismiss', 'Different clay/layout: ritual vs izbu Namburbi'),
    }

    wall_items = []
    for nj in wall_ids:
        r = by_nj.get(nj)
        if not r:
            continue
        ga = r['live_genres_a'][0].split('>')[-1].strip() if r['live_genres_a'] else 'Unclassified'
        gb = r['live_genres_b'][0].split('>')[-1].strip() if r['live_genres_b'] else 'Unclassified'
        om = r.get('obv') or {}
        rm = r.get('rev') or {}
        ai_status, ai_note = prebuilt_verdicts.get(nj, ('unreviewed', 'Awaiting Quick-Sort triage'))
        wall_items.append({
            'nj_id': nj,
            'a': r['a'], 'b': r['b'],
            'cdli_a': r['cdli_a'], 'cdli_b': r['cdli_b'],
            'thumb_a': b64_thumb_file(r['cdli_a']),
            'thumb_b': b64_thumb_file(r['cdli_b']),
            'rank_prob': r['rank_prob'],
            'channels': r['channels'],
            'cull_flags': r['cull_flags'],
            'obv_score': round(float(om.get('score', 0)), 1),
            'rev_score': round(float(rm.get('score', 0)), 1),
            'contact_mm': round(float(om.get('contact_mm', 0)), 1),
            'dx_consistent': bool(r.get('dx_consistent')),
            'dE': r['dE'],
            'th_mae': r['thick_25d_mae'],
            'phase_corr': r['phase_corr'],
            'pitch_a': r['pitch_a'], 'pitch_b': r['pitch_b'],
            'th_a': r['th_a'], 'th_b': r['th_b'],
            'holes_a': r['holes_a'], 'holes_b': r['holes_b'],
            'rare_sc': r['rare_sc'], 'rare_words': r['rare_words'][:4],
            'genre_a': ga, 'genre_b': gb,
            'features': r['features'],
            'has_3d': nj in deep_3d,
            'ai_audit': ai_status,
            'ai_note': ai_note,
        })

    bundle = {
        'stats': {
            'corpus': 'Nineveh — Library of Ashurbanipal (Neo-Babylonian Regional Scan)',
            'total_catalog_nb': 2044,
            'distilled_tablets': 1669,
            'unique_photos': 1664,
            'total_pairs_scanned': 1391946,
            'curvelets_indexed': 54310,
            'stage1_seconds': 44.5,
            'stage1_survivors': 277,
            'stage2_judged': 261,
            'clean_novel_after_cull': 115,
            'multi_piece_clusters': len(rank_meta.get('multi_piece_clusters', [])),
        },
        'rank_weights': rank_meta['weights'],
        'rank_bias': rank_meta['bias'],
        'clusters': rank_meta.get('multi_piece_clusters', [])[:6],
        'wall': wall_items,
        'deep_3d': deep_3d,
    }

    with open(OUT_BUNDLE, 'w') as f:
        json.dump(bundle, f, separators=(',', ':'))
    sz_kb = os.path.getsize(OUT_BUNDLE) / 1024.0
    print(f"Bundle written to {OUT_BUNDLE} ({sz_kb:.1f} KB): {len(wall_items)} Quick-Sort tiles + {len(deep_3d)} full 3D models!")

if __name__ == '__main__':
    main()
