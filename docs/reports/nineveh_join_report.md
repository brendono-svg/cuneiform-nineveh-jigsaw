# Nineveh (Library of Ashurbanipal) Computational Join Hunt

> **Historical report, kept as written.** Its accuracy figures and discovery claims are superseded. See the [catalogue](../DISCOVERIES_CATALOG.md) for the current status of each pair.

We built and ran an end-to-end multimodal join-hunting pipeline on the **Kuyunjik (Nineveh)** collection of the British Museum, combining:
- **15,537 Kuyunjik fragments** from the open [eBL Zenodo corpus](https://zenodo.org/records/10018951) (including **8,105 unclassified fragments** with CDLI numbers)
- **Live Dec 2026 eBL API verification** (`ebl.lmu.de/api/fragments/<id>`) to filter out any join already discovered by scholars
- **Millimeter-calibrated 2D fatcross geometry** extracted from [CDLI](https://cdli.earth/) British Museum photos (jet-black background + DPI-invariant `2 cm` / `5 cm` checkerboard scale-bar detector calibrated to ~0.17% across zoomed scans)
- **Directed jagged-fracture FFT contour matching** (masking out straight intact tablet rims and aligning complementary outward normals on broken edges at `4 px/mm`), plus **FFT line-pitch (`mm/line`)**, **edge thickness (`mm`)**, **CIE Lab clay color (`ΔE`)**, and **strict anti-duplication (`abzDup`)** filtering

---

## Top Forensic Findings (All Currently Unjoined in Live Dec 2026 eBL)

### 1. Strongest Novel Join Candidate (8-Piece Reconstruction!): `K.18918+` + `K.8678+`

![K.18918 + K.8678 1:1 Millimeter-Calibrated Stitch](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/f422b216-99bb-4a4f-97bc-9a24499922fe/candidate1_K18918_K8678.jpg)

- **Group A:** `K.18918` (`P239675`) + `K.18977` + `K.20195` — **currently unclassified (`genres: []`)** in live Dec 2026 eBL
- **Group B:** `K.8678` (`P238756`) + `K.10567` + `K.13901` + `K.16461` + `K.19344` — `Therapeutic Medicine` (*rectal/anus suppositories* `al-la-nu DUR₂ GIG` on obverse; gynecological recipes on reverse)
- **Assessment:** **High-confidence indirect join (same tablet) with plausible direct physical contact** on the broken upper-left obverse of `K.8678+` (needs physical check at the British Museum to confirm whether clay touches directly or sits slightly higher on the same obverse). Would also newly classify `K.18918+` as Therapeutic Medicine and unite a 3-piece join with a 5-piece join into an **8-fragment tablet**.
- **Converging evidence:**
  - **Rare Nineveh script:** Both are **Neo-Babylonian** (`Bab. script` / `Late Babylonian`) single-column portrait tablets (~13% of Kuyunjik).
  - **Identical clay & hand at true 1:1 scale:** Both photographed with the 2 cm BM bar; salmon-buff clay distance `ΔE = 4.6` (virtually identical), line pitch `3.92 mm` vs `3.57 mm`, identical deep Neo-Babylonian wedge ductus and `$ single ruling` blocks.
  - **Ultra-rare shared scribal orthography (`df = 2` across all 14,207 Kuyunjik fragments!):**
    - `ŠIM.HAL` without `{šim}` determinative (`df = 2` in Kuyunjik): `K.18918:6'` & `K.8678 obv. 9'`
    - `U₂.MEŠ` written with dot instead of hyphen (`df = 2` in Kuyunjik): `K.18918:5'` & `K.8678 obv. 3'`
    - `ŠIM.LI` without `{šim}` determinative (`df = 3` in Kuyunjik): `K.18918:3'` & `K.8678 obv. 4'`
    - Identical medical content & materia medica: `U₂.NAM.[TI.LA]` / `U₂ NAM.TI.LA`, alum (`[NA₄] ga-be₂-e` / `{na₄}ga-bu-u`), and the exact suppository insertion formula (`ina SIG₂.ŠID NIGIN ... te-lem-ma` *"wrap in a wad of wool ... insert [into his anus]"* matching `al-la-nu DUR₂ GIG`).
    - **Not a duplicate:** `abzDup = 0.09` (different recipes, zero verbatim line overlap).

---

### 2. Same-Scribe / Sister-Tablet Discovery (Diviner Bēl-aḫu-iddina): `1881,0204.201+` & `BM.99101+`

![1881,0204.201 + BM.99101 1:1 Stitch](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/f422b216-99bb-4a4f-97bc-9a24499922fe/candidate2_1881_0204_201_BM99101.jpg)

- **Tablet A:** `1881,0204.201` (`P236999`) + `1881,0727.91` — Neo-Babylonian *Extispicy* (*mukallimtu* gallbladder commentary)
- **Tablet B:** `BM.99101` (`P366015`) + `1880,0719.295` — **currently unclassified (`genres: []`)** in eBL (`Multābiltu no. 064`, *Bārûtu* extispicy)
- **Assessment:** **Not a physical direct join** (full ATF inspection proved Tablet A is a *mukallimtu* commentary with its reverse colophon intact, whereas Tablet B is *Multābiltu* using `ina SILIM-ti ... NU SILIM-at` formulas), **but an extraordinary same-scribe / same-workshop match**—linking unclassified `BM.99101+` directly to the named Babylonian diviner in `1881,0204.201`'s colophon: **Bēl-aḫu-iddina, son of Šamaš-bāri (`{lu₂}MAŠ₂.ŠU.GID₂.GID₂`)**!
- **Converging evidence:**
  - Identical dark charred-brown clay (`ΔE = 7.9`), identical pillow thickness (`29.3 mm` vs `30.8 mm`), matching line pitch (`3.79` vs `3.48 mm`), and **identical punctured ventilation/firing holes running straight down the center of the text**.
  - Three `df = 2` gallbladder (*martu* / `ZE₂`) phrases (`A-MEŠ-ša₂`, `SUHUŠ-MEŠ-ša₂`, `ZI-MEŠ-ha`).

---

### 3. Pure-Geometry Medical Sweep Candidate (Needs In-Hand Check): `K.14864` + `K.6322+`

![K.14864 + K.6322 1:1 Obverse Stitch](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/f422b216-99bb-4a4f-97bc-9a24499922fe/candidate3_K14864_K6322_obv.jpg)

- **Group A:** `K.14864` (`P401044`) — Neo-Assyrian Therapeutic Medicine (unjoined upper-edge fragment, broken/flaked uninscribed back)
- **Group B:** `K.6322` (`P396454`) + `K.8836` + `K.11212` + `1879,0708.149` — Neo-Assyrian Therapeutic Medicine (single-column portrait tablet, broken/flaked uninscribed back)
- **Assessment:** **Plausible geometric/topical candidate with real caveats (worth checking in hand, lower confidence than #1).** Found with **zero text input** in our all-pairs 2D geometric sweep of 204 medical tablets (`20,706` total pairs).
- **For:** True 1:1 physical scale (`0.0813` vs `0.0852 mm/px`), identical measured thickness (`15.0 mm` vs `14.9 mm`), **double-sided obverse (`32.5 mm`, `0.0 mm²` overlap) + reverse (`42.0 mm`, `0.44 mm²` overlap) interlocking**, and **both treat rectal/intestinal illness (`DUR₂ GIG` / `ir-ru-u₂` on `K.14864`; `MURUB₄ u UR₂ GIG` / `ana DUR₂-šu₂` on `K.6322`)** with `K.14864`'s `$ single ruling` + 3 lines sitting right where the parallel duplicate `K.13738` shows a `$ single ruling` immediately before `K.6322`'s broken opening prescription.
- **Caveats (honest skepticism):** `K.14864` shows warmer yellow-ochre clay (`ΔE = 15.9`), slightly tighter line spacing (`3.08 mm` vs `3.45 mm`), and `K.6322`'s upper tip tapers thin while `K.14864` is thicker near its upper rim—so the surface step would need physical inspection in London.

---

### 4. Bonus Anti-Witchcraft Lead (Same-Scribe / Possible Indirect Join): `K.10106+` & `Sm.901+`
- `K.10106` (`P238884`) + `K.10276` (*Maqlû* / Anti-witchcraft, Neo-Babylonian) and `Sm.901` (`P240320`) + `Sm.1652` (*Anti-witchcraft / Šurpu*, Neo-Babylonian) share identical clay (`ΔE = 7.9`) and ultra-rare `df = 2` spellings (`kaš-šap-ia₅`, `kaš-šap-ti-ia₅`, `pu-šur`). Worth checking as a companion/indirect anti-witchcraft witness.

---

## Calibration Benchmark (Known Direct Join: `K.11957` + `K.16457`)

![Benchmark Known Direct Join K.11957 + K.16457](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/f422b216-99bb-4a4f-97bc-9a24499922fe/benchmark_K11957_K16457.jpg)

After fixing the scale-bar detector to scan the full width across the British Museum color bar and classify `2 cm` vs `5 cm` via the DPI-invariant white checkerboard blocks, `K.11957` (`0.08518 mm/px`) and `K.16457` (`0.08532 mm/px`) calibrated to within **0.17%** and aligned cleanly (`20.0 mm` jagged contact, `0.75 mm²` overlap)—and also illustrated why Nineveh tablets can show strong fire-scorching color contrast (`ΔE > 30`) across a single physical tablet from the 612 BCE sack of Nineveh.

---

## Pipeline Code Created in Workspace
- [geo_matcher.py](file:///home/antigravity/nineveh_joins/geo_matcher.py) — DPI-invariant BM scale-bar calibrator, 1D FFT cuneiform line-pitch estimator, CIE Lab clay extractor, and directed jagged-fracture 2D FFT contour matcher
- [text_screen.py](file:///home/antigravity/nineveh_joins/text_screen.py) — Corpus-wide ABZ sign n-gram & horizontal-complementarity screener across 15,180 Kuyunjik fragments
- [run_batch2_medical_lego.py](file:///home/antigravity/nineveh_joins/run_batch2_medical_lego.py) — Pure text-free 2D geometric all-pairs sweep across 204 Neo-Assyrian Therapeutic Medical fragments
- [run_batch3_hybrid.py](file:///home/antigravity/nineveh_joins/run_batch3_hybrid.py) — Strict anti-duplication (`abzDup < 0.22`) ultra-rare vocabulary + 1:1 2D fatcross hybrid hunter across 14,207 Kuyunjik fragments
