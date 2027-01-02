# Lessons Learned — Engineering Post-Mortem (v1.0 → Precision v8.2)

> **Corrected January 2027.** This document is the original post-mortem. Its engineering lessons still hold, but its accuracy figures and discovery claims are superseded. Section 6 adds what the January 2027 review found. Current figures are in the [README](../README.md) and `results/`; the current status of every pair is in the [catalogue](../archive/docs/DISCOVERIES_CATALOG.md).

> **Purpose:** This document is a brutally honest log of every failure mode, silent bug, false-positive trap, and process mistake we uncovered while building and auditing this cuneiform join engine. Read this before writing a single line of v9 / Indirect-Join code.

---

## 1. The 8 Critical Bugs We Caught & Fixed (v8.0 → v8.2)

When our v8.0 automated audit purged 18 of 27 Nineveh models (`27 → 9`), the user noticed our flagship **8-piece join (`NJ-NB-0186`: `K.18918+` + `K.8678+`)** had vanished. Investigating *why* exposed **7 code/calibration bugs** plus **1 process bug**—and proved that automated gates MUST be calibrated against real ground-truth joins (`BENCH-01`) and visually audited on 3× seam close-ups.

### Bug #1: Unbounded White-Balance Blowup (`wb_gains`)
- **What happened:** `audit_nineveh_27_precision_v8.py` multiplied obverse pixels unconditionally by `wb_gains` from the black-and-white BM scale-bar detector (`detect_bm_bar_and_calibrate`). When a scale bar was shadowed or partially cropped, `wb_gains` exploded, inflating `NJ-NB-0186` from raw **`Δab = 2.2, ΔL* = 3`** to fake **`Δab = 11.7, ΔL* = 35`** and falsely purging our strongest 8-piece join.
- **Fix:** Always compute **both** raw CIE-Lab and bounded-WB (`wb_gains` clipped to `[0.85, 1.22]`) CIE-Lab, and take `min(raw, bounded_wb)` for `Δab`, `ΔL*`, and `ΔE`.

### Bug #2: Multi-Column & Eroded-Margin Line Pitch (`h_mm / obv_lines`)
- **What happened:** Computing millimeter line pitch as `h_mm / total_obv_lines` broke in two ways:
  1. Multi-column tablets summed lines across all `@column`s (e.g., 2 columns doubled `obv_lines`, halving apparent pitch).
  2. Shards with eroded/blank clay margins (like real BM join `BENCH-01`: `K.11957` is `44.4 mm` tall with only 8 surviving lines in the middle, while `K.16457` is `19 mm` tall with 11 lines) got fake **`2.41×` pitch clashes**!
- **Fix:**
  1. Parse `@column`-aware maximum single-column line count (`parse_atf_col_and_breaks`) + inscribed Sobel-row height (`compute_inscribed_height_mm`).
  2. **Much better:** Measure **visual autocorrelation row pitch directly on the cuneiform wedges** (`_visual_pitch_mm` in `engine/v8_precision/run_nineveh_v82_deep_resweep.py`), taking the fundamental peak in `[2.0, 8.5 mm]` (guarding `top_h > 0.03`!). On `BENCH-01`, visual autocorrelation immediately dropped the fake `2.26×` clash straight down to **`1.17×`** (`3.00 vs 3.50 mm`).

### Bug #3: Scorch-Dragged Global Median `L*` (612 BCE Nineveh Fire Destruction)
- **What happened:** Nineveh burned in **612 BCE**. Many real joining shards (including ground-truth `BENCH-01` and `NJ-V7-03`: `K.5302 + K.7613`) have localized black fire-scorch patches on one half or one face. Taking global `20–85th` percentile `L*` let black soot drag down clay lightness, falsely purging `NJ-V7-03` (`dL = 59`) even though its unscorched left half matches `K.5302` (`Δab = 2.8`) and its black scorch matches `K.5302`'s reverse!
- **Fix:** Sample **`55–85th` percentile `L*`** (unscorched clay surface), AND use a coupled hue-lightness rule: allow `ΔL*` up to `38` **only** when clay chromaticity is near-identical (`Δab ≤ 4.5`), while keeping `ΔL* ≤ 24` otherwise. Charcoal-to-cream fakes (`ΔL* = 48–62, Δab ≥ 10`) still die instantly.

### Bug #4: Coarse 27-Point Slide Grid + `0.35 mm` Pullback + Missing Micro-Y Row Phase
- **What happened:**
  1. `solve_precision_jigsaw` searched only 27 coarse slide steps (~2.5–4 mm), pruned early via a noisy 1D binned proxy, and pulled overlapping polygons apart in `0.35 mm` steps. That inflated `GAP_RMS` across 165 cross-museum pairs (`median 0.863 mm`) and even failed `BENCH-01` (`0.79–0.86 mm`).
  2. `measure_row_alignment` never rotated shard B's Sobel map by `ang_b` and never searched micro-Y phase offsets `Δy ∈ [-1.5, +1.5 mm]`, so a 1.7 mm contour quantization offset turned aligned rows 180° out of phase (`corr = -0.35` on `NJ-15K-030`!).
  3. **Subtle geometry truth:** Even on a *true* physical BM join (`BENCH-01`), chipped fracture bevels + `0.8 mm` discrete contour sampling put true silhouette-to-silhouette `RMS` inside a `1.35 mm` contact band at **`0.50–0.80 mm`**, NOT `< 0.50 mm`. Setting a hard gate at `0.65 mm` literally rejected `BENCH-01` (`0.79 mm`) and 5 of our 7 real direct joins!
- **Fix:** 2-stage coarse-to-fine solver (`35` coarse slides → top 6 basins refined at `0.25 mm` slide, `0.5°` angle, `0.10 mm` pullback, `3 px/mm` raster), rotation-aware `±1.5 mm` micro-Y row-phase search, and `RMS ≤ 0.82 mm` calibrated to `BENCH-01`.

### Bug #5: Missing Intact-Rim Guard in Nineveh Audit
- **What happened:** Searching all 4 edge modes (`H_AB, H_BA, V_AB, V_BA`) unconditionally let smooth rounded intact tablet rims—some literally bearing museum ink catalog numbers (`Th. 1905 4-9 131`, `Rm. 543`, `A 31`)—get jammed against broken shards.
- **Fix:** Filter allowed edge modes by ATF broken-edge flags (`tb, bb, lb, rb`) and flag `INTACT_RIM` when neither opposing edge is marked broken. *(Future v9 improvement: add a direct visual bevel/rim classifier on the edge strip, since ATF occasionally omits broken-edge markers or marks a rim ambiguously.)*

### Bug #6: Loose BM Scale-Bar Tolerance (`0.65–1.55×`) vs Pre-Join Bezold Calipers!
- **What happened (TWO opposite traps!):**
  1. **Single unjoined shard drift:** On `K.6459` (`NJ-15K-030`, BM physical caliper `63.5 × 38.1 mm`), our loose tolerance `0.65–1.55×` trusted a noisy scale-bar reading that was **+39% too big (`88.5 mm`)**, bloating `K.6459` in 3D and giving it a fake `1.49×` pitch clash (true calibrated pitch vs `DT.223` = **`1.07×`**!).
  2. **Multi-piece joined photo trap:** On `K.3903` (`NJ-V8-01`), the museum ID in `kuyunjik.sqlite` lacked a trailing `+` even though the BM photo showed the 1891 two-piece join `K.3903 + K.11554` (`83.8 mm` via BM scale bar)! Clamping that photo to Bezold's 1889 *pre-join* single-piece caliper (`66.6 mm`) shrank `K.3903+K.11554` by 25%!
- **Rule going forward:** Tighten BM caliper override to **`0.88–1.14×` ONLY when the fragment has `joins == []` in live eBL**! If the fragment is already part of an existing physical join (check `len(ebl['joins']) > 1`, NOT just `fid.endswith('+')`!), trust the BM scale bar!

### Bug #7: Cross-Museum DPI Calibration & Memory/Pickling OOMs
- **DPI Discovery:** On CDLI, **Penn Museum (`CBS`) scans are `600 DPI`**, whereas **Hilprecht Jena (`HS`), Chicago OIM, Istanbul, and Louvre are `300 DPI`**. Ignoring embedded JPEG DPI headers (`PIL Image.open().info['dpi']`) makes Penn shards appear **2× gigantic** next to Jena shards!
- **OOM Trap:** Holding `1,200+` full `740×740` RGB arrays in RAM and passing them via `ProcessPoolExecutor.map()` pickles hundreds of MB across pipes and triggers Linux SIGKILL (`exit code -1`).
- **Fix:** Store lean `4 px/mm` `uint8` gradient + contour dicts in a checkpointed pickle cache, share read-only via fork (`_TABS`), pass only tiny `(idx, it)` tuples to workers, and reload `6 px/mm` RGB **only** for the top 24 proof plates.

### Bug #8: Process Failure (Purging Before 100% Visual Inspection)
- **What happened:** Purging 18/27 models solely from automated failure flags falsely discarded 4 real models (`NJ-NB-0186`, `NJ-15K-030`, `NJ-V7-03`, `NJ-V7-07`), kept 1 off-color mismatch (`NJ-V7-04`), and misclassified same-scribe sister tablet `NJ-NB-0183` as a direct touching join.
- **Iron Rule:** **NEVER add or purge a shortlisted candidate without inspecting its 3-panel zoomed seam proof plate (`1:1 Obverse | 3× Seam Close-Up | 1:1 flipV Reverse`) AND reading its full ATF.**

---

## 2. Recall Blind Spots Uncovered on 60 Ground-Truth BM Joins

Auditing our `60` verified post-CDLI separate-photo BM joins (`results/real_separate_photo_joins.json`) revealed four concrete Stage-1 blind spots that v7.0 missed:
1. **`6 / 60` (`10.0%`)** of real BM joins include a **tiny 2–3 line shard** (`n_lines ∈ {2, 3}`) — 100% excluded by `WHERE n_lines >= 4`.
2. **`3 / 60` (`5.0%`)** of real BM joins are **cross-script** (`Neo-Assyrian` ↔ `Neo-Babylonian`, usually due to tiny-shard script mislabeling or colophons) — 100% excluded when cohorts were swept separately.
3. **`326`** fragments with `cdli == ""` still have live BM photos via `https://www.ebl.lmu.de/api/fragments/{fid}/photo`.
4. **`57 / 60` (`95.0%`)** share the same museum prefix, and same-excavation-basket proximity (`|numA - numB| <= 120`) directly caught real 2026 BM joins (`K.12876+K.12877`, `K.20775+K.20870`) AND our brand-new 4-piece join `K.3903+ + K.3912+`!

Closing these 4 gaps in v8.2 more than doubled blind 2026 eBL rediscoveries (`4 → 9`).

---

## 3. Assyriological False-Positive Traps (Why Full-ATF Audit Is Mandatory)

Even after passing ALL 6 visual & geometric gates (`ΔE < 4`, `RMS < 0.65 mm`, `pitR = 1.00×`), **parallel duplicate copies** from Ashurbanipal's library STILL sneak through when:
- One copy is unilingual Sumerian and the other is bilingual Sumerian–Akkadian (interleaved Akkadian lines fool naive line-by-line duplicate vetoes: e.g., `K.9235` vs `K.4819`).
- Two copies use slightly different logograms for the same omen (`DU` vs `GUB`: e.g., `Sm.1349` vs `Sm.1946`).
- Two tablets are multi-column copies of the same canonical solar eclipse series starting at different columns (`K.2208` vs `K.2187`).
- **Takeaway for v9:** Upgrade the anti-duplicate veto to **strip Akkadian/Sumerian interleaving** and normalize common logogram synonyms (`DU`/`GUB`, `U₄`/`UD`, `{im}`/`{tum₉}`, `KAM`/`KAM@v`) before computing canonical line overlap!

---

## 4. 3D WebGL Viewer & Mobile UX Lessons (`viewer/nineveh_master_desk.html`, now in `archive/`)

1. **BM Fatcross Reverse Orientation (`flipV`, NOT `flipH`!):** Mesopotamian tablets are turned **top-over-bottom** around the horizontal X-axis. Therefore, on a BM fatcross photo, the reverse's Left is still the obverse's Left, while Top and Bottom are inverted! Mapping the reverse onto a 3D mesh with horizontal flip (`1 - u`) caused diagonal cracks on the front and back to run in *opposite* directions (`NJ-NB-0183` user catch!). Always apply **vertical flip (`flipV`)** and verify obverse-vs-`flipV`-reverse mask IoU (`≥ 0.52`)!
2. **Mobile Touch Controls:** NEVER attach global `window.addEventListener('touchmove', e => e.preventDefault(), {passive:false})` — it freezes page scrolling on phones! Keep `touch-action: none` strictly scoped to `#gl-canvas` (using Pointer Events with `setPointerCapture`), and provide dedicated on-screen **Tilt Up/Down** and **Spin Left/Right** range sliders below the canvas so single-thumb phone exploration always works smoothly.
3. **Honest Visual Geometry for Indirect Joins (`(+)`):** NEVER jam non-touching indirect/same-scribe shards together with a glowing welded seam! Always separate Tier-2 `(+)` models cleanly by an explicit **`8.0 mm` gap** with `seam_pts = []` so viewers immediately distinguish physical contact (`+`) from indirect attribution (`(+)`).

## v9 Indirect (+) / Same-Scribe (~) Lessons

- **Keep indirect separate from touching joins.** `engine/v9_indirect/` and `viewer/nineveh_indirect_desk.html` never import or modify `v8_precision` or the master desk.
- **Parallel copies (`//`) are the main source of false positives.** Pieces that share a text are often *different* tablets. Train against confirmed `//` negatives. Treat dot-variant / duplicate-exemplar notes in eBL as disqualifying.
- **Same tablet is not the same as same scribe.** A matching hand, ruling and clay with *different* text content means `(~)` same scribe, not `(+)`. Only claim `(+)` when the text continuity and physical scale fit as well.
- **Always check existing eBL joins first.** Several leads were already joined to other pieces (K.12296, K.17183, multi-piece K.15510 / K.2874 assemblies), and the hands differed once the full join was considered.
- **Scale check is mandatory.** Line height and sign size in mm must match. K.12186 / K.5963 failed on this alone.
- **Benchmark honestly.** OOF AUC 0.790, P@20 85% (155 `(+)` vs 222 `//`). Of 33 + 15 finalists, only 12 pairs survived visual + ATF audit.

## 5. Reproducibility & Unified Workbench UX Lessons (`viewer/nineveh_workbench.html`)

- **Photo cache determines candidate universe:** `run_indirect_expansion_v91.py` only loads fragments with an existing cached photo, and `harvest_indirect_gt.py` prioritizes cached photos. Committing `seed/photo_manifest.txt` (exact 2,883-photo list) and `seed/ebl_live_*.json` snapshots—plus centralizing all paths in `engine/jigsaw_paths.py`—made `scripts/regenerate_v9.sh` reproducible end-to-end in a fresh clone.
- **Zero external CDNs for standalone viewers:** Legacy `nineveh_master_desk.html` loaded Tailwind from CDN, which fails offline. `viewer/nineveh_workbench.html` uses 100% pure Vanilla CSS + raw WebGL so it runs offline as a single self-contained file.
- **Always verify mobile layout (`390×844`) in a real headless browser:** Two subtle mobile bugs only showed up under real viewport inspection and are now fixed:
  1. Single-row `.topbar` caused the `Inspector | All 22 Grid | Benchmarks` nav pill to occlude the `#btn-open-drawer` (`☰ Pairs`) button on narrow screens → fixed with a 2-row wrapping mobile header (`order: 3; width: 100%` on `.nav-seg`).
  2. A floating zoom pill (`position: absolute; bottom: 20px`) sat directly over the `10 mm gap` caption on 1:1 obverse plates → removed (zoom hint lives cleanly in the toolbar above the plate).
  3. Monospace `<pre>` ATF blocks inside CSS Grid require `min-width: 0; max-width: 100%; overflow-x: auto;` on both the grid track (`minmax(0, 1fr)`) and card so long lines never trigger page-level horizontal scroll.

## 6. January 2027 review

**Evidence**

- **Read the notes, not just the join list.** eBL's `joins` field lags behind its `notes`. The flagship "discovery", K.3903+ + K.3912+, was already published and cited in both notes. K.4497/K.15968 and DT.223/K.6459 had been proposed by eBL editors. `ebl_client.join_status` now checks both fields.
- **A failed lookup is not an answer.** The old code counted an API error as "unjoined". It is now `unknown`, and unknown pairs are not promoted.
- **Never draw a measurement.** Ten of fourteen 3D models showed sine waves as line-alignment charts, and several thicknesses, rank scores and line spacings were typed in. Viewer numbers now come only from `results/`.
- **Zero can mean "not measured".** The flagship's row correlation of 0.0 was the solver failing to compare rows.
- **Check who a colophon names, and which tablet it is on.** One colophon was credited to the wrong fragment, and one "same scribe" match had no colophon at all.

**Benchmarks**

- **Look for shortcuts in the test set.** In the v9 benchmark, "same museum-number prefix" alone scored AUC 0.74, close to the full model's 0.79, because positives and negatives were collected differently. The model no longer sees museum numbers, and the headline is measured on same-prefix pairs only.
- **Split by tablet, on both sides.** The old stage 1 split grouped pairs by one fragment only, so the other could appear in training.
- **Count tablets, not pairs.** One tablet supplied a quarter of the v9 positives. It is now capped at three pairs per tablet, and intervals resample whole tablets.
- **Compare with mismatched pairs.** The fitting program always returns its best fit. A good-looking gap means nothing until you know how often unrelated fragments do as well. Run `engine/measure_pairs.py calibrate`.

- **After those fixes, the v9 photo features scored at chance.** On same-prefix pairs: colour 0.49, surface patches 0.48, all photo features 0.52, text alone 0.62, the full model 0.61 (95% range 0.52–0.72). The old headline was 0.79. Six pairs selected for the test have no usable photo.
- **Look at the control.** `BENCH-01` was used to set the fitting limits, but its K.16457 photo already shows both pieces glued together. Nobody had opened the two photos side by side.

**Text**

- **Sharing a canonical line does not prove two copies.** A vertical break leaves half of every line on each piece. `is_parallel_copy` therefore needs the same *words* of the same line on both.
- **Few fragments cite line numbers.** Only about 500 in the corpus do, so that check rarely fires. None of the 223 benchmark copies has references on both sides.

**Text-only search (`engine/text_joins/`, January 2027)**

- **The old test set was ten times too small.** eBL's live join lists give 642 touching pairs in 178 tablets. Earlier versions tuned on 60. The records were fetched because earlier models had flagged those fragments, so the set may favour joins that are easy to spot.
- **Words that run across a break carry real signal, but not enough alone.** Scoring every broken line against every other put the true partner in the top 10 of 15,537 fragments for 44 of 642 pairs; chance would give about one. Yet a high score is usually wrong: above 20 there were 6 true pairs and 63 false ones.
- **Adding text similarity helps.** Of 969 fragments with a known partner, the partner came first for 60 and in the top 10 for 187. Text similarity alone gave 49 and 168, broken lines alone 27 and 128.
- **Finding a partner for one fragment is much easier than making a list of the best pairs overall.** The first corpus-wide list had none right in its top 10. Near-identical scraps of stock formulas, such as *ina NU SILIM-ti₃ SILIM-at₂*, filled it.
- **Three changes helped:** how highly each fragment ranks the other, counting only *different* lines that run on, and checking whether the right piece repeats the left. They raised the top 10 from 0 to 2 correct and the top 100 from 5 to 9. That is still poor.
- **Look at the leads by eye before trusting a filter.** Reading them side by side showed the remaining traps: litanies where every line ends alike (*...-ni-a*), lists with a fixed first column (*DIŠ ina iti-...*), and lists of stones or stars. Any two such texts seem to run on.
- **A third tablet that bridges the break is a good reading aid and poor evidence.** It seemed convincing by eye: in the known join K.18831 + K.2133, one duplicate preserves two lines straight across. But adding it to the re-ranker left the top-10 count at 187 of 969. Stock phrases are bridged by many tablets, whether or not the two pieces join.
- **The live check doubled as a blind test, and the method passed it.** None of the 81 leads involved a tablet whose joins the program knew. eBL already lists 4 of them as joins (K.12121 + K.16940, K.7137 + K.11284, K.10774 + K.10886, K.6474 + K.17130), and a note says K.15555 joins K.14469+ directly. So at least 5 of 81 are right, in line with 1 of 22 on the known joins.
- **A note that names the other piece is not always support.** eBL's note on K.9966 says it does *not* join K.8227, and K.7053 and K.18865 are noted as duplicates. The leads page prints the note's own words.
- **Use rivals as a warning.** When several fragments fit the same edge nearly as well, at most one is right. `show_leads.py` names them.
- **Text type is the easiest win.** The identifier was tested three ways: hidden labels (96% right at 0.9 confidence), museum descriptions (93% agree), and types eBL has added since the 2023 snapshot (146 of 156 agree). The third test came free from records already downloaded.
- **Old snapshots make old news look new.** Of 384 confident suggestions looked up, 156 had since been labelled by eBL. Check live before calling a label new.

**Second pass: placement and a neural model (January 2027)**

- **Placing fragments in a better preserved copy helps.** Find where each fragment sits in a third, fuller copy, then ask whether two fragments cover neighbouring parts without overlapping. Known joins among the candidates rose from 187 to 230 of 642. With 5 averaged models, the partner was in the top 10 for 199 of 969 fragments, against 185 without placement in the same run.
- **The gain is modest and mixed.** Against the previous published model, the top 10 rose from 187 to 199, but first place went from 60 to 57 and the correct pairs in the top 100 from 11 to 9. Repeated runs differ by a few fragments, so do not read much into small changes.
- **A neural network that aced artificial breaks failed on real ones.** It put the missing half first about half the time among 15,500 pieces, yet found almost no real joins. Adding it moved first place from 57 to 58 and the top 10 from 193 to 200 in the same run (`results/text_joins/neural_test.json`), so it was left out.
- **Artificial breaks must look like real ones.** One version learned a false rule, because a sign broken on one side only is common at real breaks (41% of lines) and was rare in the training data (5%). Compare such rates before training. Fixing them still did not make the model useful.
- **Use a fixed test set.** Looking up new leads in eBL adds known joins that the old search had found. Testing on them flatters the old method. The test stays at the original 642.
- **The blind check held again.** Of the first 100 new leads, eBL already joined 4: K.1748 + K.3710, K.2570 + BM.98942, K.8721 + Sm.971 and K.3240 + K.11067.
- **A perfect text fit can still be two copies.** All 13 lines of K.7048 and 1880,0719.97 complete each other with nothing repeated. At true scale the lines are 3.6 and 4.35 mm apart, and the handwriting and firing holes differ. Always look at the photos.
- **A small change in the ranking drops good leads.** Two pairs already in the app fell just below the cut, so `show_leads.py` now keeps leads from earlier runs.

## 7. Hand review and the light table (January 2027)

- **Read the scale from the file, not the picture.** The photos record a true 600 or 1500 dpi. The scale-bar reader was more than 10% out on 19% of 160 photos, because it confuses 2 cm and 5 cm bars. Every photo measurement before this fix inherited that error.
- **Correcting the scale did not rescue edge matching.** On 56 known joins against 300 mismatched pairs, 10.7% of each group passes all the limits.
- **Do not cut the scale bar out as a box.** The box sometimes clipped the fragment and left a false straight edge, or covered the clay entirely. Remove whole connected parts instead.
- **Simple facts removed a third of the leads.** Requiring the same script and the same kind of text cut 81 leads to 54, at a cost of 17 of 642 known joins.
- **Line spacing at true scale is a quick way to say no.** It ruled out nine leads whose text looked plausible. Allow about 20%: real joins vary that much. This was judged by eye and has not been tested as an automatic filter.
- **Ruled lines are evidence that does not depend on the words.** K.10834 + K.6520 is convincing because sections of 3, 2 and 3 lines meet at the same heights.
- **Look for a third tablet that has the whole phrase, when the phrase is rare.** A common phrase bridged by many tablets proves little. "za-mar li-it kal", found on one other tablet, is what makes K.6215 + K.12202 stand out.
- **Check the transliteration against the photo.** eBL skips a line on K.7907. Counting lines on the photo removed the one mismatch with K.2466.
- **Put the pieces side by side at true scale before anything else.** It took minutes, and told us more than any score.
- **Show only what is worth someone's time.** The app went from 22 pairs with long evidence tables to 9 with a sentence each.
- **The scale in the file is usually right, not always.** Of 33 photos whose 5 cm bar could be read exactly, 3 had a stored scale 1.2 to 2.5 times too large (K.5930, K.6459, K.7190). A fragment that measures 1.5 times its catalogue size is the warning sign.
- **Re-check what an old method rejected or ranked low.** At true scale, two older pairs turned out stronger than their scores: 1879,0708.246 + Rm-II.597 and DT.223 (+) K.6459. The text search had missed both, one because its phrases are rare, the other because no line runs across.
- **Ask which passage a phrase belongs to.** "Nergal will devour" and "the king ... crown" belong to one omen, which K.11330 preserves whole along with the omens before and after it. That placed Rm-II.597 even though its month name is lost.
- **For tables, count the steps.** The water-clock table changes by a fixed amount each line, so the number of lost lines can be worked out and the pieces spaced to match.
- **Unusual spellings are evidence; shared ingredients are not.** K.18918 and K.8678 share many common drugs, but only they write the sun plant as U₂.UTU.
