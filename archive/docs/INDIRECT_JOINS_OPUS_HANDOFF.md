# Handoff Blueprint for Claude: Scaling Indirect Same-Tablet (`(+)`) & Same-Scribe (`(~)`) Matching (v9.1 → v10)

> **Corrected January 2027.** This document is the original plan for a v10. Its baseline figures are superseded, and its "new discoveries" have been reclassified. Current figures are in the [README](../README.md) and `results/`; the current status of every pair is in the [catalogue](DISCOVERIES_CATALOG.md).

> **Origin:** *"Is there any way we can analyze better for shards that are not joined [touching] but look like they are from the same tablet? We seem to have found four or five with high confidence. Can we do better with a different analytical approach—without too many false positives?"*

---

## 0. Current Baseline Already Implemented (Improve Anything You Can!)

The **Precision v9.0 / v9.1** baseline is already built, benchmarked, audited, and integrated into the unified workbench (`CLAUDE.md` has the quick commands). You don't have to start from zero — and if you see a way to improve any existing stage, feel free to refactor or replace it:

| Component | Status | File / Output | Key Result |
|---|---|---|---|
| **Ground-Truth Benchmark** | **DONE** | `engine/v9_indirect/harvest_indirect_gt.py` → `results/v9_indirect/indirect_gt_benchmark.json` | `155` confirmed eBL `(+)` indirect joins vs `222` confirmed parallel copies (`//`) |
| **Scale-Locked CPU Visual Fingerprint** | **DONE** | `engine/v9_indirect/scribe_fingerprint_v9.py` | `6.0 px/mm` interior 24-D Gabor + clay-temper patches, unscorched `55–85th` `L*`, `flipV` reverse, firing-hole cue |
| **Strict 5-Fold GroupKFold Classifier** | **DONE** | `engine/v9_indirect/train_benchmark_indirect_v9.py` → `results/v9_indirect/v9_indirect_benchmark_metrics.json` | **`OOF AUC = 0.7897`**, **`AP = 0.7132`**, **`P@20 = 85.0%`**, **`P@40 = 80.0%`** (within-fold Fisher/LDA patch whitening + LR/Monotone-HGB blend) |
| **v9.0 & v9.1 Sweeps + Visual/ATF Audit** | **DONE** | `run_indirect_sweep_v9.py`, `run_indirect_expansion_v91.py` → `results/v9_indirect/v9_curated_indirect_12.json` | **3 brand-new `(+)`** (`1879,0708.301/70`, `K.17448/20240`, `K.18245/18304`) + **5 brand-new `(~)`** (`K.2131+/2278`, `K.2907/2920+`, `K.2346/8900`, `K.2236+/2342+`, `K.24/58`) + 4 existing Tier-2 |
| **Reproducible Repo & Data Pipeline** | **DONE** | `engine/jigsaw_paths.py`, `scripts/regenerate_v9.sh`, `seed/photo_manifest.txt` | Fresh-clone 7-stage rebuild verified end-to-end; zero hardcoded paths |
| **Unified Zero-CDN Workbench UI** | **DONE** | `engine/build_unified_workbench.py` → `viewer/nineveh_workbench.html` (`viewer/index.html`) | All **22 unique pairs** (Direct `+` 3D + Indirect `(+)` 1:1/4× + Scribe `(~)` + Benchmarks) in one searchable master-detail app, desktop & mobile verified |

**Your mission in v10:** push the indirect visual & canonical engine from our CPU Gabor baseline (**`AUC = 0.790`**, **`2,662`** photo-ready shards) to **`AUC ≥ 0.88`** across **all `15,375` Kuyunjik fragments** (unlocking zero-text-overlap & `Obverse ↔ Reverse` indirect joins) and deepen the unified workbench UX.

---

## 1. Why Indirect Joins (`(+)`) Are Fundamentally Different from Direct Joins (`+`)

In our v8.2 engine, **touching direct joins (`+`)** rely on **broken-edge contour interlock** (~20–30 bits of geometric specificity) plus **cross-seam row laser alignment**. When two shards come from the **same tablet without physically touching** (e.g., separated by a missing 20 mm middle strip, or belonging to `Col. i` vs `Col. iii`, or `Obverse` vs `Reverse`):

1. **You lose contour interlock completely** — running `solve_precision_jigsaw` on indirect joins is actively harmful (it either rejects real indirect joins or jams unrelated edges together).
2. **Naive text similarity gets swamped by Parallel Copies (~95% false-positive rate!)** — Ashurbanipal's Library contained **3 to 15 duplicate manuscripts** of *Enūma Anu Enlil*, *Gilgamesh*, *Lugal-e*, *Šumma Ālu*, *Maqlû*, and Royal Annals. Two shards from *different copies* of the same canonical text share huge vocabulary and often even similar beige clay!
3. **Same-Scribe (`(~)`) ≠ Same-Tablet (`(+)`)** — Even with matching hand, clay, firing holes, and pitch (`1.00×`), two fragments may come from *companion tablets* written by the same scribe (e.g., `K.2131+` and `K.2278` by the son of *Lūṣa-ina-nūr-marduk*). Always separate `(+)` from `(~)` using text continuity, colophons, and physical scale.

---

## 2. The 4-Pillar Upgrade Architecture (v9.1 Baseline → v10 Target)

Our v9.0/v9.1 engine already validates that combining physical scribe-hand cues with anti-duplicate text constraints separates `(+)` from `//` (`P@20 = 85%`), but the standalone patch channel is still handcrafted 24-D Gabor/Lab (`patches_only AUC = 0.579`). Here are the four concrete upgrades to reach **`OOF AUC ≥ 0.88`**:

### Pillar 1: Self-Supervised Same-Tablet Visual Fingerprinting (The Biggest Unused Signal!)
Our v8.2 engine only summarizes clay with 4 scalar numbers (`L*, a*, b*, grain_std`). That cannot distinguish two tan Neo-Assyrian tablets written by *different scribes* with slightly different stylus angles, clay inclusions, firing patina, and wedge proportions.

**The Breakthrough Idea (Zero Manual Labels Needed!):**
We already have **15,000+ calibrated 1:1 BM tablet photos (`6 px/mm`)**. Every single tablet is its own self-supervised training example!
- **Training Data (Free, Massive, 100% Scale-Locked at `6.0 px/mm`):**
  - **Positive pairs `(p1, p2)`:** Two **non-overlapping `16×16 mm` (`96×96 px`) interior patches** cropped from **different regions of the SAME tablet** (e.g., upper-left obverse vs lower-right obverse, AND obverse-to-`flipV`-reverse pairs!).
  - **Hard negative pairs `(p1, n)`:** One `16×16 mm` patch from tablet $A$ and one `16×16 mm` patch from a **different tablet $B$ of the EXACT SAME script, genre, and similar global `CIE-Lab` color** (`Δab < 6`)!
- **Model:** Fine-tune a lightweight pretrained vision backbone (**DINOv2 ViT-S/14** or **ConvNeXt-Tiny / ResNet-34** with frozen early layers + L2-normalized 256-D projection head) using **SupCon / Multi-Similarity / InfoNCE contrastive loss** with heavy illumination/exposure jitter (so 612 BCE soot & BM studio lighting drift are learned as *invariances*, while **stylus bevel angle, wedge head/tail aspect ratio, ruling-line thickness, clay mineral temper, mica/chaff pitting, and micro-ductus** become the discriminant!).
- **Inference for Fragment Pair `(A, B)`:**
  - Extract $M$ non-overlapping `16×16 mm` patches from $A$ and $N$ patches from $B$ (at exact `6.0 px/mm` 1:1 physical scale — **never resize shards to a fixed square, or you destroy wedge-size fingerprinting!!**).
  - Compute the **Chamfer / Top-3 Patch Cosine Similarity** (`S_obv_patch`) on obverses AND separately on `flipV` reverses (`S_rev_patch`, capturing uninscribed back curvature, clay inclusions, and burnishing!).
  - **Why this crushes false positives:** Even if two tablets are *different copies* of *Enūma Anu Enlil 17* in similar tan clay, two different scribes do **not** press identical wedge angles, ruling depths, and clay temper into the exact same wet clay lump!

### Pillar 2: Canonical Coordinate Disjoint-Span & Recension Exclusion
Instead of vague TF-IDF overlap, map fragments onto **canonical composition coordinates** (using eBL's composite text indices / `// L` lines already embedded inside `kuyunjik.sqlite` ATF `#note:` and `//` tags!):
- **Hard Rule 1 (Zero Line Overlap):** If fragment $A$ maps to canonical composition $C$ lines $[a_1, a_2]$ and fragment $B$ maps to $[b_1, b_2]$:
  - If $[a_1, a_2] \cap [b_1, b_2] \neq \emptyset$ → **IMMEDIATE PARALLEL-COPY VETO** (same tablet cannot contain the same line twice!).
  - **Important Bug Fix from v8.2:** Upgrade the ATF duplicate detector to strip bilingual Sum/Akk interleaving and normalize orthographic variants (`DU`/`GUB`, `U₄`/`UD`, `{im}`/`{tum₉}`, `KAM`/`KAM@v`) BEFORE checking overlap (which would have auto-caught all 5 parallel copies we had to reject manually in v8.2!).
- **Hard Rule 2 (Physical Line-Gap & Column Compatibility):**
  - Given measured `visual_pitch_mm` ($p \approx 2.5\text{–}4.5\text{ mm/line}$) and typical tablet height ($H \in [80, 260\text{ mm}]$):
  - Compute exact missing line gap $\Delta L = b_1 - a_2$.
  - On a single-column tablet, $A$ (top) and $B$ (bottom) must satisfy $\Delta L \cdot p + h_A + h_B \le 280\text{ mm}$ (or wrap plausibly across `Obverse → Reverse` or `Col. i → Col. ii/iii`!).
  - Bonus signal: **Same-Recension Marker** (both fragments preserve the same rare variant reading or Ashurbanipal colophon type `a/b/c/d`!).

### Pillar 3: Physical Tablet-Manifold & Format Consistency (Non-Touching Geometry)
Even when two shards don't touch, they are samples from **one continuous 3D clay pillow**:
1. **Exact 1:1 Wedge Pitch + Ruling Cadence:** Visual autocorrelation row pitch ratio `≤ 1.12×` (tighter than direct joins!), PLUS matching **horizontal ruling density** (double rulings vs single rulings vs unruled) and **column divider width** (if multi-column).
2. **Firing-Hole Detector (Hough / Blob Detector):** Many Neo-Assyrian and Neo-Babylonian library tablets (e.g., `NJ-NB-0183`, `NJ-V8-02`) have characteristic circular firing holes (`1.2–2.5 mm` diameter). Matching firing-hole presence + hole diameter + grid spacing is a massive same-tablet signal; firing holes on one shard and none on a large surface of the other is a strong negative!
3. **Reverse Surface State Classifier (`inscribed` vs `rough_broken_core` vs `smooth_blank_back` vs `vitrified`):** If shard $A$ is a thin obverse flake with a rough broken-off core reverse, it cannot be paired as a flat full-thickness reverse match against a full-thickness tablet with inscribed reverse—unless thickness sums stay within `[12, 38 mm]`!
4. **Caliper Thickness & Cross-Sectional Compatibility:** Full-thickness shards must satisfy `|th_A - th_B| ≤ 3.5 mm` (accounting for lenticular center-to-edge taper: center shards are 2–4 mm thicker than rim shards!).

### Pillar 4: Scribal Orthography + Excavation-Lot Prior
- **Scribal Orthography Fingerprint (Independent of Content!):**
  - Even when two pieces of the same tablet have **zero topic overlap**, the same scribe consistently prefers the same sign variants (`šá` vs `ša`, `u` vs `ù`, `MEŠ` vs `ME`, `DIŠ` indentation, `:` Glossenkeil usage, `($___$)` two-line wrap indentation, `KAM` vs `KAM@v`).
  - Extract a **content-independent 64-D orthography ratio vector** per fragment and measure cosine similarity (weighted by shared active orthographic choices!).
- **Museum Excavation-Lot Prior:** As our 60-join benchmark proved (`95%` same prefix; `K.3903/3912`, `K.18736/18679`, `K.19347/19319`, `1883,0118.736/810`), same registration basket (`|numA - numB| ≤ 150`) is a legitimate weak prior (never a hard filter, ~1.2×–2× Bayes boost).

---

## 3. Existing Ground-Truth Benchmark & v10 Targets

We already have a working benchmark at [`results/v9_indirect/indirect_gt_benchmark.json`](../results/v9_indirect/indirect_gt_benchmark.json) (`engine/v9_indirect/harvest_indirect_gt.py`) with `155` confirmed eBL `(+)` pairs vs `222` confirmed parallel-copy (`//`) negatives — feel free to reuse, expand, or refine it:

1. **Expand GT coverage (optional quick win):** Fetching photos for the remaining Kuyunjik shards (beyond the 2,883 in `seed/photo_manifest.txt`) automatically unlocks additional confirmed eBL `(+)` pairs already indexed in `ebl_fragments.json` and multi-group live eBL `joins` arrays (e.g., `joins = [[K.2208, K.9434, Rm-II.136], [1879,0708.330]]`).
2. **Keep strict 5-Fold `GroupKFold` (zero shard leakage):** Group by connected tablet/join-group and fit all scalers, PCA/LDA whiteners, and contrastive heads inside each training fold.
3. **v10 Target Metrics (building on v9.0's `OOF AUC = 0.7897 / AP = 0.7132 / P@20 = 85.0%`):**
   - Standalone visual patch channel (`S_obv_patch + S_rev_patch`): improve on v9.0's `0.579` → target **`≥ 0.78`**.
   - Full ensemble on Indirect GT vs Parallel-Copy (`//`) Hard Negatives: improve on v9.0's `0.790` → target **`OOF AUC ≥ 0.88`**, **`P@20 ≥ 0.90`**, **`P@40 ≥ 0.85`**.
4. **Forensic Proof Plates & Workbench Integration:**
   - Visually checking 3-panel proof plates (1:1 Obverse with `10 mm` gap, 4× Scribe & Clay Loupe, 1:1 `flipV` Reverse) alongside full ATF caught most false positives in v9.
   - New approved pairs can be added to `engine/v9_indirect/build_indirect_desk_v9.py` (keeping `(+)` and `(~)` clearly labeled), then rebuilt with `python3 engine/build_unified_workbench.py` to refresh `viewer/nineveh_workbench.html`.

---

## 4. Suggested v10 Sprints for Claude

1. **Sprint 1 — Self-Supervised Vision Patch Encoder (`AUC 0.579 → ≥ 0.78` on visual patches alone):**
   - Start from `engine/v9_indirect/scribe_fingerprint_v9.py` (keeping `6.0 px/mm` physical scale and the `joins == []` caliper rule in mind).
   - Fine-tune **DINOv2 ViT-S/14** (or **ConvNeXt-Tiny**) with frozen early layers + L2-normalized 256-D projection head using SupCon / InfoNCE loss on same-tablet `96×96 px` (`16×16 mm`) interior patches vs same-script/same-genre/same-color (`Δab < 6`) different-tablet patches with strong illumination/soot jitter.
   - Drop the new patch embeddings into `train_benchmark_indirect_v9.py` and measure strict 5-fold GroupKFold gain.
2. **Sprint 2 — Canonical eBL Coordinate & Upgraded Bilingual/Logogram Anti-Duplicate Veto:**
   - Upgrade `dot_norm_lines` in `run_indirect_expansion_v91.py` to strip bilingual Sum/Akk interleaving and normalize logogram synonyms (`DU/GUB`, `U₄/UD`, `{im}/{tum₉}`, `KAM/KAM@v`).
   - Parse eBL `// L` / composite-text line coordinates to catch parallel overlaps and verify physically plausible line gaps (`ΔL · pitch_mm + h_A + h_B ≤ 280 mm` or column/obv→rev wrap).
3. **Sprint 3 — Full 15,375-Shard Photo Index & ANN Pure-Visual Retrieval:**
   - Expand photo cache beyond the `2,883` photos in `seed/photo_manifest.txt` (`scripts/fetch_photos.py --all --min-lines 2`) and build a FAISS/HNSW index over `6.0 px/mm` shard patch embeddings.
   - Run a **zero-text-overlap** same-tablet discovery sweep (unlocking `Obverse ↔ Reverse`, `Col. i ↔ Col. iii`, and untransliterated fragments).
4. **Sprint 4 — Visual Rim/Bevel + Reverse-State Classifiers & Workbench UX Polish:**
   - Add a visual bevel/rim classifier to `v8_precision` (hardening Gate 6 beyond ATF break flags) and a 4-class reverse-surface classifier (`inscribed` / `rough_core` / `smooth_blank` / `vitrified`) + explicit firing-hole spacing to `v9_indirect`.
   - Enhance `engine/build_unified_workbench.py` with: (a) synchronized hover/touch magnifying loupe over 1:1 plates, (b) multi-fragment cluster/triad grouping (e.g., `K.2131+ / K.2278 / K.2326` and `K.24 / K.58 / K.193`), and (c) direct JSON loading so the unified workbench doesn't scrape legacy HTMLs.

---

## 5. Key Domain Pitfalls to Watch Out For

- **Multi-piece joined BM photos:** Clamping already-joined photos (`len(ebl['joins']) > 1`) to 1889 Bezold single-piece calipers distorts physical scale — trust the BM scale bar when `joins` is non-empty.
- **White-balance gain blowups:** Shadowed scale bars can distort `wb_gains`; taking `min(raw, bounded_wb)` with gains clipped to `[0.85, 1.22]` prevented false clay-color rejections.
- **612 BCE fire scorch:** Sampling unscorched clay at `55–85th` pct `L*` avoids soot-dragged false negatives seen with `20–85th` pct.
- **BM reverse orientation:** Tablets tumble top-over-bottom, so BM fatcross reverses use `flipV` (vertical flip), not `flipH`.
- **Honest gap for indirect/same-scribe pairs:** Separating `(+)` and `(~)` pairs by an explicit `8–10 mm` gap (`seam_pts = []`) clearly distinguishes them from physical touching joins (`+`).
- **Same-scribe `(~)` vs same-tablet `(+)`:** Keep these labels distinct, and cross-check zoomed proof plates + full ATF + live eBL `joins`/`notes` before finalizing new discoveries.
- **Clean code separation:** Keeping `engine/v8_precision/` and `engine/v9_indirect/` decoupled in code while merging their outputs in `engine/build_unified_workbench.py` (`viewer/nineveh_workbench.html`, zero external CDN) has worked well — improve either layer freely!
