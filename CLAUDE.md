# CLAUDE.md — Engineering & Research Guide for Claude

This repository is a computational Assyriology workbench for finding unjoined cuneiform tablet fragments in the Nineveh / Kuyunjik Collection (British Museum) and cross-museum collections.

Read this file first, then [`docs/LESSONS_LEARNED.md`](docs/LESSONS_LEARNED.md) and [`docs/INDIRECT_JOINS_OPUS_HANDOFF.md`](docs/INDIRECT_JOINS_OPUS_HANDOFF.md) before modifying any engine or UI code.

---

## 1. Current State (Already Built — Improve Freely!)

Everything below is already implemented, tested, and verified on `main`, so you don't need to start from scratch — **but if you spot a better approach or way to improve any part of it, feel free to refactor or upgrade it**:

1. **Direct Touching-Join Engine (`+`) — Precision v8.2 (`engine/v8_precision/`):**
   - 118.1M-pair Nineveh sweep (15,371 fragments, `n_lines >= 2`, NA + NB unified, 4 retrieval channels) + 6-gate sub-mm jigsaw forensics (`OOF AUC = 0.9167`, `R@3000 = 67.9%`, 9 blind live-eBL rediscoveries).
   - 14 verified 3D WebGL models (9 Tier-1 Direct `+`, 4 Tier-2 Honest-Gap Indirect/Scribe, 1 Ground-Truth Control `BENCH-01`).
2. **Separate Indirect Same-Tablet (`(+)`) & Same-Scribe (`(~)`) Engine — Precision v9.0 / v9.1 (`engine/v9_indirect/`):**
   - Kept cleanly separated from `engine/v8_precision/` so touching-join fracture gates don't interfere with non-touching matching.
   - Benchmark harvested from eBL (`results/v9_indirect/indirect_gt_benchmark.json`): `155` confirmed `(+)` pairs vs `222` confirmed parallel duplicate copies (`//`).
   - Current CPU baseline (`scribe_fingerprint_v9.py` + `train_benchmark_indirect_v9.py`): scale-locked `6.0 px/mm` 24-D Gabor + clay-temper patches + within-tablet Fisher/LDA whitening + unscorched obverse & `flipV` reverse CIE-Lab + firing holes + dot-variant anti-dup + EAE Month/Day disjoint span → **strict 5-fold GroupKFold `OOF AUC = 0.7897`, `AP = 0.7132`, `P@20 = 85.0%`, `P@40 = 80.0%`**.
   - Curated after visual + full-ATF audit (`results/v9_indirect/v9_curated_indirect_12.json`): **3 new `(+)`**, **5 new `(~)`**, and **4 existing Tier-2 pairs**.
3. **Self-Contained Reproducible Paths & Data Scripts:**
   - Central config: [`engine/jigsaw_paths.py`](engine/jigsaw_paths.py) — no hardcoded machine paths across all 55+ scripts. Override via `JIGSAW_DATA`, `JIGSAW_IMAGES`, `JIGSAW_WORK`, `JIGSAW_ARTIFACTS`.
   - Regeneration scripts: [`scripts/fetch_ebl_dump.py`](scripts/fetch_ebl_dump.py) (MD5-verified Zenodo `10018951`), [`scripts/build_kuyunjik_db.py`](scripts/build_kuyunjik_db.py), [`scripts/fetch_photos.py`](scripts/fetch_photos.py) (with `--manifest seed/photo_manifest.txt`), and one-command [`scripts/regenerate_v9.sh`](scripts/regenerate_v9.sh) (tested end-to-end in a clean checkout).
4. **Unified Zero-CDN Workbench UI (`viewer/nineveh_workbench.html`):**
   - Built in ~1 second by [`engine/build_unified_workbench.py`](engine/build_unified_workbench.py) from `viewer/nineveh_master_desk.html` + `viewer/nineveh_indirect_desk.html`.
   - Combines all **22 unique verified pairs** (`10 Direct + / Bench`, `6 Indirect (+)`, `6 Scribe (~)`) into one searchable master-detail app (left catalogue sidebar on desktop, slide-over drawer on mobile), unifying 3D WebGL seam models + v9 1:1 / 4× loupe plates on the 4 overlapping Tier-2 pairs, plus an `All 22 Grid` gallery, combined `Benchmarks` tab, and unified `Curator Export`.
   - `viewer/index.html` redirects immediately to `viewer/nineveh_workbench.html`. Legacy standalone HTMLs remain intact for compatibility.

---

## 2. Common Commands

```bash
# Setup
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Full reproducible v9 rebuild (data -> 2,883 photos -> GT -> model -> v9.0 -> v9.1 -> desks)
PYTHON=.venv/bin/python scripts/regenerate_v9.sh
# Resume from any stage (data|photos|harvest|train|sweep|expand|desk):
FROM=train PYTHON=.venv/bin/python scripts/regenerate_v9.sh

# Rebuild ONLY the unified workbench HTML (~1s, reads existing master + indirect HTMLs)
python3 engine/build_unified_workbench.py

# Serve locally for inspection / browser tests
python3 -m http.server 8000 --directory viewer
```

---

## 3. Domain Context & Known Pitfalls to Watch Out For

These lessons came from painful debugging on real Kuyunjik tablets — keep them in mind when improving or replacing any stage:

### Modeling & Forensics Pitfalls
1. **Direct (`+`) vs Indirect (`(+)` / `(~)`) separation:** `engine/v8_precision/` optimizes touching fracture interlock, while `engine/v9_indirect/` optimizes non-touching scribal hand, clay fabric, and disjoint text continuity. Keeping the modeling pipelines separate and merging their outputs in `engine/build_unified_workbench.py` avoids mixing conflicting geometric assumptions.
2. **Multi-piece joined BM photos vs 1889 Bezold calipers:** Many BM photos already show historical multi-piece joins (`len(ebl['joins']) > 1`, even when `fid` lacks a trailing `+`). Clamping those to pre-join single-piece calipers shrinks them artificially; we only apply the `0.88–1.14×` caliper override when `joins == []` in live eBL.
3. **White-balance gain instability:** Shadowed or cropped BM scale bars can cause unbounded `wb_gains` to blow up clay color deltas. Taking `min(raw_Lab, bounded_wb_Lab)` with gains clipped to `[0.85, 1.22]` solved this reliably.
4. **612 BCE fire scorch:** Many real joining tablets have heavy soot on one half. Sampling clay lightness around the **`55–85th` percentile `L*`** (unscorched surface) avoids false rejections that happen with `20–85th`.
5. **BM reverse orientation (`flipV`):** Mesopotamian tablets tumble top-over-bottom around the X-axis, so BM fatcross reverses map via vertical flip (`flipV`) rather than horizontal flip (`flipH`), typically giving obverse-vs-reverse silhouette IoU `>= 0.52`.
6. **Visual honesty for non-touching pairs:** Keeping an explicit `8–10 mm` gap (`seam_pts = []` in 3D) on indirect `(+)` and same-scribe `(~)` pairs makes it visually obvious that no physical edge contact is claimed.
7. **`(+)` Same-Tablet vs `(~)` Same-Scribe:** Matching hand, clay, and pitch with different canonical content or intact colophons indicates `(~)` same scribe rather than `(+)`. Checking live eBL (`joins`, `notes`, parallel `//` citations) prevents reporting already-joined or duplicate-copy pairs.
8. **Visual + full-ATF audit:** Automated filters previously missed parallel copies and purged real joins (`NJ-NB-0186`, `NJ-15K-030`, `NJ-V7-03`), so inspecting zoomed proof plates (3× seam / 4× loupe) alongside full ATF before promoting or purging candidates has been essential.
9. **Leak-free evaluation & repo hygiene:** Evaluating under **5-fold `GroupKFold`** grouped by tablet/join-group (fitting scalers/PCA/LDA/whiteners inside each fold) keeps benchmarks honest. Large binaries/caches (`.pkl`, `.jpg`, `.sqlite`, `data/`, `work/`) are gitignored.

### UI / Workbench Notes
- `viewer/nineveh_workbench.html` is currently **100% self-contained with zero external CDNs** (pure Vanilla CSS + raw WebGL) so it works offline as a single file.
- Keeping WebGL touch handling scoped to `#gl-canvas` (`touch-action: pan-y` inline, `touch-action: none` in fullscreen) keeps mobile page scrolling smooth.
- On mobile (`<= 960px`), the 2-row wrapping topbar prevents nav tabs from occluding the `☰ Pairs` drawer button, `min-width: 0` + `overflow-x: auto` on `.atf-pre` prevents horizontal overflow, and keeping zoom hints in the toolbar avoids covering plate scale bars or `10 mm gap` captions.

---

## 4. Highest-Leverage Next Improvements for Claude (v10 Roadmap)

See [`docs/INDIRECT_JOINS_OPUS_HANDOFF.md`](docs/INDIRECT_JOINS_OPUS_HANDOFF.md) for full mathematical details. Prioritized by expected impact:

1. **Upgrade v9.0 Visual Scribe/Clay Fingerprint (`OOF AUC 0.790 → ≥ 0.88`):**
   - Replace/augment the 24-D handcrafted Gabor+Lab patches in `engine/v9_indirect/scribe_fingerprint_v9.py` with a self-supervised / metric-learned vision backbone (**DINOv2 ViT-S/14** or **ConvNeXt-Tiny** with frozen early layers + 256-D projection head) trained contrastively on `6.0 px/mm` `96×96 px` same-tablet interior patches vs same-genre/same-color different-tablet hard negatives (with strong illumination/soot jitter).
   - **Note:** Keeping exact `6.0 px/mm` physical scale (rather than resizing shards to a fixed square) preserves wedge-size fingerprinting, though multi-scale ablations are welcome if benchmarked!
2. **Scale Indirect Sweep Beyond the 2,883 Cached Photos to Full 15,375 Kuyunjik Corpus:**
   - Currently `run_indirect_expansion_v91.py` only inspects `2,662` photo-ready fragments (`n_lines >= 5`). Fetching all remaining Kuyunjik photos + indexing patch embeddings in FAISS/HNSW unlocks **pure-visual zero-text-overlap** indirect joins (`Obverse ↔ Reverse`, `Col. i ↔ Col. iii`, and untransliterated shards).
3. **Canonical eBL Coordinate & Upgraded Bilingual/Logogram Anti-Duplicate Parser:**
   - Parse eBL `// L` / composite-text line coordinates and strip Sum/Akk bilingual interleaving + normalize logogram synonyms (`DU`/`GUB`, `U₄`/`UD`, `{im}`/`{tum₉}`, `KAM`/`KAM@v`) to automatically veto parallel copies (`//`) and verify physically feasible line gaps `ΔL · pitch_mm`.
4. **Visual Intact-Rim / Bevel Classifier + Reverse Surface State Classifier:**
   - Direct joins (`v8_precision`) still rely on ATF broken-edge flags (`tb, bb, lb, rb`), which occasionally miss smooth rounded rims. Indirect joins (`v9_indirect`) would gain strong precision from classifying reverse states (`inscribed` vs `rough_broken_core` vs `smooth_blank_back` vs `vitrified`) and measuring firing-hole diameter/spacing explicitly.
5. **Workbench UX Enhancements (`engine/build_unified_workbench.py`):**
   - Add a **Side-by-Side Plate Sync Zoom/Pan** mode (loupe magnifying glass on hover/touch over the 1:1 obverse/reverse plates), **multi-fragment cluster view** (for 4-piece/8-piece assemblies and scribe-attribution triads like `K.2131+ / K.2278 / K.2326` and `K.24 / K.58 / K.193`), and an optional **Direct-from-JSON builder** so `build_unified_workbench.py` doesn't depend on scraping the legacy HTML bundles long-term.
