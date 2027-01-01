# CLAUDE.md — Engineering & Research Guide for Claude

This repository is a computational Assyriology workbench for finding unjoined cuneiform tablet fragments in the Nineveh / Kuyunjik Collection (British Museum) and cross-museum collections.

Read this file first, then [`docs/LESSONS_LEARNED.md`](docs/LESSONS_LEARNED.md) and [`docs/INDIRECT_JOINS_OPUS_HANDOFF.md`](docs/INDIRECT_JOINS_OPUS_HANDOFF.md) before modifying any engine or UI code.

---

## 1. Current State (Already Built — Do Not Redo!)

Everything below is implemented, tested, and verified on `main`:

1. **Direct Touching-Join Engine (`+`) — Precision v8.2 (`engine/v8_precision/`):**
   - 118.1M-pair Nineveh sweep (15,371 fragments, `n_lines >= 2`, NA + NB unified, 4 retrieval channels) + 6-gate sub-mm jigsaw forensics (`OOF AUC = 0.9167`, `R@3000 = 67.9%`, 9 blind live-eBL rediscoveries).
   - 14 verified 3D WebGL models (9 Tier-1 Direct `+`, 4 Tier-2 Honest-Gap Indirect/Scribe, 1 Ground-Truth Control `BENCH-01`).
2. **Separate Indirect Same-Tablet (`(+)`) & Same-Scribe (`(~)`) Engine — Precision v9.0 / v9.1 (`engine/v9_indirect/`):**
   - Strictly separated from `engine/v8_precision/` (never modifies touching-join logic).
   - Benchmark harvested from eBL (`results/v9_indirect/indirect_gt_benchmark.json`): `155` confirmed `(+)` pairs vs `222` confirmed parallel duplicate copies (`//`).
   - Current CPU baseline (`scribe_fingerprint_v9.py` + `train_benchmark_indirect_v9.py`): scale-locked `6.0 px/mm` 24-D Gabor + clay-temper patches + within-tablet Fisher/LDA whitening + unscorched obverse & `flipV` reverse CIE-Lab + firing holes + dot-variant anti-dup + EAE Month/Day disjoint span → **strict 5-fold GroupKFold `OOF AUC = 0.7897`, `AP = 0.7132`, `P@20 = 85.0%`, `P@40 = 80.0%`**.
   - Curated after 100% visual + full-ATF audit (`results/v9_indirect/v9_curated_indirect_12.json`): **3 new `(+)`**, **5 new `(~)`**, and **4 existing Tier-2 pairs**.
3. **Self-Contained Reproducible Paths & Data Scripts:**
   - Central config: [`engine/jigsaw_paths.py`](engine/jigsaw_paths.py) — zero hardcoded machine paths across all 55+ scripts. Override via `JIGSAW_DATA`, `JIGSAW_IMAGES`, `JIGSAW_WORK`, `JIGSAW_ARTIFACTS`.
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

## 3. Architectural Boundaries & Non-Negotiable Rules

### Modeling & Forensics Guardrails (Never Regress!)
1. **Keep Direct (`+`) and Indirect (`(+)` / `(~)`) engines separate in code:** `engine/v8_precision/` optimizes touching fracture interlock; `engine/v9_indirect/` optimizes non-touching scribal hand, clay fabric, and disjoint text continuity. Only their final outputs merge in `engine/build_unified_workbench.py`.
2. **Never clamp multi-piece joined BM photos to 1889 Bezold single-piece calipers:** Apply the `0.88–1.14×` BM caliper override **only** when `joins == []` in live eBL (check `len(ebl['joins']) > 1`, not just `fid.endswith('+')`).
3. **Never apply unbounded white-balance gains:** Always take `min(raw_Lab, bounded_wb_Lab)` with `wb_gains` clipped to `[0.85, 1.22]`.
4. **612 BCE fire-scorch tolerance:** Sample clay lightness at the **`55–85th` percentile `L*`** (unscorched surface), never `20–85th`.
5. **Reverse orientation is ALWAYS `flipV` (top-over-bottom tumble), NEVER `flipH`:** Verify obverse-vs-`flipV`-reverse silhouette IoU `>= 0.52`.
6. **Honest visual geometry for indirect pairs:** Never weld non-touching `(+)` or `(~)` shards together; keep an explicit `8–10 mm` gap (`seam_pts = []` in 3D).
7. **Distinguish `(+)` Same-Tablet from `(~)` Same-Scribe:** Matching hand/clay/ruling with *different* canonical content or intact colophons is `(~)` same scribe, not `(+)`. Always verify against live eBL (`joins`, `notes`, parallel `//` citations) before claiming a novel discovery.
8. **Never add or purge discoveries automatically:** Every shortlisted candidate MUST pass human/agent visual inspection of its 3× seam close-up (direct) or 4× scribe-hand loupe (indirect) AND full-ATF line-by-line audit.
9. **Zero-leakage evaluation:** Always evaluate under **5-fold `GroupKFold`** grouped by tablet/join-group, fitting all scalers/PCA/LDA/whiteners strictly inside each training fold. Never commit `.pkl`, `.jpg`, `.sqlite`, `data/`, `work/`, or large live-API dumps (see `.gitignore`).

### UI / Workbench Guardrails
- Keep `viewer/nineveh_workbench.html` **100% self-contained with zero external CDNs** (no Tailwind CDN, no Three.js CDN) so it works offline as a single file.
- Keep WebGL touch handling scoped strictly to `#gl-canvas` (`touch-action: pan-y` inline, `touch-action: none` only in fullscreen) so phone page scrolling never freezes.
- On mobile (`<= 960px`), keep the topbar multi-row so the `☰ Pairs` drawer button is never occluded by nav tabs, enforce `min-width: 0` + `overflow-x: auto` on `.atf-pre` blocks so page `scrollWidth <= innerWidth`, and never float overlay badges over plate scale bars or `10 mm gap` captions.

---

## 4. Highest-Leverage Next Improvements for Claude (v10 Roadmap)

See [`docs/INDIRECT_JOINS_OPUS_HANDOFF.md`](docs/INDIRECT_JOINS_OPUS_HANDOFF.md) for full mathematical details. Prioritized by expected impact:

1. **Upgrade v9.0 Visual Scribe/Clay Fingerprint (`OOF AUC 0.790 → ≥ 0.88`):**
   - Replace/augment the 24-D handcrafted Gabor+Lab patches in `engine/v9_indirect/scribe_fingerprint_v9.py` with a self-supervised / metric-learned vision backbone (**DINOv2 ViT-S/14** or **ConvNeXt-Tiny** with frozen early layers + 256-D projection head) trained contrastively on `6.0 px/mm` `96×96 px` same-tablet interior patches vs same-genre/same-color different-tablet hard negatives (with strong illumination/soot jitter).
   - **Critical:** Keep exact `6.0 px/mm` physical scale — never resize shards to a fixed square!
2. **Scale Indirect Sweep Beyond the 2,883 Cached Photos to Full 15,375 Kuyunjik Corpus:**
   - Currently `run_indirect_expansion_v91.py` only inspects `2,662` photo-ready fragments (`n_lines >= 5`). Fetching all remaining Kuyunjik photos + indexing patch embeddings in FAISS/HNSW unlocks **pure-visual zero-text-overlap** indirect joins (`Obverse ↔ Reverse`, `Col. i ↔ Col. iii`, and untransliterated shards).
3. **Canonical eBL Coordinate & Upgraded Bilingual/Logogram Anti-Duplicate Parser:**
   - Parse eBL `// L` / composite-text line coordinates and strip Sum/Akk bilingual interleaving + normalize logogram synonyms (`DU`/`GUB`, `U₄`/`UD`, `{im}`/`{tum₉}`, `KAM`/`KAM@v`) to automatically veto parallel copies (`//`) and verify physically feasible line gaps `ΔL · pitch_mm`.
4. **Visual Intact-Rim / Bevel Classifier + Reverse Surface State Classifier:**
   - Direct joins (`v8_precision`) still rely on ATF broken-edge flags (`tb, bb, lb, rb`), which occasionally miss smooth rounded rims. Indirect joins (`v9_indirect`) would gain strong precision from classifying reverse states (`inscribed` vs `rough_broken_core` vs `smooth_blank_back` vs `vitrified`) and measuring firing-hole diameter/spacing explicitly.
5. **Workbench UX Enhancements (`engine/build_unified_workbench.py`):**
   - Add a **Side-by-Side Plate Sync Zoom/Pan** mode (loupe magnifying glass on hover/touch over the 1:1 obverse/reverse plates), **multi-fragment cluster view** (for 4-piece/8-piece assemblies and scribe-attribution triads like `K.2131+ / K.2278 / K.2326` and `K.24 / K.58 / K.193`), and an optional **Direct-from-JSON builder** so `build_unified_workbench.py` doesn't depend on scraping the legacy HTML bundles long-term.
