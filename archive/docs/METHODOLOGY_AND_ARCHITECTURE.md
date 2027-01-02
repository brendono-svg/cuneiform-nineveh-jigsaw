# Methodology & System Architecture (v1.0 → Precision v8.2)

> **Corrected January 2027.** This document describes how the v8.2 and v9 engines were designed. The accuracy figures and the "verified" and "novel" labels below are superseded. Current figures are in the [README](../README.md) and `results/`; the current status of every pair is in the [catalogue](DISCOVERIES_CATALOG.md).

## 1. High-Level Pipeline Overview

```mermaid
flowchart TD
    A["15,371 Nineveh Fragments (n_lines >= 2)\n118,126,135 Candidate Pairs"] --> B["Stage 1: 4-Channel High-Recall Retrieval\n1. v7.0 3-Arch Z-Blend (LR + Monotone HGB + MLP)\n2. Ultra-Rare Quirks (df <= 6)\n3. Same-Excavation-Lot Basket (|dNum| <= 120)\n4. Tiny-Shard + Cross-Script + v7 Rescue"]
    B --> C["Anti-Duplicate Veto + Live 2026 eBL API Check\n(Tracks Blind Rediscoveries; Keeps 100% Novel Leads)"]
    C --> D["Stage 2: Bug-Fixed 1:1 Calibrated 6-Gate Forensics\nGate 1: Caliper/DPI Scale & flipV Reverse\nGate 2: 2-Stage Coarse-to-Fine 0.25mm Jigsaw Lock\nGate 3: Visual Autocorrelation Pitch + Micro-Y Row Phase\nGate 4: Unscorched 55-85th pct CIE-Lab min(raw, wb)\nGate 5: Thickness & Reverse Clay Check\nGate 6: Intact-Rim ATF Topology Guard"]
    D --> E["Mandatory Human/Agent 3-Panel Visual + Full-ATF Audit\n(1:1 Obverse + Lasers | 3x Zoomed Seam | 1:1 flipV Reverse)"]
    E --> F["14-Model Interactive WebGL 3D Master Desk\n(9 Direct + | 4 Honest-Gap Indirect (+) | 1 Benchmark)"]
```

---

## 2. Stage-1 Multi-Channel Retrieval (`engine/v7_nineveh/train_v7_stage1.py`, `engine/v8_precision/run_nineveh_v82_deep_resweep.py`)

### 2.1 Six Lexical, Sign-Sequence & Semantic Channels
Every tablet is represented across 6 normalized sparse/dense feature channels (computed **strictly on preserved signs**, stripping restored `[...]` editorial brackets so eBL restorations never leak false matches!):
1. **Word 1-grams (`Mw1`):** Shrunk TF-IDF (`max_df_frac=0.22, shrink_lam=6.0`).
2. **Word 2-grams (`Mw2`):** Shrunk TF-IDF (`max_df_frac=0.18, shrink_lam=10.0`).
3. **ABZ Sign Bigrams (`Ma2`):** Standardized Borger sign-name bigrams (`shrink_lam=8.0`).
4. **ABZ Sign Trigrams (`Ma3`):** Standardized sign trigrams (`shrink_lam=12.0`).
5. **Character 3/4-grams (`Mc3`):** Captures broken word stems at fractured line edges (`shrink_lam=8.0`).
6. **64-D TruncatedSVD LSA (`Z_lsa`):** Dense latent semantic projection over `[Mw1, Ma2, Mc3]` for bridging adjacent sections with sparse exact bigram overlap.

### 2.2 CSLS Hubness Suppression
Standard cosine similarity suffers severely from **hubness** in cuneiform corpora (long literary/omen tablets match thousands of fragments). For every channel $c$, we compute Cross-Domain Similarity Local Scaling (CSLS) using top-$k=12$ neighborhood mean similarity $h_c(i)$:
$$\text{CSLS}_c(i, j) = S_c(i, j) - \frac{1}{2}\bigl(h_c(i) + h_c(j)\bigr)$$

### 2.3 Structural & Paleographic Text Features (20-Feature Vector)
Combined with 6 raw cosines + 6 CSLS scores + `max_csls`:
- Scribal orthography vector distance (`od_v`)
- ABZ 4-gram overlap (`abz4`)
- Broken-edge complementarity score (`edge`)
- Line-ruling rate difference (`ruld`), sign-density difference (`mdens`), reverse-presence match (`rvm`), line-ratio compatibility (`lrc`).

### 2.4 Leak-Free Training with Virtual Tablet Fracture Augmentation
- **5-Fold `GroupKFold`** grouped by connected join component so no tablet ever leaks between train and validation folds.
- **Virtual Tablet Fracture Augmentation:** Large unbroken/multi-piece tablets are synthetically split horizontally and vertically into realistic fractured halves (with simulated edge chipping) to generate thousands of realistic positive training pairs alongside the 60 real post-CDLI BM joins.
- **3-Architecture Z-Blend Ensemble:** Unsquashed logit Z-score blend `0.25 * Z_LR + 0.45 * Z_MonotoneHGB + 0.30 * Z_MLP` (`OOF AUC = 0.9167`, `AP = 0.0946` = 2.1× v5.2 baseline, `R@3000 = 67.9%` without sigmoid saturation across 118M pairs).

### 2.5 Four High-Recall Channels (v8.2)
To close the 10% tiny-shard, 5% cross-script, and same-basket blind spots uncovered on our 60 ground-truth joins:
- **Ch. 1:** Unified 15,371-tablet (`n_lines ≥ 2`, Neo-Assyrian + Neo-Babylonian combined) v7.0 Z-Blend across 10 genre buckets + dedicated `TINY_SHARD` and `CROSS_SCRIPT` buckets.
- **Ch. 2:** Ultra-Rare Scribal-Quirk channel (`≥ 2` shared preserved tokens with corpus `df ∈ [2..6]`, `17,074` rare tokens indexed).
- **Ch. 3:** Same-Museum-Lot excavation basket channel (same prefix `K./Sm./Rm./1883,0118.` with `|numA - numB| ≤ 120`, `1,089,581` basket pairs).
- **Ch. 4:** Full v7.0 rescue pool (all previously unexamined and buggy-veto leads).

---

## 3. Stage-2 Bug-Fixed 6-Gate Precision Forensics (`engine/v8_precision/stage2_precision_jigsaw_v8.py`)

| Gate | Metric | Calibrated Threshold (v8.2) | Key Implementation Detail |
|---|---|---|---|
| **1. Scale & Faces** | `mm_per_px`, `rev_iou` | BM caliper override `0.88–1.14×` (unjoined only); CDLI JPEG DPI (`600` Penn vs `300` Jena/Chicago); `rev_iou ≥ 0.52` | Never clamp already-joined multi-piece BM photos to 1889 Bezold pre-join calipers (`K.3903+K.11554`). Reverse uses `flipV` (top-over-bottom tumble). |
| **2. Sub-mm Jigsaw** | `contig_mm`, `rms_gap`, `normal_oppose`, `overlap_mm2` | `contig ≥ 11.0 mm`, `rms ≤ 0.82 mm`, `nOpp ≥ 0.78`, `ov ≤ 0.25 mm²`, `|ang| ≤ 4.5°` | 2-stage coarse-to-fine solver: 35 coarse slides → top 6 distinct basins refined at `0.25 mm` slide, `0.5°` angle, `0.10 mm` overlap pullback (`3 px/mm` raster). |
| **3. Row & Pitch** | `pitch_ratio`, `seam_row_corr`, `row_mae_mm` | `pitch_ratio ≤ 1.28×`; horizontal seam `corr ≥ 0.12` or `mae ≤ 1.0 mm` | `min(visual_autocorr_pitch, col_inscribed_atf_pitch)` + rotation-aware `±1.5 mm` micro-Y phase search (`0.25 mm` step) on 14 mm flanking Sobel strips. |
| **4. Clay Color & Fabric** | `ab_d`, `L_d`, `grain_r`, `rev_ab` | `ab_d ≤ 8.5`; `L_d ≤ 38` (if `ab_d ≤ 4.5`, 612 BCE scorch tolerant) else `≤ 24`; `grain_r ≤ 1.65`; `rev_ab ≤ 13.0` | `min(raw_Lab, bounded_wb_Lab)` with `wb_gains ∈ [0.85, 1.22]` sampled strictly over eroded interior **`55–85th` percentile `L*`** (unscorched clay surface). |
| **5. Caliper Thickness** | `th_d` | `th_d ≤ 3.8 mm` (when both calipers exist) | Measured from BM catalog or fatcross side-edge strips. |
| **6. Broken-Edge Guard** | `tb, bb, lb, rb` | At least one opposing edge broken; `NO_BRK_FLAG` flagged otherwise | Prevents intact beveled rims from jamming into seams. |

---

## 4. Calibrated Ground-Truth Benchmarks (`results/`)

- `results/real_separate_photo_joins.json`: 60 verified post-CDLI separate-photo British Museum joins.
- `results/v7_stage1_metrics.json`: 5-fold GroupKFold OOF metrics (`v5.2` vs `LR`, `HGB`, `MLP`, `LR+VF`, `HGB+VF`, `MLP+VF`, Z-Blend `AUC = 0.9167`).
- `results/v7_stage2_metrics.json`: Visual reranker Hard-FP vs GT OOF AUC (`0.6606`).
- `results/nineveh_27_v81_bugfixed_audit.json`: Full 27-model before/after bug-fix audit table.
- `results/nineveh_v82_unified_resweep.json`: Complete output of the 118.1M-pair unified sweep.
- `results/v9_indirect/indirect_gt_benchmark.json`: `155` confirmed eBL indirect `(+)` pairs vs `222` confirmed parallel duplicate copies (`//`).
- `results/v9_indirect/v9_indirect_benchmark_metrics.json`: Strict 5-fold GroupKFold ablation table (`color_only` → `patches_only` → `physical_all` → `full_blend` `AUC = 0.7897 / P@20 = 85.0%`).

---

## 5. Precision v9.0 / v9.1 Separate Indirect (`(+)`) & Same-Scribe (`(~)`) Architecture (`engine/v9_indirect/`)

Maintained strictly separate from `engine/v8_precision/` so touching-join fracture gates never reject non-touching pairs:

1. **Scale-Locked Scribe & Clay Fingerprinting (`scribe_fingerprint_v9.py`):** Extracts `6.0 px/mm` interior patches (multi-orientation Gabor wedge filterbank + clay-temper/Lab stats), unscorched `55–85th` percentile obverse & `flipV` reverse CIE-Lab color, autocorrelation wedge pitch, and firing-hole presence.
2. **Leak-Free 5-Fold `GroupKFold` Classifier (`train_benchmark_indirect_v9.py`):** Fits within-tablet Fisher/LDA patch whitening strictly inside each training fold, combining top-patch Chamfer similarity, clay/pitch/reverse cues, dot-normalized anti-duplicate veto, EAE Month/Day disjoint span parsing, and excavation-lot proximity in an `LR + Monotone HistGradientBoosting` blend (`OOF AUC = 0.7897`, `AP = 0.7132`, `P@20 = 85.0%`, `P@40 = 80.0%`).
3. **Sweeps & Curated Audit (`run_indirect_sweep_v9.py`, `run_indirect_expansion_v91.py`):** Screened v8.2 non-touching leads + `2,662` photo-ready fragments across all genres; 3-panel proof plates (1:1 Obverse with `10 mm` gap, 4× Scribe-Hand Loupe, 1:1 `flipV` Reverse) + full-ATF audit yielded **3 new `(+)`**, **5 new `(~)`**, and **4 existing Tier-2 pairs**.

---

## 6. Reproducible Data Pipeline & Unified Workbench

- **Central Paths (`engine/jigsaw_paths.py`):** All 55+ scripts resolve inputs (`DATA_DIR`, `IMG_DIR`), intermediates (`WORK_DIR`), and outputs (`RESULTS_DIR`, `VIEWER_DIR`) relative to the repository root (overridable via `JIGSAW_*` env vars).
- **One-Command Rebuild (`scripts/regenerate_v9.sh`):** Downloads the MD5-verified eBL Zenodo dump (`10.5281/zenodo.10018951`), builds `data/kuyunjik.sqlite` (15,537 fragments), fetches the exact `seed/photo_manifest.txt` 2,883-photo cache, harvests GT, trains the v9 model, runs both sweeps, and builds the viewers.
- **Unified Zero-CDN UI (`engine/build_unified_workbench.py` → `viewer/nineveh_workbench.html`):** Merges all **22 unique verified pairs** from Direct `+` (`nineveh_master_desk.html`) and Indirect `(+)` / Scribe `(~)` (`nineveh_indirect_desk.html`) into one self-contained master-detail workbench (desktop sidebar + mobile slide-over drawer, raw-WebGL 3D + 1:1/4× plates unified on overlapping Tier-2 pairs, `All 22 Grid`, combined `Benchmarks`, and unified `Curator Export`).
