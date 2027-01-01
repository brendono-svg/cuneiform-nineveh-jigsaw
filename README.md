# Cuneiform Nineveh Jigsaw Engine (v1 → Precision v8.2 Direct `+` & v9.0/v9.1 Indirect `(+)`)

An end-to-end computational Assyriology codebase for discovering **unjoined cuneiform tablet fragments** across the **Library of Ashurbanipal (Nineveh / Kuyunjik, British Museum)** and **7 dispersed cross-museum CDLI collections**.

The architecture cleanly separates **two distinct physical-matching engines and viewers**:
1. **Direct Touching Joins (`+`) — Precision v8.2 (`engine/v8_precision/`, `viewer/nineveh_master_desk.html`):** Multi-channel sparse/semantic text retrieval, Virtual Tablet Fracture Augmentation, 1:1 caliper/DPI-calibrated broken-edge jigsaw geometry, cross-seam cuneiform row-alignment lasers, CIE-Lab unscorched clay forensics, `flipV` reverse verification, and WebGL 3D inspection desk.
2. **Non-Touching Indirect Same-Tablet (`(+)`) & Same-Scribe (`(~)`) — Precision v9.0 / v9.1 (`engine/v9_indirect/`, `viewer/nineveh_indirect_desk.html`):** Completely separate module built specifically for fragments with **zero shared fracture edge**—combining scale-locked `6.0 px/mm` 24-D Gabor scribe-hand & clay-temper interior patches, within-tablet Fisher/LDA patch whitening, unscorched obverse + `flipV` reverse CIE-Lab cues, firing-hole detection, dot/synonym-normalized anti-duplicate filtering, and disjoint EAE Month/Day span parsing.

---

## Headline Results

### A. Direct Touching Joins (`+`) — Precision v8.2 (Dec 2026)
- **Unified Nineveh Corpus Scanned:** `15,371` inscribed Kuyunjik fragments (`n_lines ≥ 2`, Neo-Assyrian + Neo-Babylonian unified) = **`118,126,135` pairs**.
- **Independent Live-2026 Recall Validation:** Blindly rediscovered **9 real British Museum joins** already confirmed in the live eBL database (`K.12128+K.12294`, `K.10539+K.11013`, `K.6758+K.9765`, `K.12838+K.3560`, `K.4874+Rm.255`, `K.20775+K.20870`, `K.12876+K.12877`, `BM.128061+K.22149`, `K.13226+K.9177`).
- **Curated Master Desk (`viewer/nineveh_master_desk.html`, 14 verified models):** **9 Proposed Direct Physical Joins (`+`)** (including 8-piece medical `K.18918+` + `K.8678+`, 4-piece EAE 17/18 `K.3903+` + `K.3912+`, unjoined EAE `1879,0708.246` + `Rm-II.597`, split-couplet Ekur lamentation `K.4497` + `K.15968`, and EAE 14 `DT.223` + `K.6459`), **4 Honest-Gap Tier-2 Indirect Pairs**, and **1 Ground-Truth Physical Control (`K.11957 + K.16457`)**.
- **Global 7-Site Dispersed Cross-Museum Sweep (`1,680,826` pairs):** Re-scored under bug-fixed v8.1 (`165` photo-ready pairs, median seam RMS `0.863 → 0.731 mm`); visually confirmed **0 direct physical cross-museum joins** survive strict 3× zoom + full-ATF audit.

### B. Non-Touching Indirect (`(+)`) & Same-Scribe (`(~)`) — Precision v9.0 / v9.1 (NEW!)
- **Leak-Free 5-Fold `GroupKFold` Benchmark** on **`155` confirmed eBL Indirect Joins (`(+)`)** vs **`222` confirmed Parallel Duplicate Copies (`//`)** (the hardest real-world failure mode):
  - Color only (`Δab + ΔL*`): `OOF AUC = 0.6145`, `P@20 = 50.0%`
  - Anti-duplicate text only: `OOF AUC = 0.5766`, `P@20 = 50.0%`
  - Scale-locked `6.0 px/mm` Gabor + clay-temper patches only: `OOF AUC = 0.5786`, `P@20 = 60.0%`
  - All physical cues combined: `OOF AUC = 0.6596`, `P@20 = 55.0%`
  - **Full v9.0 Ensemble (L2 LR + Monotone HistGradientBoosting):** **`OOF AUC = 0.7897`**, **`AP = 0.7132`**, **`P@20 = 85.0%`**, **`P@40 = 80.0%`**.
- **Separate Interactive Indirect Explorer (`viewer/nineveh_indirect_desk.html`, 12 visually & ATF-audited pairs):**
  - **6 Candidate Indirect Same-Tablet Joins (`(+)`)** — **3 brand-new v9.0 discoveries** (`1879,0708.301 (+) 1879,0708.70` *Balaĝ/Eršema* city-lament `obvCh=0.992, Δab=2.0`; `K.17448 (+) K.20240` royal orchard decree blindly corroborating eBL curator `[ZsF]`; `K.18245 (+) K.18304` same-lot *Šumma Ālu* XII) + **3 verified Tier-2 pairs** (`K.17588 (+) K.19651` 663 BCE Sack of Thebes, `K.4827 (+) K.5036+` *Lugal-e*, `K.17127 (+) K.19427` `tedišti` ritual).
  - **6 Same-Scribe Library Editions (`(~)`)** — **5 brand-new v9.0/v9.1 discoveries** including blind attribution of unattributed `K.2278` (and `K.2326`) to the famous named Neo-Babylonian scribe **Son of Lūṣa-ina-nūr-marduk** on `K.2131+`, `K.2907 (~) K.2920+` (`Δab=1.0, ΔL*=1`, 13 numbers apart, classifying `K.2920+`), `K.2346 (~) K.8900` (`pitch=1.00×`, classifying `K.8900`), `K.2236+ (~) K.2342+` (`pitch=1.00×`), and **Ashurbanipal Royal Palace *Balaĝ* edition** `K.24 (~) K.58` (with `K.193`) + *Bēl-aḫu-iddina* (`1881,0204.201 (~) BM.99101`).

---

## Repository Map

```text
cuneiform-nineveh-jigsaw/
├── CLAUDE.md                            # START HERE for Claude / Opus: current state, commands, guardrails & v10 roadmap
├── README.md
├── requirements.txt
├── docs/
│   ├── LESSONS_LEARNED.md               # Full v1->v9.1 + UX post-mortem: all bugs caught, epigraphic & mobile traps
│   ├── METHODOLOGY_AND_ARCHITECTURE.md  # Mathematical spec: v8.2 Direct (+), v9.0/v9.1 Indirect (+)/(~), & unified workbench
│   ├── INDIRECT_JOINS_OPUS_HANDOFF.md   # v9.1 -> v10 scaling blueprint (DINOv2/ConvNeXt patch encoder, 15k ANN, canonical coords)
│   ├── DISCOVERIES_CATALOG.md           # Full verified catalog of all 22 Direct (+), Indirect (+), & Same-Scribe (~) pairs
│   └── reports/                         # Historical milestone reports (v4.5, full15k, v7, v8.1/v8.2)
├── engine/
│   ├── jigsaw_paths.py                  # Central repo-relative & env-overridable path config for all engines
│   ├── build_unified_workbench.py       # Combines Direct (+) & Indirect (+)/(~) apps into viewer/nineveh_workbench.html
│   ├── v9_indirect/                     # SEPARATE v9.0/v9.1 non-touching (+) & (~) module (harvest, Gabor FP, GroupKFold, sweeps, desk)
│   ├── v8_precision/                    # Bug-fixed Precision v8.0 / v8.1 / v8.2 direct touching-join (+) engine & desk builders
│   ├── v7_nineveh/                      # v5.2, v6.0, v7.0 training (Virtual Fractures, GroupKFold), sweeps & visual forensics
│   └── early_prototypes/                # Initial geo_matcher.py, text_screen.py, early batch scripts
├── scripts/
│   ├── regenerate_v9.sh                 # One-command resumable v9 rebuild (data -> photos -> GT -> model -> sweeps -> viewer)
│   ├── fetch_ebl_dump.py                # Downloads MD5-verified eBL Zenodo dump (10.5281/zenodo.10018951)
│   ├── build_kuyunjik_db.py             # Rebuilds data/kuyunjik.sqlite (15,537 Kuyunjik fragments) from eBL dump
│   └── fetch_photos.py                  # Resumable CDLI/eBL photo fetcher (--manifest, --from-results, --ids, --all)
├── seed/
│   ├── photo_manifest.txt               # Exact 2,883-photo list used in the v9.0/v9.1 runs
│   └── ebl_live_*.json                  # Small eBL live-API snapshots (joins / notes) used by the research runs
├── results/
│   ├── v9_indirect/                     # v9.0/v9.1 benchmark metrics, GT manifest, sweep rankings, & 12-pair curated catalog
│   ├── nineveh_v82_unified_resweep.json # Full v8.2 unified 118.1M-pair Nineveh sweep output
│   ├── v82_stage1_pool.json             # v8.2 stage-1 candidate pool (input to v9.0 indirect sweep)
│   ├── nineveh_27_v81_bugfixed_audit.json
│   ├── global_v81_cross_museum_rescored.json
│   ├── real_separate_photo_joins.json   # 60 verified post-CDLI BM ground-truth separate-photo joins
│   ├── v7_stage1_metrics.json
│   └── v7_stage2_metrics.json
└── viewer/
    ├── index.html                       # Instant redirect to nineveh_workbench.html
    ├── nineveh_workbench.html           # UNIFIED zero-CDN workbench (all 22 pairs: Direct + 3D, Indirect (+) 1:1/4x, Scribe (~), & Benchmarks)
    ├── nineveh_master_desk.html         # Legacy standalone direct touching-join (+) 3D WebGL desk (14 models)
    └── nineveh_indirect_desk.html       # Legacy standalone indirect (+) & same-scribe (~) explorer (12 pairs)
```

---

## Key Docs for Handoff (Read in This Order)

1. **[`CLAUDE.md`](CLAUDE.md)** — **Start here for Claude / Opus sessions.** Concise state-of-the-repo briefing (what is already built—and welcome to improve if you see a better way), exact commands, domain pitfalls, and the prioritized v10 roadmap.
2. **[`docs/LESSONS_LEARNED.md`](docs/LESSONS_LEARNED.md)** — Every bug and trap we hit (white-balance blowup, multi-column pitch, scorch-dragged `L*`, coarse slide grid, loose BM scale-bar drift, `flipV` reverse orientation, dot-variant parallel copies, seed-manifest reproducibility, and mobile UX).
3. **[`docs/INDIRECT_JOINS_OPUS_HANDOFF.md`](docs/INDIRECT_JOINS_OPUS_HANDOFF.md)** — Detailed v9.1 → v10 scaling blueprint on top of our working `engine/v9_indirect/` baseline (`OOF AUC = 0.790 / P@20 = 85.0%`): DINOv2/ConvNeXt patch embeddings, canonical eBL line coordinates, and full `15,375`-shard FAISS retrieval.
4. **[`docs/METHODOLOGY_AND_ARCHITECTURE.md`](docs/METHODOLOGY_AND_ARCHITECTURE.md)** — Algorithms, calibrated thresholds, and v8.2 + v9.0/v9.1 + unified workbench architecture.
5. **[`docs/DISCOVERIES_CATALOG.md`](docs/DISCOVERIES_CATALOG.md)** — Complete catalog of all 22 Direct (`+`), Indirect (`(+)`), and Same-Scribe (`(~)`) pairs.

---

## Data Sources & Regenerating Everything

Large inputs (photos ~3.6 GB, the eBL dump, SQLite) and binary caches (`.pkl`) are **not committed**. They are rebuilt from public sources by the scripts in [`scripts/`](scripts/):

| What | Source | Script |
|---|---|---|
| `data/ebl_fragments.json` | eBL Zenodo snapshot [10.5281/zenodo.10018951](https://doi.org/10.5281/zenodo.10018951) (md5 `71538e2d…d3`; byte-identical to the research runs) | `scripts/fetch_ebl_dump.py` |
| `data/kuyunjik.sqlite` | Derived from the dump (15,537 Kuyunjik fragments; every column matches the original DB, except `top_broken`, which matches 99.6%) | `scripts/build_kuyunjik_db.py` |
| `data/images/*.jpg` | `https://cdli.earth/dl/photo/{P}.jpg`, fallback `https://www.ebl.lmu.de/api/fragments/{id}/photo` | `scripts/fetch_photos.py` |
| eBL live-API snapshots (joins / notes) | Committed small JSON copies in [`seed/`](seed/) | installed by `regenerate_v9.sh` |
| `.pkl` model + fingerprint caches | Trained locally | `engine/v9_indirect/train_benchmark_indirect_v9.py` |

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# One command: data -> photos -> ground truth -> model -> v9.0 sweep -> v9.1 sweep -> viewer
PYTHON=.venv/bin/python scripts/regenerate_v9.sh
# Resume from a stage:  FROM=train scripts/regenerate_v9.sh   (data|photos|harvest|train|sweep|expand|desk)
# Skip the 3.6 GB photo download (sweep universe shrinks, so numbers will differ): SKIP_PHOTOS=1 scripts/regenerate_v9.sh
# Rebuild the unified workbench after updating either viewer:
python3 engine/build_unified_workbench.py
```

All paths come from [`engine/jigsaw_paths.py`](engine/jigsaw_paths.py). Override them with `JIGSAW_DATA`, `JIGSAW_IMAGES`, `JIGSAW_WORK` or `JIGSAW_ARTIFACTS`. By default, inputs go in `data/` and intermediate state (legacy v5–v7 stores, proof plates) goes in `work/`. Both folders are gitignored.

> **Exact reproduction:** the v9.1 expansion only scores fragments that have a cached photo. `seed/photo_manifest.txt` lists the exact 2,883 photos used, and `regenerate_v9.sh` downloads exactly that set.

```bash
# Open the unified workbench (combines Direct +, Indirect (+), Same-Scribe (~), & Benchmarks):
python3 -m http.server 8000 --directory viewer
# Opens viewer/index.html -> nineveh_workbench.html (all 22 pairs in one searchable list)
```

---

## Scientific Integrity Note

All novel proposals are **virtual photo-and-text candidates** requiring hands-on inspection in the British Museum before being considered confirmed physical joins. Every model in both `viewer/nineveh_master_desk.html` and `viewer/nineveh_indirect_desk.html` was individually verified visually (3× seam close-up or 4× interior scribe-hand & clay-temper loupe + `flipV` reverse) AND checked line-by-line in full Akkadian ATF against the live December 2026 eBL API.

