# Cuneiform Nineveh Jigsaw Engine (v1 → Precision v8.2)

An end-to-end computational Assyriology pipeline for discovering **unjoined cuneiform tablet fragments** across the **Library of Ashurbanipal (Nineveh / Kuyunjik, British Museum)** and **7 dispersed cross-museum CDLI collections** (Nippur, Ur, Nineveh Chicago↔BM, Girsu, Kanesh, Amarna, Adab).

Built iteratively from v1.0 through **Precision v8.2** using multi-channel sparse/semantic text retrieval, **Virtual Tablet Fracture Augmentation**, 1:1 caliper/DPI-calibrated broken-edge jigsaw geometry, cross-seam cuneiform row-alignment lasers, CIE-Lab unscorched clay forensics, `flipV` reverse verification, live eBL API checking, and a self-contained mobile-first **WebGL 3D inspection desk**.

---

## Headline Results (Precision v8.2 — Dec 2026)

- **Unified Nineveh Corpus Scanned:** `15,371` inscribed Kuyunjik fragments (`n_lines ≥ 2`, Neo-Assyrian + Neo-Babylonian unified, including `908` tiny 2–3 line shards, cross-script pairs, and `326` `cdli == ""` eBL-photo fragments) = **`118,126,135` pairs**.
- **Independent Live-2026 Recall Validation:** Blindly rediscovered **9 real British Museum joins** already recorded in the live eBL database (`K.12128+K.12294`, `K.10539+K.11013`, `K.6758+K.9765`, `K.12838+K.3560`, `K.4874+Rm.255`, `K.20775+K.20870`, `K.12876+K.12877`, `BM.128061+K.22149`, `K.13226+K.9177`).
- **Curated, 100%-Visually-Verified Nineveh Master Desk (`viewer/nineveh_master_desk.html`):**
  - **9 Proposed Direct Physical Joins (`+`)** — including an **8-piece medical reconstruction** (`K.18918+` + `K.8678+`), a **4-piece *Enūma Anu Enlil* 17/18 lunar eclipse reconstruction** (`K.3903+` + `K.3912+`, exact Month III Day 14 → Day 15 seam!), an unjoined **EAE lunar eclipse pair** (`1879,0708.246` + `Rm-II.597`, `ΔE = 1.7`), a **split-couplet Ekur lamentation** (`K.4497` + `K.15968`), and an **EAE 14 water-clock table** (`DT.223` + `K.6459`).
  - **4 Proposed Honest-Gap Indirect / Same-Scribe Pairs (`(+)`, 8 mm gap)** — including Ashurbanipal's **663 BCE Sack of Thebes** (`K.17588` `(+) ` `K.19651`), **Bēl-aḫu-iddina companion extispicy tablets** (`1881,0204.201` `(+) ` `BM.99101`), ***Lugal-e*** (`K.4827` `(+) ` `K.5036+`), and a rare **`tedišti` temple-renewal ritual** (`K.17127` `(+) ` `K.19427`).
  - **1 Ground-Truth Physical Control (`BENCH-01`: `K.11957 + K.16457`)**.
- **Global 7-Site Dispersed Cross-Museum Sweep (`1,680,826` complementary broken-edge pairs):** Re-scored under bug-fixed v8.1 (`165` photo-ready pairs, median seam RMS `0.863 → 0.731 mm`); visually confirmed **0 direct physical cross-museum joins** survive strict 3× zoom + full-ATF audit (surfacing Adab `OIM A00724+` [Chicago] ↔ `BdI 2, 001` [Rome] as a same-archive field/orchard survey pair).

---

## Repository Map

```text
cuneiform-nineveh-jigsaw/
├── README.md
├── requirements.txt
├── docs/
│   ├── LESSONS_LEARNED.md               # Full v1->v8.2 post-mortem: ALL 8 bugs caught & fixed, 3D/UX & epigraphic traps
│   ├── METHODOLOGY_AND_ARCHITECTURE.md  # Mathematical spec: CSLS, Virtual Fractures, 6-Gate Jigsaw, visual pitch, flipV
│   ├── INDIRECT_JOINS_OPUS_HANDOFF.md   # Next-phase engineering blueprint for Claude Opus 5.6: non-touching (+) joins!
│   ├── DISCOVERIES_CATALOG.md           # Full verified catalog of all 14 desk models, 9 blind rediscoveries & curator email
│   └── reports/                         # Historical milestone reports (v4.5, full15k, v7, v8.1/v8.2)
├── engine/
│   ├── v8_precision/                    # Latest bug-fixed Precision v8.0 / v8.1 / v8.2 engine & desk builders
│   ├── v7_nineveh/                      # v5.2, v6.0, v7.0 training (Virtual Fractures, GroupKFold), sweeps & visual forensics
│   └── early_prototypes/                # Initial geo_matcher.py, text_screen.py, early batch scripts
├── results/
│   ├── nineveh_v82_unified_resweep.json # Full v8.2 unified 118.1M-pair Nineveh sweep output
│   ├── nineveh_27_v81_bugfixed_audit.json
│   ├── global_v81_cross_museum_rescored.json
│   ├── real_separate_photo_joins.json   # 60 verified post-CDLI BM ground-truth separate-photo joins
│   ├── v7_stage1_metrics.json
│   └── v7_stage2_metrics.json
└── viewer/
    └── nineveh_master_desk.html         # Self-contained mobile + desktop WebGL 3D inspection desk (14 verified models)
```

---

## Key Docs for Handoff (Read in This Order)

1. **[`docs/LESSONS_LEARNED.md`](docs/LESSONS_LEARNED.md)** — **Start here.** Every single bug we hit (white-balance blowup, multi-column pitch, scorch-dragged `L*`, coarse slide grid, loose BM scale-bar drift, `flipV` reverse orientation, mobile touch scrolling, and uninspected automated purges) so you never repeat them.
2. **[`docs/INDIRECT_JOINS_OPUS_HANDOFF.md`](docs/INDIRECT_JOINS_OPUS_HANDOFF.md)** — **Next-frontier blueprint** for building a high-precision **Indirect Same-Tablet (`(+)`) Join Engine** (canonical disjoint-span anchoring + self-supervised DINOv2/patch-contrastive scribe/clay fingerprinting + physical tablet-manifold consistency).
3. **[`docs/METHODOLOGY_AND_ARCHITECTURE.md`](docs/METHODOLOGY_AND_ARCHITECTURE.md)** — Exact algorithms, feature definitions, and calibrated thresholds.
4. **[`docs/DISCOVERIES_CATALOG.md`](docs/DISCOVERIES_CATALOG.md)** — Complete table of all 14 verified models + curator email template.

---

## Data Sources & Quickstart

Raw photos (~4 GB) and SQLite/CDLI dumps (~350 MB) are excluded via `.gitignore`. All data comes from open public Assyriological archives:
- **Electronic Babylonian Library (eBL):** `https://www.ebl.lmu.de/api/fragments/{museum_number}` and `/photo`
- **Cuneiform Digital Library Initiative (CDLI):** `cdli_cat.csv`, `cdliatf_unblocked.atf`, and `https://cdli.earth/dl/photo/{P-number}.jpg`

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Open the self-contained 14-model 3D WebGL inspection desk locally:
python3 -m http.server 8000 --directory viewer
# Then visit http://localhost:8000/nineveh_master_desk.html
```

---

## Scientific Integrity Note

All 13 novel candidates are **virtual photo-and-text proposals** that require hands-on inspection in the British Museum before being considered confirmed physical joins. Every single model in `viewer/nineveh_master_desk.html` was individually verified on its 3-panel zoomed seam proof plate (`1:1 Obverse | 3× Seam Close-Up | 1:1 flipV Reverse`) AND checked line-by-line in full ATF against the live December 2026 eBL API.
