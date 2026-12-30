# Handoff Blueprint for Claude Opus 5.6: High-Precision Indirect Same-Tablet (`(+)`) Join Engine

> **The User's Question:** *"Is there any way we can analyze better for shards that are not joined [touching] but look like they are from the same tablet? We seem to have found four or five with high confidence. Can we do better with a different analytical approach—without too many false positives?"*

---

## 1. Why Indirect Joins (`(+)`) Are Fundamentally Different from Direct Joins (`+`)

In our v8.2 engine, **touching direct joins (`+`)** rely on **broken-edge contour interlock** (~20–30 bits of geometric specificity) plus **cross-seam row laser alignment**. When two shards come from the **same tablet without physically touching** (e.g., separated by a missing 20 mm middle strip, or belonging to `Col. i` vs `Col. iii`, or `Obverse` vs `Reverse`):

1. **You lose contour interlock completely** — running `solve_precision_jigsaw` on indirect joins is actively harmful (it either rejects real indirect joins or jams unrelated edges together).
2. **Naive text similarity gets swamped by Parallel Copies (~95% false-positive rate!)** — Ashurbanipal's Library contained **3 to 15 duplicate manuscripts** of *Enūma Anu Enlil*, *Gilgamesh*, *Lugal-e*, *Šumma Ālu*, *Maqlû*, and Royal Annals. Two shards from *different copies* of the same canonical text share huge vocabulary and often even similar beige clay!
3. **Yet Assyriologists DO reliably find indirect joins (`(+)`)** — in fact, eBL has confirmed **hundreds of `(+)` indirect joins** in Kuyunjik! How? By combining **four orthogonal constraints** that virtually never coincide across two *different* copies of the same composition.

---

## 2. The 4-Pillar Precision Architecture for Indirect Joins (`(+)`)

To achieve high precision (`Precision@25 ≥ 65–75%`) without drowning in parallel copies, build a dedicated **Indirect-Join Bayes-Factor Engine (v9.0)** around four orthogonal pillars:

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

## 3. Exact Ground-Truth Benchmark & Evaluation Protocol for Opus 5.6

Do **NOT** train or tune on heuristics alone! Build an exact ground-truth indirect-join benchmark first:
1. **Harvest Ground-Truth Indirect Joins (`(+)`):** Query the local `ebl_fragments.json` / eBL API (`https://www.ebl.lmu.de/api/fragments/...`) for all confirmed **indirect joins** (in eBL JSON, `joins` is a list of groups — **separate sub-lists inside `joins` represent confirmed indirect joins `(+)` of the same tablet that do not physically touch!** Look at `K.2208` in our `task-1703.log` earlier: `joins = [[K.2208, K.9434, Rm-II.136], [1879,0708.330]]` — `1879,0708.330` is a **confirmed indirect join (`(+)`)** to `K.2208+`!!).
   - **WHOA — READ THAT AGAIN!** eBL's live JSON **already encodes hundreds of confirmed ground-truth indirect joins (`(+)`)** as multi-group `joins` arrays!
2. **Construct Hard Negatives (THE Critical Step!):**
   - For every ground-truth indirect join `(A, B)`, generate **20 Hard Negatives `(A, N_k)`** sampled from:
     - **Parallel copies** of the same canonical composition (`// F` witnesses or high TF-IDF duplicates!),
     - **Same-genre, same-script, same-color** fragments (`Δab < 6`) from different tablets!
3. **Train a Calibrated Monotone Classifier / Bayes Factor** under strict **5-Fold `GroupKFold`** (grouped by tablet join-group):
   - Inputs: `[S_obv_patch, S_rev_patch, pitch_ratio, firing_hole_compat, rev_state_compat, th_compat, ortho_sim, canon_disjoint_bonus, rare_quirk_score, same_lot_prior]`.
   - **Hard Acceptance Bar before Running Full Sweep:**
     - `OOF AUC ≥ 0.88` on **Indirect GT vs Same-Genre Parallel-Copy Hard Negatives**, AND
     - `Precision@25 ≥ 0.70`!
4. **Mandatory Proof Plates for Indirect Joins (`(+)`):**
   - Render a **4-Panel Forensic Comparison Plate** (NOT jammed together!):
     - Panel 1: 1:1 Obverse A & B side-by-side with `10 mm` gap + scale bar
     - Panel 2: **4× Zoomed Wedge & Clay Temper Side-by-Side Tile** (3 top-matching `12×12 mm` patches from A directly next to their nearest patches in B!)
     - Panel 3: 1:1 `flipV` Reverse A & B side-by-side
     - Panel 4: Canonical line/column diagram showing disjoint spans `[a1..a2]` vs `[b1..b2]` and missing line gap `ΔL`!

---

## 4. Suggested First Sprint for Claude Opus 5.6

1. **Sprint 1 (Benchmark Harvest — ~30 min):** Parse `ebl_fragments.json` / eBL API to extract all multi-group confirmed `(+)` indirect joins + parallel-copy hard negatives (`results/indirect_gt_benchmark.json`).
2. **Sprint 2 (Self-Supervised Patch Encoder — ~1–2 hrs on GPU or fast CPU features):**
   - Extract `6.0 px/mm` interior `96×96` patches (keeping `joins == []` BM caliper `0.88–1.14×` rule and `len(joins) > 1` scale-bar rule from `LESSONS_LEARNED.md`!).
   - Train a DINOv2-small (or ResNet-34 / multi-scale Gabor + LBP + HOG + Lab patch baseline if CPU-only) contrastive scribe/clay fingerprint encoder on same-tablet vs different-tablet same-genre patches.
   - Measure standalone `S_obv_patch + S_rev_patch` AUC on Indirect GT vs Parallel-Copy Hard Negatives!
3. **Sprint 3 (Upgraded Anti-Duplicate + Disjoint Canonical Coordinate Matcher):**
   - Strip bilingual Sum/Akk interleaving and normalize logogram variants (`DU/GUB`, `U₄/UD`, `{im}/{tum₉}`, `KAM/KAM@v`) before computing overlap.
   - Use eBL `// L` canonical line citations + composition IDs to verify disjoint spans and physically plausible line gaps.
4. **Sprint 4 (Full-Nineveh `(+)` Sweep + Pure-Visual Untransliterated Pilot):**
   - Run the calibrated Indirect-Join Bayes-Factor engine across all `15,371` Nineveh fragments (specifically unlocking zero-text-overlap same-tablet joins AND `Obverse ↔ Reverse` / `Col. i ↔ Col. iii` indirect joins!).
   - Visually inspect 100% of top 30 4-panel proof plates before adding a single `(+)` pair to `viewer/nineveh_master_desk.html` (always with an explicit `8.0 mm` honest gap!).

---

## 5. Non-Negotiable Guardrails (Do Not Regress!)

- Never clamp multi-piece already-joined BM photos to 1889 Bezold single-piece calipers.
- Never apply unbounded `wb_gains` (`min(raw, bounded_wb)` always).
- Never use `20–85th` pct `L*` (use `55–85th` pct unscorched clay `L*` for 612 BCE fire scorch).
- Never use `flipH` on BM reverses (Mesopotamian tablets tumble top-over-bottom → `flipV`!).
- Never jam indirect `(+)` pairs together in 3D (always keep an explicit `8.0 mm` gap and `seam_pts = []`).
- Never add or purge models without inspecting zoomed proof plates AND full ATF!
