# CLAUDE.md

A workbench for finding cuneiform fragments in the Nineveh / Kuyunjik collection (British Museum) that belong together. Read [`README.md`](README.md) for current results and [`docs/LESSONS_LEARNED.md`](docs/LESSONS_LEARNED.md), above all section 6, before changing an engine or the viewer.

## 1. Rules that keep the evidence honest

1. **Check eBL joins and notes before calling anything new.** Use `ebl_client.join_status`. `unknown` (a failed lookup) is never "unjoined".
2. **Viewer numbers come from `results/`, never typed in.** If something was not measured, say so.
3. **The touching-edge fit does not work yet.** It scores at chance on known joins (`results/geometry_calibration.json`). Never use it to promote a pair.
4. **Quote a measurement with its comparison.** `engine/measure_pairs.py calibrate` shows how often unrelated fragments score as well.
5. **The v9 score is a ranking, not a probability.** It has not been tested for recognising scribes.
6. **Split train and test by tablet on both sides of a pair**, and report same-prefix pairs, so the museum number cannot give the answer away.
7. **Only `engine/ebl_client.py` contacts eBL or CDLI.** Keep its delays and never run two downloaders at once.
8. **Credit earlier proposals** in `prior_work`. The build fails for `published` or `proposed` pairs without it, and for any status that contradicts the eBL snapshot.

## 2. Common commands

```bash
python -m pytest -q tests                        # fast, no data needed
python engine/build_unified_workbench.py         # seed + results + media -> viewer and catalogue
python engine/measure_pairs.py calibrate         # known joins vs mismatched pairs (needs photos)
python engine/measure_pairs.py workbench         # measure the pairs in the viewer
python engine/v9_indirect/train_benchmark_indirect_v9.py
python engine/text_joins/identify.py             # suggest text types (~3 min); check_identified.py compares with eBL now
python engine/text_joins/broken_lines.py         # text-only join search (~5 min), then:
python engine/text_joins/rank_joins.py           #   re-rank and test on known joins (~3 min)
python engine/text_joins/show_leads.py           #   check eBL, write docs/TEXT_LEADS.md
FROM=train scripts/regenerate_v9.sh              # data|photos|harvest|train|sweep|expand|desk
```

**To change or add a pair:** edit `seed/workbench_pairs.json`, add its fragments to `seed/ebl_live_workbench.json` and its images to `viewer/workbench_media.json`, run `measure_pairs.py workbench`, rebuild, and commit the rebuilt viewer and catalogue (CI checks they match).

**Out of date:** `results/nineveh_v82_unified_resweep.json` and the other search outputs predate the January 2027 bug fixes. Re-run a search before quoting its shortlist.

## 3. Domain Context & Known Pitfalls to Watch Out For

Lessons from debugging on real tablets:

### Modeling & Forensics Pitfalls
1. **Direct (`+`) vs Indirect (`(+)` / `(~)`) separation:** `engine/v8_precision/` optimizes touching fracture interlock, while `engine/v9_indirect/` optimizes non-touching scribal hand, clay fabric, and disjoint text continuity. Keeping the modeling pipelines separate and combining them only in the viewer avoids mixing conflicting geometric assumptions.
2. **Multi-piece joined BM photos vs 1889 Bezold calipers:** Many BM photos already show historical multi-piece joins (`len(ebl['joins']) > 1`, even when `fid` lacks a trailing `+`). Clamping those to pre-join single-piece calipers shrinks them artificially; we only apply the `0.88–1.14×` caliper override when `joins == []` in live eBL.
3. **White-balance gain instability:** Shadowed or cropped BM scale bars can cause unbounded `wb_gains` to blow up clay color deltas. Taking `min(raw_Lab, bounded_wb_Lab)` with gains clipped to `[0.85, 1.22]` solved this reliably.
4. **612 BCE fire scorch:** Many real joining tablets have heavy soot on one half. Sampling clay lightness around the **`55–85th` percentile `L*`** (unscorched surface) avoids false rejections that happen with `20–85th`.
5. **BM reverse orientation (`flipV`):** Mesopotamian tablets tumble top-over-bottom around the X-axis, so BM fatcross reverses map via vertical flip (`flipV`) rather than horizontal flip (`flipH`), typically giving obverse-vs-reverse silhouette IoU `>= 0.52`.
6. **Visual honesty for non-touching pairs:** Keeping an explicit `8–10 mm` gap (`seam_pts = []` in 3D) on indirect `(+)` and same-scribe `(~)` pairs makes it visually obvious that no physical edge contact is claimed.
7. **`(+)` Same-Tablet vs `(~)` Same-Scribe:** Matching hand, clay, and pitch with different canonical content or intact colophons indicates `(~)` same scribe rather than `(+)`. Checking live eBL (`joins`, `notes`, parallel `//` citations) prevents reporting already-joined or duplicate-copy pairs.
8. **Visual + full-ATF audit:** Automated filters previously missed parallel copies and threw out pairs later judged plausible (`NJ-NB-0186`, `NJ-15K-030`, `NJ-V7-03`), so inspecting zoomed proof plates (3× seam / 4× loupe) alongside full ATF before promoting or purging candidates has been essential.
9. **Leak-free evaluation & repo hygiene:** Evaluating under **5-fold `GroupKFold`** grouped by tablet/join-group (fitting scalers/PCA/LDA/whiteners inside each fold) keeps benchmarks honest. Large binaries/caches (`.pkl`, `.jpg`, `.sqlite`, `data/`, `work/`) are gitignored.

### Viewer
- `viewer/nineveh_workbench.html` is one self-contained file: no CDNs, no external requests. Edit `engine/workbench_template.html`, not the output.
- Keep touch handling scoped to the 3D canvas and the zoomed plate, so phones can still scroll the page.
- Check 390 px and desktop widths in a real browser after changing the layout.

## 4. What to do next

1. Make edge fitting beat chance on known joins, starting with two-piece joins whose photos show the break. Until then the v8 shortlist means little.
2. Raise the precision of the text-only join search (`results/text_joins/join_metrics.json`): refrains, fixed first columns and star or stone lists cause most false leads. Then re-run the v8.2 and v9 searches with the fixed code.
3. Collect tablets with known scribes, so same-scribe matching can be tested.
4. Try a learned image encoder at a fixed 6 px/mm on photos only, against the same-prefix benchmark.
5. Fetch the rest of the Kuyunjik photos (about 12,000 more, roughly 35 hours at the polite rate).
6. Classify intact rims and reverse surfaces from photos instead of transliteration flags.

Background for 4 to 6: [`docs/INDIRECT_JOINS_OPUS_HANDOFF.md`](docs/INDIRECT_JOINS_OPUS_HANDOFF.md).
