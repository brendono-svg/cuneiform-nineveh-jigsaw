# Cuneiform Nineveh Jigsaw

Searches the British Museum's Kuyunjik (Nineveh) tablets for fragments that may belong together, using eBL transliterations and museum photographs. It looks for three kinds of pair:

| Symbol | Meaning | Code |
|---|---|---|
| `+` | the pieces touch | `engine/v8_precision/` |
| `(+)` | same tablet, not touching | `engine/v9_indirect/` |
| `(~)` | same scribe, different tablets | `engine/v9_indirect/` |

**Every pair here is a suggestion from photographs and text. None has been checked against the tablets.**

## See the results

Open `viewer/nineveh_workbench.html` in a browser. It is one file and works offline. The **Joined text** tab lets you read two pieces as one, line by line across the break, with the missing words filled in only where another tablet preserves them. In the Inspector, each pair shows the evidence for and against it, earlier scholarship, and measurements next to what unrelated fragments score.

The same list as text: [docs/DISCOVERIES_CATALOG.md](docs/DISCOVERIES_CATALOG.md).

## What was found

Of the 22 pairs, 9 are open leads with no link in eBL. Six were already proposed by scholars or linked in eBL notes, one is already published, four are doubtful, one is ruled out, and one is a known join used as a control. Details and credits are in the [catalogue](docs/DISCOVERIES_CATALOG.md).

## How well it works

- **First search step (text):** AUC 0.85 (95% range 0.78–0.92) on 57 known joins among 132,099 pairs. 38 of the 57 rank in the top 3,000.
- **Fit of touching edges: no better than chance.** On 49 known joins against 300 mismatched pairs, every measure (edge length, gap, line spacing, clay colour) had a range that includes 0.5. Real joins and mismatched pairs passed the full set of limits equally often, 14%. Treat the 3D fits as illustrations, not evidence. The test has limits: in joins of three or more pieces, the two fragments may not touch.
- **Same-tablet matching: weak, and the photographs add nothing measurable.** Telling 104 same-tablet pairs from 105 pairs of separate copies, the model scores AUC 0.61 (95% range 0.52–0.72) when both groups share a museum-number prefix. Photo features alone score 0.52, which is chance; text alone scores 0.62. An earlier figure of 0.79 came partly from a shortcut in the test.

## Text-only tools

These need no photographs, so they cover the whole collection in minutes.

- **Identify unlabelled fragments.** 7,933 fragments have no text type in the 2023 eBL snapshot. The tool gives 1,805 of them a type at 0.9 confidence or more. On hidden labels it is right 96% of the time at that level. Where eBL has since added its own label, 146 of 156 agree. About two in five of the suggestions looked up had since been labelled, so check eBL before calling one new. List: `results/text_joins/identified.json`.
- **Find joins from broken lines.** It looks for words and phrases that run from one fragment to another. For 969 fragments with a known partner, it put that partner in the top 10 for 187, out of 15,537 fragments. As a list of best pairs overall it is weak: 11 of its top 100 were real. Of its 81 best leads, 4 proved to be joins that eBL already lists and the program had not been told about, and an eBL note calls a fifth a direct join. That is a fair blind test. 73 have no link in eBL; most of those will be wrong. Side by side: [docs/TEXT_LEADS.md](docs/TEXT_LEADS.md).

## What has not been done

- **The large searches have not been re-run.** The 118-million-pair search and the v9 searches predate the January 2027 bug fixes. Their output in `results/` is kept as a record, and a new run would give a different shortlist.
- **Same-scribe matching has never been tested.** That needs tablets whose scribes are known.
- **A learned image model (such as DINOv2) and photos of the whole collection.** Both are in the [plan](docs/INDIRECT_JOINS_OPUS_HANDOFF.md).
- **No licence has been chosen** for the code. Photographs belong to the Trustees of the British Museum; transliterations and notes come from eBL. Check their terms before republishing.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python -m pytest -q tests                     # needs no downloads
python engine/build_unified_workbench.py      # rebuild the viewer from the committed data

scripts/regenerate_v9.sh                      # everything from public sources; FROM=<stage> resumes
```

Photos are fetched from eBL one at a time, 10 seconds apart, so the full set of 2,883 takes about nine hours. CDLI asks automated clients to wait 60 seconds, so it is only the fallback. Please keep these delays (`JIGSAW_EBL_DELAY`, `JIGSAW_CDLI_DELAY`).

Folders can be moved with `JIGSAW_DATA`, `JIGSAW_IMAGES`, `JIGSAW_WORK` and `JIGSAW_ARTIFACTS`.

## Where things are

| Path | What it holds |
|---|---|
| `seed/workbench_pairs.json` | The pairs: status, evidence, prior work. Edit this by hand. |
| `seed/ebl_live_workbench.json` | eBL joins, notes and text for those fragments, with the date checked |
| `engine/measure_pairs.py` | Measures the pairs, and measures unrelated pairs for comparison |
| `engine/build_unified_workbench.py`, `engine/workbench_template.html` | Build the viewer |
| `engine/ebl_client.py` | The only code that talks to eBL or CDLI |
| `engine/common.py`, `engine/jigsaw_paths.py` | Shared helpers and folder locations |
| `engine/v7_nineveh/` | First search step (text) |
| `engine/v8_precision/`, `engine/v9_indirect/` | Touching and non-touching engines |
| `engine/text_joins/` | Text-only tools: identify fragments, match broken lines |
| `engine/archive/` | Old scripts nothing uses |
| `results/` | Benchmark and search output |
| `viewer/nineveh_master_desk.html`, `viewer/nineveh_indirect_desk.html` | Old viewers, out of date and marked as such |

Source data: eBL snapshot [10.5281/zenodo.10018951](https://doi.org/10.5281/zenodo.10018951).

More: [lessons learned](docs/LESSONS_LEARNED.md), [playbook for similar datasets](docs/PLAYBOOK.md), [method](docs/METHODOLOGY_AND_ARCHITECTURE.md), [notes for Claude](CLAUDE.md).
