# Nineveh Joins

Finds broken tablets from King Ashurbanipal's library at Nineveh that may fit back together, and shows each pair so a person can judge it.

**Open [`viewer/index.html`](viewer/index.html) in a browser.** It is one file and works offline. For each pair you can:

- drag the two photographs together at true scale
- read the text across the break
- see why they may belong together, and what could prove it wrong
- see who suggested the join first
- record your verdict, and export your notes for a curator

## What it shows

| Group | Pairs |
|---|---|
| New: no link in eBL | K.2466 + K.7907, K.6215 + K.12202, K.10834 + K.6520, 1879,0708.246 + Rm-II.597 |
| Suggested by scholars, and supported here | K.4497 + K.15968, K.14469 + K.15555, DT.223 (+) K.6459, K.1972 + K.6872 |
| Possible, but not proven | K.18918 (+) K.8678 (eight pieces in all), K.5302 (+) K.7613 |
| Known joins the search found by itself | K.17130 + K.6474, K.11284 + K.7137, K.16940 + K.12121, K.10774 + K.10886 |

`+` means the pieces should touch, and `(+)` means one tablet without a confirmed edge.

**The new pairs are suggestions.** None has been tried against the tablets in the museum, which is the only real test.

## How it works

1. **Search the text.** When a line breaks off, `engine/text_joins/` looks for a fragment whose line carries on, using phrases that survive complete on other tablets. It also places fragments in better preserved copies of the same text, and checks whether two of them cover neighbouring parts without overlapping.
2. **Filter.** Either three different lines must run on, or both pieces must fit next to each other in a better preserved copy. They must also share a script and a kind of text. 166 pairs have passed, counting earlier runs.
3. **Check eBL.** It already joined 8 of the 166, which the program had not been told, and mentions 18 more in its notes.
4. **Review by hand.** All were read through, and the most promising checked line by line. Where the text still looked convincing, the photographs were compared for line spacing, ruled lines and edges. The verdicts are in [docs/TEXT_LEADS.md](docs/TEXT_LEADS.md).

Four pairs did not come from this search but from comparing photographs or from scholars' notes: the eclipse omens, the water-clock table and the two possible pairs. They were reviewed the same way.

## How well it works

| Test | Result |
|---|---|
| Put the known partner first, out of 15,537 fragments | 57 of 969 |
| Put the known partner in the top ten | 199 of 969 |
| Top 100 pairs overall that are real joins | 9 |
| Real joins among known tablets that pass the filter in step 2 | 4 of 55 |
| Known joins that the script and text-type filter would wrongly drop | 17 of 642 |
| Neural network trained on artificial breaks | no useful gain on real joins, so not used |
| Matching the broken edges by computer | no better than chance |
| Matching tablets by photo features (colour, surface, line spacing) | no better than chance |

So the search finds candidates, and the hand review matters more than any score. The figures are in `results/text_joins/join_metrics.json`, `results/text_joins/neural_test.json`, `results/geometry_calibration.json` and `results/v9_indirect/`.

A second tool suggests a text type for 1,805 unlabelled fragments. Where eBL has since added its own label, 146 of 156 agree. The list is `results/text_joins/identified.json`.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python -m pytest -q tests                  # needs no downloads
python engine/build_app.py                 # rebuild the app from the committed data

scripts/regenerate_v9.sh                   # fetch the data and photos, and rerun the photo tests
python engine/text_joins/broken_lines.py   # the text search, then placement.py, rank_joins.py and show_leads.py
python engine/text_joins/app_data.py       # refresh eBL status, text and pictures for the pairs in the app
```

Photos come from eBL one at a time, 10 seconds apart. Please keep that delay.

## Where things are

| Path | What it holds |
|---|---|
| `seed/joins.json` | The pairs in the app: title, reasons, doubts, credit, position. Edit by hand. |
| `seed/reviewed_leads.json` | Pairs reviewed and turned down, with the reason |
| `engine/app_template.html`, `engine/build_app.py` | The app and its build |
| `engine/text_joins/` | Text search, filters, cut-out pictures, text-type tool |
| `engine/ebl_client.py` | The only code that talks to eBL or CDLI |
| `engine/measure_pairs.py` | Tests edge matching against known joins |
| `engine/v7_nineveh/`, `engine/v8_precision/`, `engine/v9_indirect/` | Photo-based engines (experimental; they do not beat chance) |
| `archive/`, `engine/archive/`, `engine/early_prototypes/` | Superseded work. Do not quote numbers from it. |

More: [lessons learned](docs/LESSONS_LEARNED.md), [playbook for similar datasets](docs/PLAYBOOK.md), [rules for assistants](CLAUDE.md).

## Sources and rights

Transliterations, notes and photographs come from the [electronic Babylonian Library](https://www.ebl.lmu.de/) (snapshot [10.5281/zenodo.10018951](https://doi.org/10.5281/zenodo.10018951), plus current records). Photographs © The Trustees of the British Museum. No licence has been chosen for the code. Check the terms before republishing.
