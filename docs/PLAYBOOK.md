# Playbook: matching broken or scattered records

For future work on datasets like this one: papyrus scraps, ostraca, manuscript leaves, pottery sherds, or other tablet collections. Each rule comes from something that went wrong or right here. The details are in [LESSONS_LEARNED.md](LESSONS_LEARNED.md).

## Order of work

1. **Find the known answers first.** Before building a matcher, collect pairs already known to belong together. Look in live databases, not only data dumps: the eBL dump had no joins for Kuyunjik, while eBL's live join lists gave 642 usable pairs. The project spent seven versions tuning on 60.
2. **Build the chance comparison next.** Mix up the same fragments into false pairs and score those too. Do this before you look at any candidate.
3. **Test each signal alone.** Drop any signal that does not beat chance. Here, edge fitting, line spacing and clay colour did not, yet seven versions were built on them.
4. **Try the cheap signal first.** Text matching runs over the whole corpus in minutes. Photos took hours to fetch and added nothing measurable to touching joins.
5. **Ask what would convince an expert**, and compute that. An editor is persuaded by a word split across the break, so search for split words.
6. **Search everything, then check the best few against current scholarship**, including free-text notes.
7. **Report evidence against each candidate**, and keep the ones you reject.

8. **Judge the best few by hand, at true scale.** Use facts that do not depend on the matching words: line spacing, ruled lines, edge shape, script. Write down why each pair was turned down.

## How tests mislead

| Trap | What happened here | Guard |
|---|---|---|
| Shortcut in the test set | The museum-number prefix alone scored 0.74; the full model scored 0.79 | Score trivial features alone |
| Leakage between train and test | Pairs were split by one fragment, so the other was seen in training | Split by whole object, on both sides |
| One object dominates | One tablet supplied a quarter of the positives | Cap pairs per object; resample objects for ranges |
| Broken control | The control photo already showed both pieces glued together | Look at the raw images yourself |
| Best of many fits | The solver always finds a good-looking fit | Compare with the best fit of false pairs |
| Zero means "failed" | A correlation of 0.0 was "could not compute" | Return nothing when nothing was measured |
| Known pairs that cannot show the signal | Members of a large join may not touch each other | Know what share of positives your method could ever find |
| Unlabelled items differ from labelled ones | Unclassified fragments are half as long | Re-weight the test to match, and find an independent check |

## Text

- **Parallel copies are the main false positive.** Two copies of one work look more alike than two halves of one tablet. Long shared runs of text point to copies.
- **Keep the state of each sign** (whole, broken through, lost). Editors' restorations are not evidence.
- **Repetition is not extra evidence, but do not simply divide it out.** Counting repeated line endings once cut the true partners found in the top 10 from 44 to 31. Let a trained re-ranker use repetition as one input.
- **Build language statistics without the test tablets.**
- **Report two success rates.** "Is the partner in this fragment's top 10?" and "how many of the best 100 pairs overall are right?" are different questions. Here the first was 187 of 969 fragments and the second 11 of 100. The first suits a scholar working on one fragment; the second decides whether you can publish a list.
- **Count different evidence, not repeated evidence.** Seven lines that break in the same formula are one clue.
- **Show the reader the join, not the score.** Put the two pieces side by side with the break in the middle, each in its own colour. Fill a gap only from a named third copy, and mark editors' guesses as guesses. Include a few known joins, so the reader learns what a real one looks like.
- **Test an idea that looks convincing before relying on it.** "Another copy preserves the words across the break" looked decisive in examples and added nothing measurable.
- **Identify before you join.** Sorting unlabelled pieces by text type took minutes, was right over 90% of the time at high confidence, and is useful even if no join is ever found.

## Working with sources

- One client module, one request at a time, at the delay the site asks for. Save every response with its date.
- **Check the leads even if you expect to lose some.** Leads that turn out to be already known are a blind test of the method. Here 4 of 81 were.
- **Use later updates as a free test.** Train on an old snapshot, then see whether the source's newer entries agree. Nobody could have leaked them into your training data.
- Start slow downloads first, in an order that makes partial data useful, and do the text work meanwhile.
- Wait on the files themselves, not on a line in a log. A loose log match here started a test with 8 of 60 pairs.
- Pin versions that exist on the public package index, and run the tests in a clean environment.

## Words

- "Candidate" until someone has checked the objects. Record who proposed a pair first.
- Give each score's meaning: a ranking is not a probability.
- Write down failures with their numbers. They save the next attempt the most time.
