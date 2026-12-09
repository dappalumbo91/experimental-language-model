# SMOKE RUN ONLY: long-range evals, end to end (2026-12-09)

**This is a wiring check, not a result.** One seed, 150,000 processed tokens per model (a tenth of the planned 1.5M),
so both models are still near the start of training. Nothing here supports any claim about which model is better.
Both runs used the mix `stories=0.7,recall=0.2,books=0.1` (starting guess), one CPU thread each, run at the same time on a shared box.

Command (both models):
`elmd_train --budget 150000 --evals 2 --threads 1 --seed 1 --ext_evals 2 --mix stories=0.7,recall=0.2,books=0.1`
plus `--model core_learner --gate hybrid --K 4 --M 4 --write_cost 0.01 --signal 1` or `--model transformer`.

What it shows: the generator, the mixed training data, the recall eval (per distance) and the long-context
bits-per-byte-by-position eval all run, log to jsonl, and merge. What it does not show: whether anything has learned to recall.
Both models' bits per byte on the answer digits (about 6.7 to 11.6) are *worse* than the 3.32 you would get by guessing digits
at random, i.e. they have not yet learned that the answer is four digits. The recall rate is 0 for both at every distance.

Timing (measured on this smoke run, 1 thread each, 2 runs at once): training ran at about 2,050 tokens/s (core) and 2,120 tokens/s (transformer);
each of the two long-range eval rounds (recall + long-bpc) took about 33 s.

Merged table (from `kaggle/merge_results.py`):


Mean ± sample standard deviation over seeds. Starting-guess settings; no pass/fail rule. See README for what each column means.

## Next-byte loss on held-out text (bits per byte, lower is better)

val = TinyStories-valid held-out stories; probe/control = the learner's probe vs control sets.

| model | seeds | val bpc | probe bpc | control bpc | params |
|---|---|---|---|---|---|
| hybrid K4, new signal | 1 | 2.540 (n=1) | 2.261 (n=1) | 2.315 (n=1) | 660,360 |
| windowed transformer | 1 | 2.990 (n=1) | 2.916 (n=1) | 2.944 (n=1) | 658,432 |

## Long-range recall: bits per byte on the 4 answer digits (chance on digits = 3.32; lower is better)

Column = nominal distance in bytes between the stored fact and the question. 32 sits inside the 64-token window.

| model | 32 | 128 | 256 | 1024 | 4096 |
|---|---|---|---|---|---|
| hybrid K4, new signal | 7.289 (n=1) | 7.330 (n=1) | 7.654 (n=1) | 7.771 (n=1) | 7.410 (n=1) |
| windowed transformer | 7.286 (n=1) | 6.680 (n=1) | 7.609 (n=1) | 7.123 (n=1) | 7.059 (n=1) |

### Recall rate (share of episodes where every answer digit was given probability above 1/2)

| model | 32 | 128 | 256 | 1024 | 4096 |
|---|---|---|---|---|---|
| hybrid K4, new signal | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) |
| windowed transformer | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) |

## Long-context bits per byte by position in a 16k-byte stretch of held-out PG-19 books (lower is better)

Column = byte position range within the stretch. Each stream starts with an empty state, so later positions have had more earlier text available to the model.

| model | 0-64 | 64-256 | 256-1024 | 1024-4096 | 4096-16384 |
|---|---|---|---|---|---|
| hybrid K4, new signal | 3.855 (n=1) | 4.555 (n=1) | 4.232 (n=1) | 3.787 (n=1) | 3.431 (n=1) |
| windowed transformer | 4.057 (n=1) | 4.778 (n=1) | 4.470 (n=1) | 3.971 (n=1) | 3.587 (n=1) |

## Cost

| model | train tok/s (1 thread) | train wall s | total wall s (incl. evals) | state bytes / stream at 64k context |
|---|---|---|---|---|
| hybrid K4, new signal | 2050 | 73 | n/a | 169,632 |
| windowed transformer | 2118 | 71 | n/a | 196,608 |

## Context each model can see directly

* **hybrid K4, new signal**: bounded: 64-token window + 16 anchor slots per head + recurrent oscillator/latch state, 169,632 bytes per stream
* **windowed transformer**: windowed: each token sees its own 64-token chunk plus the previous 64 tokens K/V per layer (direct reach 64-127 bytes; 3 stacked layers pass information on at most about 3x that); not full attention
