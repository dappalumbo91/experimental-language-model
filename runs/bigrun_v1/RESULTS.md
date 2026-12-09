# Bigger run v1: 7 models x 5 seeds on Kaggle's free CPUs (2026-12-09)

**Observations only. No pass/fail rule, winner or gate setting was chosen here; those are open decisions (see the README roadmap).**
All settings are starting guesses.

## What was run
* Five private Kaggle script kernels, `damianpalumbo/elmd-bigrun-seed1` ... `seed5`, built from this repo at tag `bigrun-v1` (commit 74ea9af).
  Each ran 7 models for its own seed with `runs/run_matrix.sh` (4 runs at once, 1 OpenMP thread each, Kaggle's shared CPUs).
  All five finished with status COMPLETE; started shortly after 14:31 EST on 2026-12-09; all five were COMPLETE by 16:37 EST.
  Kernel wall time: 5,813 s (seed 1), 6,386 s (2), 7,478 s (3), 6,036 s (4), 6,007 s (5). The structural checks in each kernel passed (0 failures).
* **n = 5 seeds per model** (35 runs). A seed changes the initial weights, the data order and the recall episodes (per `runs/run_matrix.sh`), so the paired table below compares models that share a seed number.
* Models: old gate (core+learner); hybrid K=4, M=4, write cost 0.01 with the new signal (`--signal 1`); hybrid K=2 with the new signal; hybrid K=4 with the old signal;
  learned-only gate with the new signal; windowed transformer; GRU-style recurrence. About 660K parameters each (658,432 to 660,360).
* Budget: 1.5M processed tokens per run, B=16 x T=64, AdamW, as in `runs/e2e_1p5M`. Data mix by processed tokens: 70% TinyStories, 20% generated long-range recall
  (distances 32, 128, 256, 1,024, 4,096 bytes), 10% book text (PG-19). For the core+learner models 156,160 of the 1.5M tokens (mean) were practice replay, so they saw 1,344,512 new tokens;
  the transformer and GRU saw 1,500,160 and had no replay.
* Evaluation: TinyStories held-out validation (1,000 stories); the learner's probe and control sets; recall (32 episodes per distance per seed, scored on the four answer digits);
  bits per byte by position in 16k-byte streams of 3 held-out PG-19 books (12 streams).
* Raw per-run `.jsonl` files and logs: [`raw/`](raw/). Tables below are produced by `python kaggle/merge_results.py runs/bigrun_v1/raw --out runs/bigrun_v1/merged`
  (also writes `merged/runs.csv` and `merged/merged.json`). The merge script was extended for this write-up (added the mean-probability table, anchor/compute table, paired table and control − probe); no existing number changed.

## Tables
Mean ± sample standard deviation over seeds. Starting-guess settings; no pass/fail rule. See README for what each column means.

## Next-byte loss on held-out text (bits per byte, lower is better)

val = TinyStories-valid held-out stories; probe/control = the learner's probe vs control sets.

| model | seeds | val bpc | probe bpc | control bpc | control − probe | params |
|---|---|---|---|---|---|---|
| old gate (core+learner) | 5 | 1.699 ± 0.011 | 1.424 ± 0.029 | 1.483 ± 0.008 | 0.059 ± 0.023 | 660,360 |
| hybrid K4, new signal | 5 | 1.696 ± 0.005 | 1.424 ± 0.027 | 1.476 ± 0.008 | 0.053 ± 0.025 | 660,360 |
| hybrid K2, new signal | 5 | 1.696 ± 0.007 | 1.417 ± 0.025 | 1.481 ± 0.005 | 0.064 ± 0.028 | 660,360 |
| hybrid K4, old signal | 5 | 1.699 ± 0.006 | 1.419 ± 0.032 | 1.481 ± 0.010 | 0.061 ± 0.031 | 660,360 |
| learned only, new signal | 5 | 1.693 ± 0.003 | 1.414 ± 0.027 | 1.477 ± 0.006 | 0.062 ± 0.029 | 660,360 |
| windowed transformer | 5 | 1.837 ± 0.011 | 1.672 ± 0.005 | 1.705 ± 0.015 | 0.032 ± 0.016 | 658,432 |
| gated recurrence (GRU-style) | 5 | 1.649 ± 0.012 | 1.463 ± 0.026 | 1.489 ± 0.016 | 0.026 ± 0.020 | 659,392 |

## Long-range recall: bits per byte on the 4 answer digits (chance on digits = 3.32; lower is better)

Column = nominal distance in bytes between the stored fact and the question. 32 sits inside the 64-token window.

| model | 32 | 128 | 256 | 1024 | 4096 |
|---|---|---|---|---|---|
| old gate (core+learner) | 3.481 ± 0.076 | 3.517 ± 0.060 | 3.511 ± 0.076 | 3.521 ± 0.102 | 3.503 ± 0.106 |
| hybrid K4, new signal | 3.436 ± 0.100 | 3.474 ± 0.073 | 3.535 ± 0.073 | 3.522 ± 0.110 | 3.479 ± 0.084 |
| hybrid K2, new signal | 3.448 ± 0.077 | 3.540 ± 0.102 | 3.517 ± 0.056 | 3.450 ± 0.081 | 3.511 ± 0.182 |
| hybrid K4, old signal | 3.492 ± 0.057 | 3.501 ± 0.068 | 3.487 ± 0.098 | 3.517 ± 0.118 | 3.501 ± 0.112 |
| learned only, new signal | 3.477 ± 0.103 | 3.499 ± 0.064 | 3.472 ± 0.076 | 3.496 ± 0.135 | 3.488 ± 0.101 |
| windowed transformer | 3.611 ± 0.112 | 3.587 ± 0.051 | 3.585 ± 0.077 | 3.588 ± 0.087 | 3.593 ± 0.107 |
| gated recurrence (GRU-style) | 3.572 ± 0.063 | 3.581 ± 0.035 | 3.584 ± 0.067 | 3.567 ± 0.090 | 3.584 ± 0.066 |

### Recall rate (share of episodes where every answer digit was given probability above 1/2)

| model | 32 | 128 | 256 | 1024 | 4096 |
|---|---|---|---|---|---|
| old gate (core+learner) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| hybrid K4, new signal | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| hybrid K2, new signal | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| hybrid K4, old signal | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| learned only, new signal | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| windowed transformer | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| gated recurrence (GRU-style) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

### Mean probability given to the correct answer digits (guessing at random = 0.10; higher is better)

| model | 32 | 128 | 256 | 1024 | 4096 |
|---|---|---|---|---|---|
| old gate (core+learner) | 0.099 ± 0.005 | 0.095 ± 0.005 | 0.095 ± 0.004 | 0.096 ± 0.006 | 0.098 ± 0.008 |
| hybrid K4, new signal | 0.101 ± 0.007 | 0.098 ± 0.005 | 0.093 ± 0.004 | 0.096 ± 0.007 | 0.099 ± 0.004 |
| hybrid K2, new signal | 0.100 ± 0.005 | 0.095 ± 0.005 | 0.094 ± 0.003 | 0.100 ± 0.006 | 0.098 ± 0.009 |
| hybrid K4, old signal | 0.098 ± 0.002 | 0.096 ± 0.004 | 0.096 ± 0.006 | 0.095 ± 0.008 | 0.098 ± 0.007 |
| learned only, new signal | 0.098 ± 0.006 | 0.097 ± 0.004 | 0.099 ± 0.005 | 0.097 ± 0.010 | 0.097 ± 0.006 |
| windowed transformer | 0.087 ± 0.006 | 0.089 ± 0.003 | 0.088 ± 0.004 | 0.089 ± 0.006 | 0.089 ± 0.006 |
| gated recurrence (GRU-style) | 0.089 ± 0.004 | 0.089 ± 0.002 | 0.088 ± 0.003 | 0.090 ± 0.006 | 0.089 ± 0.005 |

## Long-context bits per byte by position in a 16k-byte stretch of held-out PG-19 books (lower is better)

Column = byte position range within the stretch. Each stream starts with an empty state, so later positions have had more earlier text available to the model.

| model | 0-64 | 64-256 | 256-1024 | 1024-4096 | 4096-16384 |
|---|---|---|---|---|---|
| old gate (core+learner) | 3.361 ± 0.135 | 3.909 ± 0.255 | 3.381 ± 0.162 | 3.051 ± 0.095 | 2.849 ± 0.039 |
| hybrid K4, new signal | 3.340 ± 0.086 | 3.920 ± 0.174 | 3.324 ± 0.147 | 3.017 ± 0.084 | 2.837 ± 0.034 |
| hybrid K2, new signal | 3.387 ± 0.151 | 3.935 ± 0.221 | 3.332 ± 0.163 | 3.030 ± 0.101 | 2.848 ± 0.042 |
| hybrid K4, old signal | 3.355 ± 0.075 | 3.920 ± 0.196 | 3.330 ± 0.184 | 3.026 ± 0.104 | 2.846 ± 0.036 |
| learned only, new signal | 3.350 ± 0.090 | 3.932 ± 0.200 | 3.353 ± 0.133 | 3.037 ± 0.089 | 2.835 ± 0.041 |
| windowed transformer | 3.410 ± 0.109 | 3.907 ± 0.245 | 3.355 ± 0.314 | 3.074 ± 0.181 | 2.924 ± 0.027 |
| gated recurrence (GRU-style) | 3.370 ± 0.094 | 4.102 ± 0.204 | 3.375 ± 0.226 | 3.059 ± 0.144 | 2.827 ± 0.040 |

## Cost

| model | train tok/s (1 thread) | train wall s | total wall s (incl. evals) | state bytes / stream at 64k context |
|---|---|---|---|---|
| old gate (core+learner) | 662 ± 67 | 2288 | 3308 | 169,632 |
| hybrid K4, new signal | 662 ± 68 | 2290 | 3307 | 169,632 |
| hybrid K2, new signal | 662 ± 68 | 2289 | 3302 | 169,632 |
| hybrid K4, old signal | 663 ± 67 | 2286 | 3299 | 169,632 |
| learned only, new signal | 723 ± 71 | 2094 | 2875 | 169,632 |
| windowed transformer | 695 ± 67 | 2175 | 2996 | 196,608 |
| gated recurrence (GRU-style) | 756 ± 71 | 2000 | 2764 | 1,536 |

## Anchor writes and compute (from each run's own summary line)

Anchor writes per token = how many times the model stored a new anchor, divided by tokens processed (the old gate writes every candidate; 'n/a' = model has no anchors). FLOPs are the run's own estimates: forward per token, and total training.

| model | anchor writes / token | forward MFLOPs / token | training TFLOPs (est.) | train tokens | practice tokens | later-use benefit, nats per write (first-order estimate) |
|---|---|---|---|---|---|---|
| old gate (core+learner) | 1.462 ± 0.041 | 1.345 | 6.05 | 1,344,512 | 156,160 | -0.0003 ± 0.0001 |
| hybrid K4, new signal | 0.073 ± 0.006 | 1.345 | 6.05 | 1,344,512 | 156,160 | -0.0108 ± 0.0020 |
| hybrid K2, new signal | 0.061 ± 0.003 | 1.345 | 6.05 | 1,344,512 | 156,160 | -0.0136 ± 0.0021 |
| hybrid K4, old signal | 0.085 ± 0.009 | 1.345 | 6.05 | 1,344,512 | 156,160 | -0.0138 ± 0.0064 |
| learned only, new signal | 0.078 ± 0.012 | 1.345 | 6.05 | 1,344,512 | 156,160 | -0.0108 ± 0.0029 |
| windowed transformer | n/a | 1.401 | 6.31 | 1,500,160 | 0 | n/a |
| gated recurrence (GRU-style) | n/a | 1.257 | 5.66 | 1,500,160 | 0 | n/a |

## Paired differences against the old gate (same seed number; mean ± sd of the 5 per-seed differences, model minus old gate)

Negative = lower than the old gate. Compare each mean with its sd: a gap smaller than the sd is within seed-to-seed spread.

| model | val bpc | probe bpc | control bpc |
|---|---|---|---|
| hybrid K4, new signal | -0.003 ± 0.007 | -0.000 ± 0.007 | -0.006 ± 0.011 |
| hybrid K2, new signal | -0.003 ± 0.007 | -0.007 ± 0.012 | -0.002 ± 0.010 |
| hybrid K4, old signal | -0.000 ± 0.010 | -0.005 ± 0.011 | -0.002 ± 0.012 |
| learned only, new signal | -0.006 ± 0.009 | -0.009 ± 0.008 | -0.006 ± 0.011 |
| windowed transformer | 0.138 ± 0.002 | 0.249 ± 0.026 | 0.222 ± 0.020 |
| gated recurrence (GRU-style) | -0.050 ± 0.010 | 0.040 ± 0.027 | 0.007 ± 0.016 |

## Context each model can see directly

* **old gate (core+learner)**: bounded: 64-token window + 16 anchor slots per head + recurrent oscillator/latch state, 169,632 bytes per stream
* **hybrid K4, new signal**: bounded: 64-token window + 16 anchor slots per head + recurrent oscillator/latch state, 169,632 bytes per stream
* **hybrid K2, new signal**: bounded: 64-token window + 16 anchor slots per head + recurrent oscillator/latch state, 169,632 bytes per stream
* **hybrid K4, old signal**: bounded: 64-token window + 16 anchor slots per head + recurrent oscillator/latch state, 169,632 bytes per stream
* **learned only, new signal**: bounded: 64-token window + 16 anchor slots per head + recurrent oscillator/latch state, 169,632 bytes per stream
* **windowed transformer**: windowed: each token sees its own 64-token chunk plus the previous 64 tokens K/V per layer (direct reach 64-127 bytes; 3 stacked layers pass information on at most about 3x that); not full attention
* **gated recurrence (GRU-style)**: recurrent state of 1536 bytes per stream, unbounded reach in principle

## What the numbers show (description only)

**Next-byte loss (val bpc).**
* The five core+learner models span 1.693 to 1.699, a range of 0.006. The seed-to-seed sd of each is 0.003 to 0.011, so the gaps among them are the same size as the noise.
  The paired differences against the old gate (-0.006 to 0.000) are smaller than their own sd (0.007 to 0.010).
* The GRU-style model is lower (1.649 ± 0.012; paired -0.050 ± 0.010 against the old gate), about 5 sd. The windowed transformer is higher (1.837 ± 0.011; paired +0.138 ± 0.002).
* Probe bpc: the five core models lie within 1.414 to 1.424 with sd 0.025 to 0.032, so they are not separable. GRU 1.463 ± 0.026, transformer 1.672 ± 0.005.
* Control − probe (a rough retention hint): 0.053 to 0.064 for the core models, each with an sd of 0.023 to 0.031; 0.032 ± 0.016 (transformer) and 0.026 ± 0.020 (GRU).
  The core-vs-baseline gap (about 0.03) is about one sd. With n=5 the sd itself is rough.

**Long-range recall (generated test).**
* Recall rate is **0.000 for every model at every distance in every seed** (0 of 5 x 32 episodes at each distance, for each of the 7 models).
* Bits per byte on the answer digits is above the 3.32 random-guess level for every model at every distance (core models 3.44 to 3.54, transformer 3.59 to 3.61, GRU 3.57 to 3.58).
  The mean probability given to the correct digits is 0.093 to 0.101 for the core models and 0.087 to 0.090 for the baselines, against 0.10 for random guessing.
* Nothing improves at the shortest distance (32 bytes, inside the 64-token window) compared with 4,096. So at this budget no model has learned the task, even where the answer is in view, and
  the distance columns cannot say anything about anchors. Differences between models here (up to about 0.1 bpc between core and baselines) are about one sd or less.

**Long-text loss by position (PG-19).**
* All models fall from about 3.0 to 3.1 (positions 1,024-4,096) to about 2.83 to 2.92 (4,096-16,384) as more earlier text is available. The core models and the GRU are within one sd of each other at every position.
* The transformer is higher at 4,096-16,384 (2.924 ± 0.027 vs 2.827 to 2.849, sd 0.027 to 0.042), a gap of roughly 2 to 3 sd. Its other positions overlap with the rest (sd up to 0.314).
* Every model's loss at 64-256 bytes (3.91 to 4.10) is higher than at 0-64 (3.34 to 3.41). I have not investigated why.

**Anchor writes and compute.**
* The old gate made 1.462 ± 0.041 anchor writes per token. The four learned/hybrid variants made 0.061 to 0.085 (17 to 24 times fewer), with no change in val bpc beyond noise.
* Among the four: K=2 0.061 ± 0.003, K=4 new signal 0.073 ± 0.006, learned only 0.078 ± 0.012, K=4 old signal 0.085 ± 0.009. The K=2 vs K=4 gap (0.012) is 2 to 4 times the sd of either; K=4 new vs old signal (0.012) is about 1.3 to 2 sd.
* The first-order estimate of the benefit from out-of-window anchors is slightly negative for every gate variant (-0.011 to -0.014 nats per write; old gate -0.0003), as in `gate_v1`/`gate_v2`. It is a gradient estimate, not a with/without test.
* Forward compute per token (run's own estimate): 1.345 MFLOPs (core+learner), 1.401 (transformer), 1.257 (GRU). State per stream: 169,632 bytes (core), 196,608 (transformer), 1,536 (GRU), the same at 1K and 64K context.
  The transformer's full-attention cache would be 201,327,000 bytes at 64K context.
* Speed: 662 to 756 train tokens/s per run with an sd of about 70 (one thread, Kaggle's shared CPU, 4 runs at once). Seed-to-seed spread (kernel wall time 5,813 to 7,478 s) is as large as the gap between models, and the job list was in model order, so
  the last three models (learned-only, transformer, GRU) probably shared the machine with fewer jobs. I did not verify that. Do not read the speed differences as model costs.

## Caveats
* Tiny scale: about 660K parameters, 1.5M tokens, 5 seeds. A sample sd from 5 values is itself rough.
* The recall task was not learned by any model, so this run does not test whether anchors help long-range recall. It can only be used to say that nothing changed on the ordinary and long-text losses.
* Practice replay: the core+learner models used about 10% of their budget on replay, so they saw fewer new tokens than the transformer and GRU.
* The windowed transformer sees at most about 128 bytes back directly; the GRU-style model has only its recurrent state (see the context notes above).
* Timings come from shared Kaggle machines and are not comparable with `runs/e2e_1p5M` or `runs/gate_v*`.
* All settings (K, M, write cost, novelty threshold, mix, distances, budget) are starting guesses, not tuned or chosen.
