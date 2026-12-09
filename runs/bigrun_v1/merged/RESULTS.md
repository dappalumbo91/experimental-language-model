# Merged results

35 finished runs from 35 files; models: 7; seeds per model: old gate (core+learner): 5, hybrid K4, new signal: 5, hybrid K2, new signal: 5, hybrid K4, old signal: 5, learned only, new signal: 5, windowed transformer: 5, gated recurrence (GRU-style): 5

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
