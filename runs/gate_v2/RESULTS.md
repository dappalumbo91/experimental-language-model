# Anchor gate v2: delayed, out-of-window credit for the learned gate (2026-12-09, 13:29–14:02 EST)

**These are one-seed observations, not conclusions. No pass/fail rules were applied.**

**Setup.** All runs are core + learner (ClosedLoop) with the same settings as `gate_v1` and `e2e_1p5M`: 1.5M processed tokens (including practice replay), seed 1, B=16 × T=64, AdamW at peak lr 2e-3 with a cosine schedule, and the same validation, probe and control sets. Every run has the write cost at 0.01, the novelty check at cosine 0.9, and replace-if-weaker eviction. Hybrid runs add M = 4 extra writes when the learner's surprise fires.

**The two signals:**
- **v1 (`--signal 0`):** a straight-through gradient from the anchor's use inside the chunk it was written in. In that chunk the anchor is still inside the sliding window.
- **v2 (`--signal 1`):** delayed credit, counted only for uses after the anchor has left the window, for up to 16 chunks. Method and checks: [`DEVIATIONS.md`](../../DEVIATIONS.md) D22–D24.

**How the runs were done:**
- 8 runs, 4 at a time, each on 1 OpenMP thread, on a shared 8-core box.
- Wall time was 971–997 s per run and about 33 minutes in total.
- Tokens/s is comparable within this folder only.
- To reproduce, run `run_gate_v2.sh`. `summarize.py` prints the tables.

| gate | K | signal | val bpc | probe bpc | control bpc | control - probe | anchor writes / token | train tok/s | train wall s |
|---|---|---|---|---|---|---|---|---|---|
| hybrid | 2 | v1 in-chunk | 1.670 | 1.430 | 1.440 | 0.010 | 0.053 | 2008 | 748 |
| hybrid | 2 | v2 delayed | 1.669 | 1.425 | 1.448 | 0.023 | 0.043 | 2009 | 747 |
| hybrid | 4 | v1 in-chunk | 1.671 | 1.415 | 1.447 | 0.032 | 0.066 | 2046 | 734 |
| hybrid | 4 | v2 delayed | 1.669 | 1.427 | 1.447 | 0.021 | 0.054 | 2030 | 740 |
| hybrid | 8 | v1 in-chunk | 1.670 | 1.415 | 1.451 | 0.035 | 0.070 | 2012 | 746 |
| hybrid | 8 | v2 delayed | 1.669 | 1.420 | 1.442 | 0.021 | 0.061 | 2001 | 750 |
| learned | - | v1 in-chunk | 1.669 | 1.417 | 1.444 | 0.027 | 0.070 | 2045 | 734 |
| learned | - | v2 delayed | 1.668 | 1.419 | 1.443 | 0.024 | 0.062 | 2035 | 738 |

| gate | K | signal | fired candidates / token | writes | later attention mass per write | later benefit per write (nats) | total later benefit (nats) |
|---|---|---|---|---|---|---|---|
| hybrid | 2 | v1 | 0.285 | 71195 | 12.803 | -0.0221 | -1571 |
| hybrid | 2 | v2 | 0.258 | 57726 | 15.581 | -0.0215 | -1241 |
| hybrid | 4 | v1 | 0.311 | 89187 | 10.397 | -0.0159 | -1419 |
| hybrid | 4 | v2 | 0.251 | 73256 | 12.548 | -0.0160 | -1172 |
| hybrid | 8 | v1 | 0.265 | 94677 | 9.979 | -0.0150 | -1418 |
| hybrid | 8 | v2 | 0.277 | 82387 | 11.550 | -0.0167 | -1377 |
| learned | - | v1 | 0.259 | 94520 | 9.683 | -0.0154 | -1459 |
| learned | - | v2 | 0.251 | 83151 | 11.136 | -0.0147 | -1219 |

**Diagnostic columns.** "Later" means an anchor being attended while it is outside the 64-token window, measured on training chunks.
- **Attention mass per write:** the total attention probability that later queries (all layers and heads) gave to out-of-window anchors, divided by the number of anchor writes.
- **Benefit per write:** the first-order estimate of how much those later uses lowered the summed token loss, −dL/dω per use, summed and divided by writes. A negative value means that, to first order, removing those anchors would have lowered the loss.

## What was observed (one seed)
* **Prediction and retention did not change measurably.**
  - Val bpc was 1.668–1.671 for all 8 runs.
  - Control − probe was 0.010–0.035, with no consistent direction between v1 and v2.
* **Under v2 the gate wrote less, and the anchors it wrote were looked at more later.**
  - Writes per token were 10–19% lower with v2 in all 4 pairs (e.g. hybrid K=4: 0.066 → 0.054).
  - Later attention mass per write was 15–22% higher in all 4 pairs (e.g. 10.4 → 12.5).
  - The total out-of-window attention mass hardly changed (about 0.90–0.95 million in every run). So v2 got about the same later use from fewer writes. That is a weak sign of a more selective gate.
* **It did not get smarter in the sense that matters most (loss).**
  - The first-order benefit per write was slightly negative in every run, with or without v2: about −0.015 to −0.022 nats.
  - At this scale, the out-of-window anchors are attended to, but they do not reduce the loss to first order.
  - v2 did not change that per write. The total was less negative, but only because there were fewer writes.
  - This points at the anchors' usefulness, not at the gate. The model may need longer contexts, longer training, or stories where something from more than 64 bytes back matters, before anchors pay off.
* **The delayed credit is a small gradient.** The total |credit| reaching the salience weights over a whole run was 0.59–0.91. The write cost probably dominates the gate's training signal. Its relative weight is a starting guess.

## How big is the noise? (rounding alone)
The v1 runs here use mathematically the same code as `gate_v1`. But the gate v2 code changed how the compiler rounds one expression (a fused multiply-add), so the runs are not bit-identical. Comparing them shows how much these numbers move from rounding alone:

| v1 run | gate_v1 val / writes | gate_v2 val / writes |
|---|---|---|
| learned | 1.673 / 0.069 | 1.669 / 0.070 |
| hybrid K=2 | 1.670 / 0.045 | 1.670 / 0.053 |
| hybrid K=4 | 1.667 / 0.051 | 1.671 / 0.066 |
| hybrid K=8 | 1.674 / 0.069 | 1.670 / 0.070 |

Val bpc moves by up to 0.004 and writes per token by up to 0.015 with no real change at all. The v1 vs v2 differences in writes (0.008–0.012) are **the same size as this noise**. Only the consistent direction across all 4 pairs suggests they are real. Several seeds are needed to say anything firm.

## Caveats
* One seed, about 660K parameters, 1.5M tokens.
* "Benefit" is a first-order (gradient) estimate, not a measured with/without-anchor loss difference.
* The credit only trains the salience projection of the layer that wrote the anchor (D23).
* The horizon (16 chunks), K, M, the write cost and the novelty threshold are all starting guesses.
* Timings come from a shared box.
