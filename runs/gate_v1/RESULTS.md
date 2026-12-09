# Anchor write gate v1: CPU comparison (2026-12-09, 12:49–13:20 EST)

**These are one-seed observations, not conclusions. No pass/fail rules were applied.** All runs are core + learner
(ClosedLoop), with the same setup as `runs/e2e_1p5M`:
- TinyStories-valid.txt, byte tokenizer
- B=16 × T=64
- AdamW, peak lr 2e-3, cosine schedule
- seed 1
- 1.5M processed tokens, including practice replay
- final validation on 1,000 held-out stories

The probe and control sets are the same as before. The gate variants and their starting-guess numbers are described in [`DEVIATIONS.md`](../../DEVIATIONS.md), D17–D21. Reproduce with `runs/gate_v1/run_gate_v1.sh`. `summarize.py` prints these tables from the `.jsonl` files.

**How the 10 runs were scheduled:**
- In two batches of 5, each run on one OpenMP thread.
- On a shared 8-core box.
- Wall time per run was 898–943 s. Total wall time was about 31 minutes.
- Tokens/s is comparable within this folder only. The 1-thread runs are slower than the 8-thread runs in `e2e_1p5M`.

**Variants:**
- **old:** the original gate. It was rerun here with the new code. Its final val/probe/control (1.673 / 1.419 / 1.443) match the e2e_1p5M run to 3 decimals (e2e_1p5M had 1.673 / 1.418 / 1.446).
- **learned:** straight-through write gradient plus a write cost. No cap.
- **budget:** top-K per head per chunk.
- **surprise:** K = 0, so writes happen only in chunks where the learner's gated surprise fired, up to M per head.
- **hybrid:** learned + budget + surprise override.
- The repairs (the novelty check at cosine 0.9, and age-decayed replace-only-if-weaker) apply to every variant except "old".

| run | K | M | write cost | val bpc | probe bpc | control bpc | control - probe | anchor writes / token | train tok/s | train wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| core_learner | - | - | - | 1.673 | 1.419 | 1.443 | 0.024 | 1.459 | 2198 | 683 |
| core_learner_gate-budget_K4 | 4 | - | - | 1.670 | 1.424 | 1.446 | 0.022 | 0.187 | 2195 | 684 |
| core_learner_gate-hybrid_K2_M4_cost0.01 | 2 | 4 | 0.01 | 1.670 | 1.422 | 1.449 | 0.027 | 0.045 | 2133 | 704 |
| core_learner_gate-hybrid_K2_M4_cost0.05 | 2 | 4 | 0.05 | 1.681 | 1.437 | 1.447 | 0.010 | 0.002 | 2138 | 702 |
| core_learner_gate-hybrid_K4_M4_cost0.01 | 4 | 4 | 0.01 | 1.667 | 1.419 | 1.444 | 0.024 | 0.051 | 2197 | 683 |
| core_learner_gate-hybrid_K4_M4_cost0.05 | 4 | 4 | 0.05 | 1.680 | 1.425 | 1.449 | 0.024 | 0.003 | 2140 | 702 |
| core_learner_gate-hybrid_K8_M4_cost0.01 | 8 | 4 | 0.01 | 1.674 | 1.414 | 1.445 | 0.031 | 0.069 | 2139 | 702 |
| core_learner_gate-hybrid_K8_M4_cost0.05 | 8 | 4 | 0.05 | 1.677 | 1.425 | 1.457 | 0.032 | 0.005 | 2141 | 701 |
| core_learner_gate-learned_cost0.01 | - | - | 0.01 | 1.673 | 1.423 | 1.447 | 0.024 | 0.069 | 2202 | 682 |
| core_learner_gate-surprise_M4 | 0 | 4 | - | 1.665 | 1.421 | 1.438 | 0.017 | 0.028 | 2200 | 682 |

| run | fired candidates / token | budget-dropped | novelty-rejected | replace-skipped | chunks with surprise override | learner gate passed |
|---|---|---|---|---|---|---|
| core_learner | 1.459 | 0 | 0 | 0 | 158 | 158 |
| core_learner_gate-budget_K4 | 1.427 | 1245802 | 420755 | 16 | 160 | 160 |
| core_learner_gate-hybrid_K2_M4_cost0.01 | 0.307 | 178450 | 173004 | 0 | 157 | 157 |
| core_learner_gate-hybrid_K2_M4_cost0.05 | 0.048 | 39344 | 21788 | 0 | 159 | 159 |
| core_learner_gate-hybrid_K4_M4_cost0.01 | 0.254 | 71935 | 201513 | 0 | 153 | 153 |
| core_learner_gate-hybrid_K4_M4_cost0.05 | 0.049 | 24401 | 37626 | 0 | 151 | 151 |
| core_learner_gate-hybrid_K8_M4_cost0.01 | 0.282 | 10685 | 275849 | 29 | 151 | 151 |
| core_learner_gate-hybrid_K8_M4_cost0.05 | 0.049 | 3923 | 55776 | 0 | 159 | 159 |
| core_learner_gate-learned_cost0.01 | 0.276 | 0 | 278880 | 67 | 153 | 153 |
| core_learner_gate-surprise_M4 | 1.452 | 1871926 | 42809 | 0 | 157 | 157 |

The candidates column counts fired (token, head) pairs before the budget, novelty and replacement filters. It is per training token, summed over 2 layers × 4 heads.

"Chunks with surprise override" counts training chunks where the learner's gated surprise flag was set. The old, learned and budget gates ignore the flag.

## What was observed (one seed)
* **Writes dropped a lot with no visible cost in bpc.**
  - The old gate wrote 1.459 anchors per token.
  - Budget K=4 wrote 0.187.
  - The learned gate at cost 0.01 wrote 0.069.
  - Hybrid K=4 at cost 0.01 wrote 0.051.
  - Surprise-only wrote 0.028.
  - Final val bpc stayed between 1.665 and 1.673 for all five main variants. That spread is smaller than any seed noise we would expect, but seed noise has not been measured.
* **The learned gate makes the gate itself more selective.**
  - With write cost 0.01, fired candidates fell from about 1.45 per token to about 0.25–0.31.
  - At cost 0.05 they fell to about 0.05, and writes fell to 0.002–0.005 per token.
  - Cost 0.05 had the highest val bpc of the sweep (1.677–1.681, against 1.667–1.674 at cost 0.01). It is unclear whether that is a real effect or noise.
* **The budget mostly binds when training is not learning to be selective.** The budget-only run dropped 1,245,802 candidates; hybrid K=8 at cost 0.01 dropped only 10,685.
* **The retention probe** (control − probe) was 0.010–0.032 bpc across all runs, the same range as before. No variant clearly stands out.
* **Throughput** is essentially unchanged: 2,133–2,202 tok/s on 1 thread. Anchor writes are a tiny share of the compute.

## Caveats
* One seed, about 660K parameters, 1.5M tokens.
* The learned signal is weak by construction. An anchor written inside a chunk is still in the 64-token sliding window, and truncated BPTT cuts the signal from its later use (DEVIATIONS.md D17).
* The surprise override has a one-chunk lag.
* The novelty threshold (0.9), the replacement half-life (1024 tokens), K, M and the write cost are all starting guesses.
* Timings are from a shared box.
