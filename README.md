# experimental-language-model

[![ci](https://github.com/dappalumbo91/experimental-language-model/actions/workflows/ci.yml/badge.svg)](https://github.com/dappalumbo91/experimental-language-model/actions/workflows/ci.yml)

An experiment in building a small language model whose memory does not grow as the text gets longer, and which
decides *for itself* what is worth keeping. It has two parts that talk through a small, fixed interface: a
**core** (a recurrent "main brain" with a bounded memory) and a **learner** (a separate controller that watches
the core's errors, decides what to practise and when, and nudges the core's settings). The goal is a model that
predicts well, keeps what it learned over time, and gets there cheaply. This repository is the first working
baseline: everything is written from scratch in C++20 (no deep-learning framework), trains end to end on a CPU,
and is measured against two baselines of the same size.

**Status: early research code.** One seed, ~660K-parameter models, 1.5M training tokens. Read the results as
observations, not conclusions.

## Architecture

```mermaid
flowchart LR
  D[Byte stream<br/>TinyStories] --> C
  subgraph CORE["Core (Track 1): bounded-memory recurrent model"]
    direction TB
    E[Byte embedding] --> L1[Layer x2:<br/>oscillator state + latch<br/>+ refractory salience gate]
    L1 --> W[Sliding window +<br/>anchor memory<br/>attention]
    W --> H[Output head]
  end
  C[Plug<br/>interface.hpp] --- CORE
  C -- "report: loss, gate stats, state" --> LR
  subgraph LEARNER["Learner (Track 2)"]
    direction TB
    S[Surprise gate:<br/>belief shift AND error above baseline] --> K[Knob mapping]
    SCH[Spaced + interleaved<br/>practice scheduler]
    SM[Schema store CSR<br/>+ do-probes]
  end
  LR[ ] -.- LEARNER
  LEARNER -- "knobs: learning rate, write threshold,<br/>salience boost, time scale" --> C
  LEARNER -- "practice batches" --> C
```

* **Core.** Per layer: a complex oscillator state with a learned decay and phase (two timescales), a bistable
  latch clamped to [-1, 1], and a per-head salience score with a refractory cool-down. Heads whose score fires write
  their key/value into a small *anchor* bank (16 slots per head); attention covers the last 64 tokens plus the
  anchors. State size is fixed, whatever the context length.
* **Learner.** The *surprise gate* counts a chunk as surprising only if the belief shift over byte-bigram
  hypotheses is large **and** the core's error is above its own running baseline. A spaced-repetition-style
  scheduler (FSRS-like retrievability, difficulty and stability) picks old stories to practise, interleaved
  across categories. A consolidation step builds small schemas, tests each edge with a counterfactual
  "do-probe", and stores them in a compressed-sparse-row (CSR) format. A nested-belief tracker (Sally-Anne style) is
  implemented and unit-tested but **not yet used in training**.
* **Plug.** `src/include/elmd/interface.hpp` is the only thing the two sides share: fixed-layout messages for knobs,
  reports, episodes, schemas and practice batches, plus an off switch that makes the core behave exactly like the
  bare core (checked by a unit test). Spec: [`plan/interface_spec.md`](plan/interface_spec.md).
* **Training.** Truncated backpropagation through time (64-token chunks) with surrogate gradients for the hard
  "fired" step, hand-written forward and backward passes, AdamW. A finite-difference gradient check covers all three
  models.

Every place the code departs from the original design notes, and why, is listed in
[`DEVIATIONS.md`](DEVIATIONS.md). Many constants are labelled starting guesses there.

## Current results

First end-to-end run, 2026-12-09. Data: `TinyStories-valid.txt` (19.4 MB), byte-level tokenizer. All four runs: B=16
streams x T=64, AdamW (peak lr 2e-3, cosine decay), seed 1, a budget of 1.5M tokens processed, final validation on
1,000 held-out stories. "bpc" = bits per byte (lower is better). Full table, learner counters and per-evaluation
curves: [`runs/e2e_1p5M/RESULTS.md`](runs/e2e_1p5M/RESULTS.md) and the `.jsonl` files beside it.

| run | params | val bpc | probe bpc | control bpc | control - probe | train tok/s | state bytes per stream (any context) | anchor writes / 1k tokens |
|---|---|---|---|---|---|---|---|---|
| core (learner off) | 660,360 | 1.660 | 1.492 | 1.515 | 0.024 | 6,115 | 169,632 | 1,452 |
| core + learner | 660,360 | 1.673 | 1.418 | 1.446 | 0.028 | 5,694 | 169,632 | 1,451 |
| dense transformer baseline | 658,432 | 1.806 | 1.739 | 1.742 | 0.003 | 8,216 | 196,608 | n/a |
| gated recurrence baseline | 659,392 | 1.619 | 1.460 | 1.461 | 0.002 | 7,454 | 1,536 | n/a |

*Probe* = the first 256 bytes of stories each training stream saw first, read from a fresh state; *control* = the
same measurement on 64 never-seen stories.

**Honest caveats**

* **One seed, tiny scale.** About 660K parameters, 1.5M tokens. Differences of 0.01-0.02 bpc may be seed noise; this
  has not been checked. The plain gated-recurrence baseline is slightly *ahead* of the core in this run.
* **core + learner is charged for its practice.** 156,800 of its 1.5M tokens were replays, so it saw fewer new
  tokens than the core. It has the lowest probe bpc, which fits rehearsing early stories, but the gap is small.
* **The retention signal is weak.** The probe-vs-control gap is 0.02-0.03 bpc for the core runs and 0.002-0.003
  for the baselines. Its noise level is unknown, so treat it as a hint.
* **The transformer baseline is windowed.** It is a 3-layer pre-norm transformer with ALiBi, attending to its own
  chunk plus a detached memory of the previous 64 tokens (Transformer-XL style), so at most about 128 tokens back. It
  is not a full-attention transformer; a full KV cache at 64K tokens would need 201,326,592 bytes per stream.
* **Timings are rough.** Throughput was measured on an 8-core CPU box that was shared with other jobs.
* **The original anchor gate was not selective.** It made about 1.45 anchor writes per token across 8 (layer, head)
  pairs, so the anchor memory turned over quickly. Gate v1 (below) addresses this.
* **CUDA is untested.** The kernels exist but have never been compiled or run.

### Anchor write gate v1

The hybrid gate (2026-12-09) has three parts:
- **Learned:** a straight-through write gradient plus a write cost.
- **Fixed budget:** at most K writes per head per chunk.
- **Surprise override:** up to M extra writes when the learner's gated surprise fires.

It also adds a near-duplicate check and replace-only-if-weaker eviction. Each part can be switched on alone (`elmd_train --gate old|learned|budget|surprise|hybrid --K --M --write_cost`). All values are starting guesses.

All runs below are core + learner, 1.5M tokens, seed 1, one CPU thread per run. Full tables, gate counters and caveats: [`runs/gate_v1/RESULTS.md`](runs/gate_v1/RESULTS.md).

| gate | val bpc | probe bpc | control bpc | anchor writes / token | train tok/s (1 thread) |
|---|---|---|---|---|---|
| old | 1.673 | 1.419 | 1.443 | 1.459 | 2,198 |
| learned (cost 0.01) | 1.673 | 1.423 | 1.447 | 0.069 | 2,202 |
| budget (K=4) | 1.670 | 1.424 | 1.446 | 0.187 | 2,195 |
| surprise only (M=4) | 1.665 | 1.421 | 1.438 | 0.028 | 2,200 |
| hybrid (K=4, M=4, cost 0.01) | 1.667 | 1.419 | 1.444 | 0.051 | 2,197 |

With one seed, anchor writes fell by 8–50× while validation bpc stayed within 0.01. The variants can't be told apart
on prediction or retention until several seeds are run. In a small hybrid sweep (K = 2, 4, 8; cost = 0.01, 0.05):
- Cost 0.05 cut writes to 0.002–0.005 per token, with val bpc of 1.677–1.681.
- Cost 0.01 gave 0.045–0.069 writes per token, with val bpc of 1.667–1.674.

### Anchor gate v2: a stronger learned signal

In gate v1, the learned part only saw an anchor being used inside its own chunk, where the sliding window already
holds the same token. Gate v2 (`--signal 1`) stores a small write-time *eligibility* for each anchor. Whenever the
anchor is used after it has left the window, it sends the exact gradient of that use back to the salience weights.
That is truncated backprop along the write path only, with eligibility traces (see DEVIATIONS.md D22–D24). A
finite-difference check covers it. Same setup as above, 8 runs; full tables and diagnostics are in
[`runs/gate_v2/RESULTS.md`](runs/gate_v2/RESULTS.md):

| gate (cost 0.01) | signal | val bpc | probe / control bpc | writes / token | later attention per write | later benefit per write (nats) |
|---|---|---|---|---|---|---|
| learned | v1 / v2 | 1.669 / 1.668 | 1.417/1.444 · 1.419/1.443 | 0.070 / 0.062 | 9.7 / 11.1 | -0.015 / -0.015 |
| hybrid K=2 | v1 / v2 | 1.670 / 1.669 | 1.430/1.440 · 1.425/1.448 | 0.053 / 0.043 | 12.8 / 15.6 | -0.022 / -0.022 |
| hybrid K=4 | v1 / v2 | 1.671 / 1.669 | 1.415/1.447 · 1.427/1.447 | 0.066 / 0.054 | 10.4 / 12.5 | -0.016 / -0.016 |
| hybrid K=8 | v1 / v2 | 1.670 / 1.669 | 1.415/1.451 · 1.420/1.442 | 0.070 / 0.061 | 10.0 / 11.6 | -0.015 / -0.017 |

With one seed:
- v2 wrote 10–19% fewer anchors and got 15–22% more later attention per anchor, in all four pairs.
- Prediction and retention did not change, and the first-order loss benefit of out-of-window anchors stayed slightly
  negative everywhere.
- So the gate became somewhat more selective, but at this scale the anchors themselves don't yet lower the loss.
- Rounding-only reruns move writes per token by up to 0.015, the same size as the v1/v2 gap. Several seeds are needed.

## Long-range tests and the bigger run

The runs above only ask whether anchors help on ordinary short stories, where a 64-token window is nearly enough. The next
run adds two tests where memory beyond the window matters, and trains and measures all seven models on both.

* **Generated recall test** (`src/data/recall.cpp`, deterministic from a seed). It plants key-value facts (`xzyd=1693 `), adds
  distractor text, then asks (` xzyd=`) after a controlled distance: 32 bytes (inside the 64-token window), 128, 256, 1,024 or 4,096
  (starting guesses). Only the four answer digits are scored. It reports, per distance, bits per byte on the answer (guessing digits at
  random is 3.32) and a recall rate (every digit given probability above 1/2). Task design follows the key-value recall idea of
  MQAR / Zoology (Arora et al. 2023, arXiv:2312.04927) and the controlled-distance retrieval of passkey retrieval (Mohtashami and Jaggi 2023, arXiv:2305.16300).
  It is a small adaptation, not a reproduction of either benchmark.
* **Real long text**: 8 public-domain books from the PG-19 test split (Rae et al. 2019, arXiv:1911.05507; 2.4 MB, pinned by SHA-256 in
  `scripts/data_manifest.txt`). Five are a training source, three are held out. The held-out books are scored as 16k-byte streams, with loss reported by position
  (0-64, 64-256, 256-1,024, 1,024-4,096, 4,096-16,384).
* **Training mix**: `--mix stories=0.7,recall=0.2,books=0.1` (shares of processed tokens, starting guess). Every model sees the same mix.
* **What each model can see (stated in every run summary).** The windowed transformer sees its own 64-token chunk plus the previous 64 tokens of keys and values
  in each layer (direct reach 64 to 127 bytes; three stacked layers can relay information at most about three times that). It has no other memory. The GRU-style model has only its
  recurrent state. The core adds 16 anchor slots per head. All are evaluated the same way, on the same streams.
* **Matrix**: 7 models (old gate; hybrid K4 / K2 with the new signal; hybrid K4 with the old signal; learned-only new signal; transformer; GRU) x 5 seeds,
  `runs/run_matrix.sh`; merged by `kaggle/merge_results.py` into mean ± sd tables. Kaggle kernels (one per seed) are in [`kaggle/`](kaggle/README.md); the run is reported below.
* A one-seed, 150k-token **smoke run** only checks the wiring: [`runs/smoke_longrange/RESULTS.md`](runs/smoke_longrange/RESULTS.md). At that size neither model has learned the recall task yet, so it says nothing about which is better.

### Bigger run v1 results (7 models x 5 seeds, Kaggle CPU, 2026-12-09)

Mean ± sd over 5 seeds; full tables, per-distance and per-position results and caveats in [`runs/bigrun_v1/RESULTS.md`](runs/bigrun_v1/RESULTS.md) (raw files in `runs/bigrun_v1/raw/`). No pass/fail rule or setting was chosen.

| model | val bpc | probe bpc | anchor writes / token | recall rate (all distances) |
|---|---|---|---|---|
| old gate | 1.699 ± 0.011 | 1.424 ± 0.029 | 1.462 ± 0.041 | 0 |
| hybrid K4, new signal | 1.696 ± 0.005 | 1.424 ± 0.027 | 0.073 ± 0.006 | 0 |
| hybrid K2, new signal | 1.696 ± 0.007 | 1.417 ± 0.025 | 0.061 ± 0.003 | 0 |
| hybrid K4, old signal | 1.699 ± 0.006 | 1.419 ± 0.032 | 0.085 ± 0.009 | 0 |
| learned only, new signal | 1.693 ± 0.003 | 1.414 ± 0.027 | 0.078 ± 0.012 | 0 |
| windowed transformer | 1.837 ± 0.011 | 1.672 ± 0.005 | n/a | 0 |
| GRU-style recurrence | 1.649 ± 0.012 | 1.463 ± 0.026 | n/a | 0 |

* The five core variants differ in val and probe bpc by less than the seed-to-seed sd. The gate variants made 17 to 24 times fewer anchor writes than the old gate.
* No model recalled any planted fact at any distance (0 correct in every seed), and every model scored worse than random guessing on the answer digits, even at 32 bytes. At 1.5M tokens the recall task was not learned, so this run cannot say whether anchors help with long-range recall.
* GRU-style recurrence has the lowest val bpc here and the windowed transformer the highest.

## Quick start

Linux, CPU (this is what has been built and run):

```bash
sudo apt-get install -y g++ cmake ninja-build        # g++ 11+; OpenMP optional
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure          # contract test, unit tests, gradient check (no dataset needed)

scripts/get_data.sh                                  # TinyStories-valid.txt (19.4 MB) + 8 PG-19 books (2.4 MB), checksum-verified
./build/elmd_train --model core --budget 1500000 --out runs/local     # also: core_learner, transformer, gru
runs/run_all.sh ./build/elmd_train                   # all four, as in the results above
```

Windows, MSVC (+ CUDA for an NVIDIA GPU): the CPU build is checked by CI on `windows-latest`. The CUDA build
(`-DELMD_CUDA=ON`, CUDA Toolkit 12.8+ for an RTX 50-series card, default arch `sm_120`) is **untested**; see
[`BUILD.md`](BUILD.md). Use `scripts/get_data.ps1` to fetch the data.

## Repository layout

| path | what |
|---|---|
| `src/include/elmd/` | headers: the plug (`interface.hpp`), models, learner, math, data |
| `src/nn/`, `src/models/` | matrix/optimizer code; the core, its plug, and the two baselines (manual forward/backward) |
| `src/learner/` | surprise gate, scheduler, schemas, CSR export |
| `src/data/`, `src/train/` | byte tokenizer, story / book streams, the recall generator, mixed data; the `elmd_train` program and its evals |
| `src/cuda/` | CUDA kernels for the core's recurrent scans (untested) |
| `src/tests/` | contract test, unit tests, gradient check, CUDA-vs-CPU check |
| `plan/` | build plan, interface research, interface spec |
| `runs/` | end-to-end results (`e2e_1p5M/`), the anchor-gate comparisons (`gate_v1/`, `gate_v2/`), the 5-seed Kaggle run (`bigrun_v1/`), a wiring smoke run (`smoke_longrange/`), the matrix script (`run_matrix.sh`), and the scripts that produced them |
| `scripts/` | dataset download with pinned checksums (`.sh`, `.ps1`, `data_manifest.txt`) |
| `kaggle/` | draft Kaggle kernels (one per seed) and the results merger |
| `BUILD.md`, `DEVIATIONS.md` | build instructions; where the code departs from the design notes |

## Roadmap

1. **Anchor gate selectivity.** Done as gate v1 (hybrid: learned + fixed budget + surprise override). Still open:
   choosing the final K, M, write cost and novelty threshold (several settings will be carried into the bigger run).
   Gate v2 added delayed out-of-window credit. Open question: at this scale the anchors don't yet lower the
   loss, so longer contexts or data where distant information matters may be needed.
2. **Bigger runs with several seeds.** Run once at 1.5M tokens (7 models x 5 seeds; see above); the recall task was not learned, so a longer run or other changes are still open. Comparison rules still need to be agreed first (how prediction, retention and compute are combined).
3. **CUDA build** on an RTX 5070: compile, compare the kernels against the CPU, then wire them into training
   (the backward pass and matrix multiplies are still CPU only).
4. Feed the nested-belief tracker and learner schemas into the core (open design question).

## References

Methods used or adapted (each checked against its source):

* R. J. Williams and J. Peng, "An efficient gradient-based algorithm for on-line training of recurrent network
  trajectories", *Neural Computation* 1990, doi:10.1162/neco.1990.2.4.490. Truncated BPTT.
* F. Zenke and S. Ganguli, "SuperSpike", *Neural Computation* 2018, doi:10.1162/neco_a_01086, and E. Neftci, H.
  Mostafa, F. Zenke, "Surrogate gradient learning in spiking neural networks", arXiv:1901.09948. Surrogate gradients.
* I. Loshchilov and F. Hutter, "Decoupled weight decay regularization" (AdamW), arXiv:1711.05101; D. Kingma and J. Ba,
  "Adam", arXiv:1412.6980.
* A. Orvieto et al., "Resurrecting recurrent neural networks for long sequences" (LRU), arXiv:2303.06349. Oscillator
  initialisation and input scaling.
* L. Feng et al., "Were RNNs all we needed?" (minGRU), arXiv:2410.01201. Gated-recurrence baseline.
* O. Press, N. Smith, M. Lewis, "Train short, test long" (ALiBi), arXiv:2108.12409.
* S. Arora et al., "Zoology: Measuring and improving recall in efficient language models" (MQAR), arXiv:2312.04927. Recall task design.
* A. Mohtashami and M. Jaggi, "Landmark Attention" (passkey retrieval), arXiv:2305.16300. Controlled-distance retrieval design.
* J. W. Rae et al., "Compressive Transformers for long-range sequence modelling" (PG-19), arXiv:1911.05507. Long-text data
  (books from the test split, via the DeepMind Gutenberg bucket named in the dataset card <https://huggingface.co/datasets/deepmind/pg19>).
* Z. Dai et al., "Transformer-XL", arXiv:1901.02860. Segment memory in the transformer baseline.
* Y. Bengio, N. Léonard, A. Courville, "Estimating or propagating gradients through stochastic neurons for
  conditional computation", arXiv:1308.3432. Straight-through estimator used by the learned anchor gate.
* N. Frémaux and W. Gerstner, "Neuromodulated spike-timing-dependent plasticity, and theory of three-factor
  learning rules", *Frontiers in Neural Circuits* 2016, doi:10.3389/fncir.2015.00085. Eligibility traces for the
  delayed gate credit.
* R. J. Williams, "Simple statistical gradient-following algorithms for connectionist reinforcement learning",
  *Machine Learning* 1992, doi:10.1007/BF00992696. Considered for the gate credit (not needed: the credit is an exact
  gradient).
* B. Zhang and R. Sennrich, "Root mean square layer normalization", arXiv:1910.07467; R. Xiong et al., "On layer
  normalization in the transformer architecture", arXiv:2002.04745.
* R. Eldan and Y. Li, "TinyStories", arXiv:2305.07759. The dataset (downloaded from the Hugging Face dataset
  `roneneldan/TinyStories`).

The design draws on three research notes written by the author (a dual-timescale compute core, the science of
learning, and a survey of study areas). They are brainstorming, not papers, and are not included here. Their
constants have no published source and are marked as guesses throughout. More background and citations for the
interface are in [`plan/interface_research.md`](plan/interface_research.md).

## License

Apache License 2.0, copyright 2026 Damian Arthur Palumbo. See [`LICENSE`](LICENSE).
