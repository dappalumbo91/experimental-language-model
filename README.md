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

## Quick start

Linux, CPU (this is what has been built and run):

```bash
sudo apt-get install -y g++ cmake ninja-build        # g++ 11+; OpenMP optional
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure          # contract test, unit tests, gradient check (no dataset needed)

scripts/get_data.sh                                  # downloads TinyStories-valid.txt (19.4 MB) into data/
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
| `src/data/`, `src/train/` | byte tokenizer and story streams; the `elmd_train` program |
| `src/cuda/` | CUDA kernels for the core's recurrent scans (untested) |
| `src/tests/` | contract test, unit tests, gradient check, CUDA-vs-CPU check |
| `plan/` | build plan, interface research, interface spec |
| `runs/` | end-to-end results (`e2e_1p5M/`), the anchor-gate comparison (`gate_v1/`), and the scripts that produced them |
| `scripts/` | dataset download (`.sh`, `.ps1`) |
| `BUILD.md`, `DEVIATIONS.md` | build instructions; where the code departs from the design notes |

## Roadmap

1. **Anchor gate selectivity.** Done as gate v1 (hybrid: learned + fixed budget + surprise override). Still open:
   choosing the final K, M, write cost and novelty threshold. A stronger learned signal (anchors outlive the
   window, so the gradient has to cross chunk boundaries) is future work.
2. **Bigger runs with several seeds**, with comparison rules agreed first (how prediction, retention and compute
   are combined). Possibly on Kaggle.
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
* Z. Dai et al., "Transformer-XL", arXiv:1901.02860. Segment memory in the transformer baseline.
* Y. Bengio, N. Léonard, A. Courville, "Estimating or propagating gradients through stochastic neurons for
  conditional computation", arXiv:1308.3432. Straight-through estimator used by the learned anchor gate.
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
