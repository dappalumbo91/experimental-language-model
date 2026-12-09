# DEVIATIONS.md: where the code differs from the two papers, and why

"Paper" = `sources/compute_bloat.pdf` (Track 1, the core) or `sources/science_of_learning.pdf` (Track 2, the learner).
Both were written in a chat; most of their numbers have no published source. Any value marked **guess** below is a
starting point picked by me. It has not been tuned, and it is not something Damian has decided.

## Track 1: the core (`src/models/core_model.cpp`, `src/include/elmd/scan_math.hpp`)

| # | Paper | Code | Why |
|---|---|---|---|
| D1 | No training method given (the reference code is forward-only) | Truncated BPTT over 64-token chunks: the state entering a chunk is treated as a constant (Williams & Peng 1990, doi:10.1162/neco.1990.2.4.490). Manual backward pass written in plain C++. AdamW (arXiv:1711.05101), grad-norm clip 1.0 | A sound, published way to train a stateful model. The gradient check (`elmd_gradcheck`) compares the analytic gradients against finite differences |
| D2 | Oscillator update `z = γ e^{iΔφ} z + u` | `z = γ e^{iΔφ} z + (1−γ) u` | With `+u` the state can grow to about u/(1−γ). With γ near 1 that can be roughly 1000× the input, which risks overflow. Scaling the input by (1−γ) keeps it bounded, the same normalisation idea as the LRU (arXiv:2303.06349) |
| D3 | γ = σ(p) | γ = σ(p)^(1/τ), where τ = the `decay_timescale_scale` knob (1 = paper) | Gives the learner's time-scale knob something real to act on. At τ = 1 it is identical to the paper |
| D4 | Initial values not specified | γ bias set so r ∈ [0.9, 0.999] (LRU ring init); phase ∈ [0, π]; the γ and phase columns of the input projection scaled by 0.1 | Without this the oscillators start almost memoryless, or with random phases that drown the signal |
| D5 | The latch uses a hard clamp to [−1, 1] | Same clamp. Its gradient is exact: zero outside the bounds | The paper's own choice, kept |
| D6 | Salience and refractory are per channel `[B, D]` | Per head `[B, H]` (one scalar per attention head) | The anchor write decision is made per head (each head stores its own key and value), so a per-channel value would need an extra reduction rule that the paper does not give |
| D7 | Salience = σ(W_s x + W_s' · 0.5 m) | One shared W_s applied to x and to 0.5·m | Fewer parameters. The paper does not say whether the two projections are separate |
| D8 | "fired" is a hard step: no gradient | Forward uses the hard step. Backward uses a surrogate derivative, the fast-sigmoid 1/(1+β|x|)² with β = 10 (**guess**). Sources: SuperSpike, Zenke & Ganguli 2018, doi:10.1162/neco_a_01086; Neftci et al. arXiv:1901.09948 | Without it, no gradient reaches the salience projection through the gate. The gradient check runs with the surrogate OFF, so the check is exact |
| D9 | Anchor promotion: "evict lowest salience" | First empty slot, otherwise the lowest stored salience, with ties going to the oldest. Writes carry no gradient: what was written is a constant | The paper leaves both open. Differentiating through discrete memory writes is a research problem of its own |
| D10 | Attention over the window plus anchors, no position scheme given | ALiBi bias on the window (arXiv:2108.12409). Anchors get a fixed bias of −slope·W, as if they sat just beyond the window | Byte-level text needs some sense of order. ALiBi adds no parameters |
| D11 | MLP gated by the refractory state; no minimum given | gate = min_gate + (1 − min_gate) · mean over heads of eff, with min_gate = 0.5 (**guess**) | With no floor, the MLP shuts off whenever nothing fires, which starves learning |
| D12 | Normalisation not specified | Pre-norm RMSNorm on both blocks (arXiv:1910.07467, arXiv:2002.04745) | A standard, stable choice |
| D13 | Values the paper names but never gives: refrac_max, wave/latch scales | refrac_max 1.0, wave_scale 1.0, latch_scale 1.0 (**guesses**) | Needed to run |
| D14 | The paper's other constants (dt_latch 0.08, well_a 0.8, leak_m 0.03, salience_thresh 0.45, refrac_decay 0.12, refrac_gain 0.35) | Used as given | They come from the chat, not from a source |
| D15 | `third_factor` and `exploration_temp` knobs | Accepted, but they do nothing in this core | The core keeps no eligibility traces, and training never samples |
| D16 | Learner anchor writes (`submit_anchor_write`) | Return `Unsupported` and are counted in the report | How a learner schema becomes key/value vectors the core can use is still open (D-S7). It needs Damian's decision |

## Track 2: the learner (`src/learner/learner.cpp`)

| # | Paper | Code | Why |
|---|---|---|---|
| L1 | Surprise = belief shift | KL(posterior ‖ prior) over byte-bigram "hypotheses", averaged over the streams. It is counted ONLY when the core's error that chunk is above its running baseline (z > 1.0, **guess**) | Damian's decision D-S1 (AND gate). Damian still has to decide the threshold |
| L2 | Hypotheses are left abstract | Each hypothesis is a byte-bigram count model, plus a global-bigram fallback. The prior is mixed 10% toward uniform (**guess**). The likelihood is tempered with exponent 0.05 (**guess**) | Something concrete and cheap that can be computed on raw bytes. Untempered, 64 bytes of evidence collapse the posterior every chunk |
| L3 | Spawn rule (novelty 0.35, fit floor 1e-4), max 32 hypotheses | Same rule. At most 16 hypotheses (**guess**); the one with the least mass is replaced. **A new hypothesis takes over the fallback's posterior mass in the stream that spawned it** | Without that last step the fallback kept its mass, so the novelty test fired again on every chunk. Measured: 640 spawns in 40 chunks × 16 streams before the change, 164 in 114 chunks after |
| L4 | Knob mapping not specified | s = min(gated surprise, 1): lr_gain = 1 + 0.5 s; layer-0 latch threshold −0.1 s; salience boost +0.2 s; applied globally (**guesses**) | Something has to map surprise onto the knobs. Damian has to choose the coefficients |
| L5 | FSRS-like scheduler | The paper's R(Δt, S), D and S updates, with C = 0.5 and R_target = 0.9. Time is measured in chunks. New items start at S = 64 chunks (**guess**). Grades: fail if the loss rose versus the last practice; otherwise ρ = loss / first loss, Hard if ρ > 0.65, Good if > 0.25, else Easy (paper cut-offs). An item's first test counts as Good | The paper grades human recall. A model has no "recall", so the grade comes from its loss |
| L6 | Priority I = (1 − R) + λ_err·ē − λ_int·(same-category fraction) | The same, plus λ_comp·competence, where competence = an EMA of the core's practice loss for that category (the learner's model of the core) | Lets the scheduler favour categories the core is currently bad at |
| L7 | Schema induction (anti-unification) plus do-calculus probes | Schema = the top-2 successor edges per byte that appear in ALL of the last 3 episodes of a category. Do-probe: remove one edge; keep it only if the schema log-likelihood on those episodes drops. Stored as CSRG0001 | A small, checkable stand-in. The probes are interventions on the schema, not on the world |
| L8 | Multi-hop belief tracking (theory of mind) | `NestedBeliefTracker` (`tom.hpp`): exact nested beliefs up to depth 3. Unit-tested on Sally-Anne. **Not used during training** | TinyStories has no annotated agents or objects to feed it. Wiring it into the plug needs an extraction step that Damian has to decide on |
| L9 | Practice = replay | `train_on` replays the first 64 bytes of a stored story from a fresh state, as one mini-batch with the usual optimizer step. The loss is measured before the update. Replay tokens count against the token budget | Gives a fair, same-budget comparison |

## Anchor write gate v1 (2026-12-09, Damian's hybrid choice)
Damian picked a hybrid gate: training learns what is worth storing, a fixed write budget stops it drifting, and the
learner's surprise can allow a few extra writes. Every number below is a **starting guess** from the code author,
stored in `CoreHyper` and set from `elmd_train` flags. None of them is a decision. With the defaults
(`budget_K = -1`, `surprise_M = 0`, `novelty_cos = 2`, `replace_policy = 0`, `gate_learned = false`) the original
gate runs unchanged.

| # | What | Code | Why / source |
|---|---|---|---|
| D17 | Learned write decision | Each anchor written in a chunk enters attention as ω·v, with ω = 1 in the forward pass. Its gradient dL/dω goes back to the salience pre-activation through the same fast-sigmoid surrogate as D8: a straight-through estimator (Bengio, Léonard & Courville 2013, arXiv:1308.3432). `--gate learned/hybrid` | Gives training a signal about whether a stored anchor was useful. **Limitation:** with T = W = 64, an anchor written inside a chunk is also still in the sliding window, so the signal only measures the value of the extra anchor copy. Its use in later chunks is cut off by truncated BPTT (D1). `elmd_gradcheck` checks dL/dω against finite differences. The surrogate step cannot be checked that way |
| D18 | Write cost | Gradient of write_cost × (writes / tokens) is added to every (token, head) candidate through the surrogate. It is not added to the reported loss or bpc. Guesses: 0.01 (default), 0.05 (sweep) | Lets training trade memory writes against prediction |
| D19 | Fixed write budget | At most K writes per head per chunk: the top-K fired candidates by salience, with ties going to the earlier token. Selection happens before the scan; candidates the novelty check rejects still use up their budget slot. Guess K = 4 (sweep 2, 4, 8) | A hard cap that cannot drift, whatever the gradients do. The old gate averaged about 11–12 writes per head per chunk |
| D20 | Surprise override | If the learner's gated surprise fired (D-S1: belief shift AND error above baseline) on the previous chunk's report, up to M more writes per head are allowed in this chunk. Guess M = 4. The "surprise only" variant uses K = 0, so it writes only in surprising chunks | Damian's "surprise decides the edge cases". There is a one-chunk lag because the learner reacts to the previous report |
| D21 | Repairs: novelty and replacement | Novelty: skip a write whose key has cosine similarity above 0.9 (guess) with any stored anchor of that head. Replacement (policy 1): when all 16 slots are full, evict the slot with the lowest salience × 0.5^(age / 1024 tokens) (half-life guess), and only if the candidate's salience is higher; otherwise skip the write. These repairs apply to every new variant (learned, budget, surprise, hybrid), not to "old" | The old gate re-stored near-duplicates and always evicted something, so the bank churned |

## Anchor gate v2: a stronger learned signal (2026-12-09)
Damian asked for a stronger training signal for the learned gate before choosing any gate values. Gate v1's signal (D17) only saw an anchor being used inside the chunk it was written in. In that chunk the anchor is still in the sliding window, so the signal measured a redundant copy.

| # | What | Code | Why / source |
|---|---|---|---|
| D22 | Delayed, out-of-window credit (`--signal 1`, `CoreHyper::gate_signal = 1`) | Writing an anchor stores its write-time **eligibility**: the input vector z of its salience pre-activation (z = normalised input + 0.5 × latch state, so pre = z·w_s + b_s exactly) and the surrogate slope g = d(write)/d(pre). In later chunks, each time a query attends to the anchor while it is **outside** the window (query position − write position ≥ W), the backward pass computes dL/dω for that use, i.e. the first-order change in loss if the anchor were removed. That value is multiplied by g·z and added to the gradient of the salience weights and bias. Uses inside the window get no credit. In-chunk straight-through credit (D17) is switched off in this mode. The write cost (D18) is unchanged | This is truncated BPTT (Williams & Peng 1990) along the write path only, with the horizon set by the anchor's lifetime and capped at `credit_horizon_chunks` (16, a guess). Storing an eligibility and applying credit when it arrives later is the eligibility-trace / three-factor scheme (Frémaux & Gerstner 2016, doi:10.3389/fncir.2015.00085). The credit is an exact gradient, so no score-function (REINFORCE, Williams 1992, doi:10.1007/BF00992696) estimator or baseline is needed. It is cheap: D + 1 numbers per anchor slot, plus one gradient accumulation per out-of-window use |
| D23 | What the delayed credit does **not** reach | Only the salience projection of the layer that wrote the anchor (its W_in salience columns and bias). Upstream features (earlier layers, the latch) and the stored key/value are treated as constants | Keeps the cost low and avoids storing old activations. A full cross-chunk BPTT would be needed to go further |
| D24 | Memory | The eligibility buffer is training-only: B × H × A × (D + 1) floats per layer (about 0.5 MB per layer at B = 16). It is not part of the inference state and is not counted in `state_bytes` | Reported here so it is not hidden |

**Checks** (`elmd_gradcheck`, double precision):
1. The stored z reproduces the salience computed at write time: sigmoid(z·w_s + b_s) matches to 1e-16. So z is exactly d(pre)/d(w_s).
2. The analytic sum of dL/dω over out-of-window uses matches a finite difference on a common scale of those uses (relative error about 1e-9).
3. The surrogate slope g that joins the two is a deliberate approximation, and finite differences cannot check it.

## Long-range recall test, real long text and the mixed training data (D25 to D31; all numbers are starting guesses)
| # | What | Choice and reason |
|---|---|---|
| D25 | Recall task | A key-value cloze in the style of MQAR (Arora et al. 2023, arXiv:2312.04927) with the controlled-distance retrieval idea of passkey / needle retrieval (Mohtashami and Jaggi 2023, arXiv:2305.16300): `key=1234 ` facts, filler text, then ` key=` and the model must produce the 4 digits. Not a re-implementation of either benchmark; the sizes (2 facts, 4-letter keys, 4-digit values) are small and chosen so a byte-level model has a fair chance. |
| D26 | Distances | Nominal 32 / 128 / 256 / 1,024 / 4,096 bytes between the stored value and the question (starting guesses). 32 is inside the 64-token window. The actual distance can be up to 10 x n_facts bytes larger than nominal (a later fact sits between); it is logged as `mean_distance`. |
| D27 | Filler | Text from the TinyStories training split with all digits and control characters removed, so the only digits are the facts and the answer. A built-in sentence pool is used when no text is given (unit tests). |
| D28 | "Recall" metric | A recall counts only if every answer digit got probability above 1/2 (this implies it was the arg-max). Conservative. Loss on the answer bytes (bits per byte, chance 3.32 for 10 digits) is reported next to it and is the finer measure. Only the answer bytes are scored. |
| D29 | PG-19 slice | 8 books from the PG-19 test split (public-domain Project Gutenberg texts, Rae et al. 2019, arXiv:1911.05507), 2.4 MB, pinned by size and SHA-256 in `scripts/data_manifest.txt`. Five are a training source, three (22424, 2544, 24553) are held out for the long-context eval. Split is by book, never inside a book. Book ids were chosen as the first available, not tuned. |
| D30 | Long-context eval | The held-out books are cut into 12 streams of 16,384 bytes. Each stream starts with an empty state; loss is reported by byte position bucket (0-64, 64-256, 256-1024, 1024-4096, 4096-16384). A model that uses long context should do relatively better in later buckets, but text also gets easier as it goes (names repeat), so compare models, not buckets. |
| D31 | Mixed training | `--mix stories=0.7,recall=0.2,books=0.1` are shares of processed tokens (starting guess). The story part keeps the old batching, so a stories-only mix reproduces the old streams byte for byte (unit-tested). With the mix on, TinyStories val bpc is no longer comparable to runs before this change, because the model sees fewer story tokens. |
| D32 | Fair comparison | The windowed transformer sees its own 64-token chunk plus the previous 64 tokens of keys and values per layer (direct reach 64 to 127 bytes; three stacked layers can pass information at most about three times as far). It has no memory beyond that, and it is evaluated exactly as the core is: same streams, same chunking. The GRU-style model has only its recurrent state. Both are printed in `context_note` of every run summary. |

## Interface (`src/include/elmd/interface.hpp`, now 0.3)
* `CoreConfig.reserved0` was renamed to `batch_streams`, so a chunk can carry B parallel streams (`n_tokens = B × T`).
* `ILearner::observe_chunk(const TokenChunk&)` was added with a do-nothing default; `drive_chunk` calls it before `observe_report`. The learner needs the tokens themselves to compute belief shift.
* Wire sizes did not change. The contract test still compiles and passes.
