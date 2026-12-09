# End-to-end CPU runs, 1.5M-token budget (2026-12-09, 12:07–12:28 EST)

These are observations only. No pass/fail rules or tolerances were applied.

**Setup, the same for all four models:**
* Data: `data/TinyStories-valid.txt`, byte-level tokenizer.
* Shape and optimizer: B=16 streams × T=64 tokens, AdamW, peak lr 2e-3, 100 warmup chunks, cosine decay to 10%, clip 1.0.
* Seed: 1.
* Budget: 1.5M tokens **processed**. For core_learner this counts practice replay.
* Final validation: 1000 held-out stories.

**Retention probe:** the first 256 bytes of the 32 stories that each training stream saw first, read from a fresh state. It is compared with 64 never-seen control stories.

"bpc" = bits per byte.

| run | params | val bpc (final, 1000 stories) | probe bpc | control bpc | control − probe | train tok/s | state bytes / stream, ctx 64 → 64k | anchor writes / 1k tokens |
|---|---|---|---|---|---|---|---|---|
| core (plug Off) | 660,360 | 1.660 | 1.492 | 1.515 | 0.024 | 6,115 | 169,632 → 169,632 | 1,452 |
| core + learner (ClosedLoop) | 660,360 | 1.673 | 1.418 | 1.446 | 0.028 | 5,694 | 169,632 → 169,632 | 1,451 |
| dense transformer baseline | 658,432 | 1.806 | 1.739 | 1.742 | 0.003 | 8,216 | 196,608 → 196,608 (full KV cache would be 201,326,592) | n/a |
| gated recurrence (minGRU-style) | 659,392 | 1.619 | 1.460 | 1.461 | 0.002 | 7,454 | 1,536 → 1,536 | n/a |

Loss went down in all four runs. Val bpc from the start to the end of training, at each 10% of the budget:

| run | start | … intermediate … | end |
|---|---|---|---|
| core | 8.427 | 2.44 2.18 2.05 1.97 1.89 1.82 1.76 1.70 1.68 | 1.660 |
| core_learner | 8.427 | 2.45 2.18 2.08 1.97 1.88 1.82 1.76 1.72 1.68 | 1.673 |
| transformer | 8.597 | 2.96 2.60 2.35 2.21 2.11 2.02 1.93 1.87 1.84 | 1.806 |
| gru | 8.500 | 2.57 2.24 2.08 1.98 1.89 1.80 1.73 1.67 1.64 | 1.619 |

**Compute estimates (analytic):**
* Forward FLOPs per token: core 1.34e6, transformer 1.40e6, GRU 1.26e6.
* Training FLOPs over the budget (≈3 × forward × tokens): about 6.1e12 for the core runs, 6.3e12 for the transformer, 5.7e12 for the GRU.

**core + learner details:**
* 1,344,512 new training tokens plus 156,800 practice-replay tokens, in 157 practice batches covering 2,450 items.
* Practice grades: fail 148, hard 596, good 1,697, easy 9.
* Surprise gate: it passed on 159 of 1,293 valid chunks.
* Hypotheses: 429 spawned; 16 kept.
* Schemas: 1, with 113 edges before the do-probes and 92 after.
* Nested belief tracker: not used in training.

## Caveats
* **One seed, one tiny scale.** Each model is about 0.66M parameters and saw 1.5M tokens. Differences of about 0.01–0.02 bpc could be seed noise; that has not been checked.
* **core + learner is charged for its replays.** It saw 156,800 fewer *new* tokens than the core. That could explain its slightly higher validation bpc (1.673 vs 1.660). It does have the lowest probe bpc (1.418), which fits with rehearsing early stories.
* **The retention gap is small.** The probe-minus-control gap is 0.02–0.03 bpc for the core runs and 0.002–0.003 bpc for the baselines. All four do somewhat better on the early stories' openings than on never-seen openings, but this is a weak signal, and its noise level is unknown. Treat it as a hint, not a result.
* **Transformer fairness:**
  * It is a 3-layer pre-norm transformer with ALiBi.
  * Its context is **windowed**: each chunk attends to itself plus the previous chunk's 64 tokens, a Transformer-XL-style detached memory of 64. So it sees at most about 128 tokens back, not the full context. That suits a bounded-memory comparison, but it is not the usual full-attention dense transformer.
  * The core and GRU carry recurrent state across the whole stream, which is why their state does not grow with context length.
* **Shared machine.** Wall-clock tok/s was measured on a shared 8-core box that was running other jobs, so timings are rough. Use them to compare models against each other, not as exact numbers.
* **Everything is CPU.** CUDA code exists but was never compiled or run (see BUILD.md).
* **Guessed learner settings.** The learner's thresholds and knob-mapping coefficients are starting guesses (DEVIATIONS.md L1–L6).

## Anchor writes: about 1.45 per token
`anchor_writes_per_1k_tok` = 1,452, counted over 2 layers × 4 heads.

That is about 8 (layer, head) candidates per token per stream, each of which can write on every token. So about 18% of the candidates write, which is roughly 0.18 writes per head per token.

Every firing still overwrites or evicts an anchor slot. With A = 16 slots per head, a head's anchor memory turns over quickly and is not a long-term store.

Likely causes, from the code (`src/models/core_model.cpp`, refractory section, and `src/include/elmd/scan_math.hpp`):
1. **The test is a fixed absolute threshold.** `fired = clamp(sal − r, 0, 1) > 0.45`, with `sal = sigmoid(...)`, which sits near 0.5 when its inputs are near 0. The threshold (0.45) and the refractory constants (decay 0.12, gain 0.35) come from the chat, not from any source.
2. **Nothing requires novelty or a minimum gap between writes.** The same token-type or content that already sits in an anchor can be written again, and a firing head writes even when every anchor slot is full (it evicts the lowest-salience slot).
3. **No gradient reaches the write decision** (DEVIATIONS.md D9). So training never pushes the salience projection to become selective.
4. The unit test showed the same behaviour on a small untrained core: 839 writes over 768 tokens.

I changed nothing about the tuning rules.
