# Interface Spec (draft 0.3): the plug between the core and the learner

> **0.3 (2026-12-09):** `CoreConfig.reserved0` is now `batch_streams` (B parallel streams per chunk, `n_tokens = B×T`); `ILearner` gained `observe_chunk(const TokenChunk&)` (default: ignore), called by `drive_chunk` after `process_chunk` and before `observe_report`, so the learner can compute belief shift from the tokens. Wire sizes unchanged.

Written: Wed Dec 9, 2026 (America/Indianapolis). Follows `build_plan.md` and `interface_research.md`.
Scope chosen by Damian: **Option A (scalar knob bus) and Option B (memory/data plane: episodes, schemas, replay/practice schedule), designed together.**
Target: C++17/C++20 on his Windows PC with an RTX 5070. The core moves to CUDA later; this plug is host-side C++ with plain structs so the same bytes can go to a GPU kernel, a file, Python or Zig.

**Ground rules.** This spec sets no rules, gates, tolerances or scoring, except the three points Damian decided on 2026-12-09 (listed next). Every number marked *candidate* is a starting guess, labelled with its source if it has one. Section 8 lists what is decided and what is still open. Nothing here is a result.

**Decisions by Damian on 2026-12-09 (DECIDED)**
- **D-S1 surprise:** Bayesian belief shift (KL over hypotheses). It counts **only if** the prediction error is also above its running baseline. That is an AND gate and it is the noise guard. (Section 2.3)
- **D-S3 clock:** the chunk size is adjustable at runtime/config and **starts at 64 tokens**. (Section 4.1)
- **D-S4 learner reward:** prediction accuracy **and** retention of that predictive ability over time come first; efficiency (compute, memory writes) is secondary. How to combine them is **still open** (Section 8).


**Files**
- This spec: `plan/interface_spec.md`
- Header: `src/include/elmd/interface.hpp`
- Test stub: `src/tests/puppet_contract_test.cpp`
- Layout cross-check: `src/tools/layout_check.py`

**Compile status.** g++ 14.2.0 (Debian) was installed on the box on 2026-12-09 and the header plus the test stub now **compile with `-std=c++20 -Wall -Wextra` with no warnings, and the contract test passes** (`all contract checks passed`). It also builds and passes with `-std=c++17` and with the stricter `-Wpedantic -Wconversion`. The ctypes layout mirror agrees with the C++ `sizeof`/`offsetof` values. It has **not** been compiled with MSVC on Damian's PC, or with CUDA.

---

## 1. Plain-words overview

Two programs, one shared rulebook.

- The **core** (Track 1) is the main brain. It reads tokens and keeps the oscillator, latch, refractory and anchor state. It works one token at a time.
- The **learner** (Track 2) is the supervisor. It scores surprise, tracks beliefs, builds and reviews schemas and picks what to practise.

They talk in **chunks** (a short run of tokens; adjustable, starts at 64 tokens) and **episodes** (one story, one puzzle, one test sequence). They do not talk every token.

**Core → learner**
1. After every chunk: a **report** (how wrong was I, how surprised, how full and locked are my latches and anchors, did anything go unstable).
2. After every episode: an **episode record** (the tokens, a short summary of my state, how it went).
3. On request: an **anchor snapshot** (a copy of my anchor bank).
4. After practice: a **practice result** per item (loss, how well I recalled).

**Learner → core**
1. Before every chunk: a **knob frame** (a handful of dials: learn faster or slower, write to memory more or less easily, hold on longer, explore more or less, plus on/off switches for writing and learning).
2. When it wants: **anchor write requests** ("put this in memory").
3. Between episodes: a **practice batch** (the spaced and interleaved list of what to train on next).
4. Read-only on demand: **schema records** (the rules it has induced, as small graphs).

**Off-switch.** One mode setting (`Off`) makes the core ignore the learner completely (dials at neutral, no outside writes, normal data order). That is the baseline, and it is how the core can be tested and compared without the learner.

**One clock.** Both sides stamp every message with the same tick counters so late, missing or out-of-order messages are easy to spot.

---

## 2. Knob bus (Option A)

All signals travel once per **chunk**. Timescale labels: *per token* means the core computes it internally every token but only a summary leaves the core; *per chunk* means one value per chunk; *per episode* means once at an episode boundary.

The "source mirrored" column cites only papers verified in `interface_research.md` (links there; repeated here). "Suggestion" means the mapping is my reading and not something the source claims.

### 2.1 Core → learner: `ReportFrame`

| Signal (field) | Meaning | Update timescale | Source mirrored |
|---|---|---|---|
| `nll_mean`, `nll_max` | Average and worst next-token negative log-likelihood (nats) over the chunk: "how wrong was I". | per token → summarized per chunk | Prediction-error signal: Schultz et al. 1997 <https://doi.org/10.1126/science.275.5306.1593>; curiosity-as-prediction-error: Pathak et al. 2017 <https://arxiv.org/abs/1705.05363> |
| `nll_baseline_ema` | The core's running baseline of `nll_mean`, so excess error can be seen. | per chunk | Expected-uncertainty baseline: Yu & Dayan 2005 <https://doi.org/10.1016/j.neuron.2005.04.026> (suggestion) |
| `error_excess_z`, `error_check_valid` | The **error check** of the AND gate (D-S1, DECIDED 2026-12-09): (`nll_mean` − baseline) ÷ running spread. It is not the surprise itself; it says whether the prediction error is above its usual level. `error_check_valid = 0` while the baseline is not yet meaningful (first chunks). Renamed from `surprise_nll_z` in draft 0.1; `error_check_valid` was `surprise_grad_valid`. | per chunk | Surprise concept: Itti & Baldi <https://doi.org/10.1016/j.visres.2008.09.007> (their quantity is a KL; this field is an error statistic, not that KL) |
| *(slot now reserved)* | The old `surprise_grad` slot is now `reserved1`. The Titans-style gradient candidate was dropped as a surprise definition on 2026-12-09 (see "Considered" in Section 8). | – | – |
| `layer[i].latch_sat_frac` | Fraction of latch units sitting near ±1 ("how locked"). | per token → per chunk | Telemetry listed in `study_areas.pdf` (fraction of saturated/clamped units); double-well memory: <https://doi.org/10.1371/journal.pcbi.1011354> |
| `layer[i].latch_flip_rate` | Flips per latch unit in the chunk (thrash vs frozen). | per chunk | Same |
| `layer[i].refrac_mean`, `gate_fire_frac` | Mean refractory level; fraction of salience gates that fired. | per chunk | Gate telemetry; basal-ganglia-style gating: O'Reilly & Frank 2006 <https://doi.org/10.1162/089976606775093909> (suggestion) |
| `layer[i].anchor_fill_frac`, `anchor_writes`, `anchor_evictions` | Anchor bank occupancy and churn. | per chunk | Anchor design in `compute_bloat.pdf`; surprise-gated memory writes: Titans, EM-LLM <https://arxiv.org/abs/2407.09450> |
| `layer[i].clamp_frac`, `grad_norm`, `nan_inf_count` | Stability telemetry: how often the clamp is hitting, gradient size, NaN/Inf events. | per chunk | "Gradient & State Instrumentation" guardrail in `study_areas.pdf` |
| `anchor_requests_applied/rejected` | Acks for anchor-write requests. | per chunk | n/a (plumbing) |
| `peak_state_bytes`, `step_time_us`, `n_tokens` | Telemetry, so memory and speed are measured, never assumed. | per chunk | The "baseline telemetry" step in `study_areas.pdf` |
| `status_flags` | Knobs rejected, non-finite seen, anchor bank full, baseline mode. | per chunk | n/a |

The Bayesian belief shift is computed **in the learner** (Section 2.3). The core supplies the error numbers it needs for the error check.

### 2.2 Learner → core: `KnobFrame`

Every knob is defined so that **neutral means no effect** (multipliers 1, offsets 0). "Candidate range" is an option (see D-S2), not a rule. No source exists for any of the numeric ranges; they are guesses that bracket the neutral value so the contract tests have something to exercise.

| Knob (field) | Meaning | Neutral | Candidate range | Timescale | Source mirrored |
|---|---|---|---|---|---|
| `lr_gain` | Multiplies the base learning rate. | 1 | 0 to 4 | per chunk | Acetylcholine controls "speed of memory update", Doya 2002 <https://doi.org/10.1016/S0893-6080(02)00044-8>; neuromodulated plasticity in a recurrent net, Backpropamine <https://arxiv.org/abs/2002.10585> |
| `third_factor` | Signed "stamp it in / don't" broadcast; sign = better/worse than expected. Only meaningful if the core keeps local eligibility traces. | 0 | −1 to 1 | per chunk (per event if finer is needed) | Dopamine prediction-error broadcast: Schultz 1997; three-factor learning: Frémaux & Gerstner 2016 <https://doi.org/10.3389/fncir.2015.00085> |
| `exploration_temp` | Temperature for output sampling or any stochastic gate. | 1 | 0.25 to 2 | per chunk | Noradrenaline "controls the randomness in action selection", Doya 2002; tonic vs phasic exploration/exploitation: Aston-Jones & Cohen 2005 <https://doi.org/10.1146/annurev.neuro.28.061604.135709> |
| `layer[i].latch_write_thr_offset` | Added to the salience/latch write threshold (positive = harder to write). | 0 | −0.5 to 0.5 | per chunk | Basal-ganglia gating of what enters working memory, O'Reilly & Frank 2006; unexpected uncertainty as an alarm, Yu & Dayan 2005 (suggestion) |
| `layer[i].anchor_salience_boost` | Added to an anchor's salience score so surprising items are more likely to be kept. | 0 | 0 to 1 | per chunk | "Surprising events are more memorable", Titans; surprise-organized episodic memory, EM-LLM; synaptic tagging as in `compute_bloat.pdf` (Frey & Morris 1997 <https://doi.org/10.1038/385533a0>) |
| `layer[i].refractory_scale` | Multiplies refractory gain/decay (longer or shorter cooldown). | 1 | 0.25 to 4 | per chunk | Closest I verified: adaptive gain, Aston-Jones & Cohen 2005. **No direct published analogue found**; treat as this design's own knob |
| `layer[i].decay_timescale_scale` | Multiplies the oscillator/latch time constant (hold longer or forget faster). | 1 | 0.25 to 4 | per chunk | Serotonin "controls the time scale of reward prediction", Doya 2002; learned multi-timescale updates, Hierarchical Multiscale RNN <https://arxiv.org/abs/1609.01704> |
| `write_enable` | 0 freezes all memory writes (salience-driven latch flips, anchor writes). | 1 | 0 or 1 | per chunk | Gate closed/open: O'Reilly & Frank 2006; no learning during evaluation (CLS-style offline/online split) |
| `learn_enable` | 0 freezes weight and fast-weight learning. | 1 | 0 or 1 | per chunk | Same |
| `unc_expected`, `unc_unexpected` | Learner's two uncertainty estimates ("usually noisy" and "something changed"). Informational; the core may ignore them. | – | 0 to 1 | per chunk | Acetylcholine = expected, norepinephrine = unexpected uncertainty: Yu & Dayan 2005 |
| `belief_shift_kl` | The learner's Bayesian belief shift (KL over hypotheses): **the surprise signal** (D-S1, DECIDED 2026-12-09). Was `bayes_surprise_info`. | – | ≥ 0 | per chunk | Itti & Baldi 2009 |
| `surprise_gated` | `belief_shift_kl` if the error check passed, else 0: the AND-gated surprise (D-S1). Was `reserved2`. | 0 | ≥ 0 | per chunk | see Section 2.3 |
| `surprise_flags` | Bits: gate passed; belief shift valid; error check valid. Was `reserved3`. | 0 | – | per chunk | n/a |
| `mode`, `layer_mode`, `effective_chunk`, `flags` | `Off/OpenLoop/ClosedLoop`; one set of dials for all layers vs per layer; chunk at which the knobs start to apply; "hold previous knobs". | – | – | per chunk | n/a (plumbing) |

**What the core's own parameters are.** The knobs scale or shift parameters the core already has. The only default values I have for those are the chat-invented ones in `compute_bloat.pdf` (no published source): `salience_thresh = 0.45`, `refrac_decay = 0.12`, `refrac_gain = 0.35`, `wave_to_latch = 0.25`, `dt_latch = 0.08`, `well_a = 0.8`, `leak_m = 0.03`. Damian's core may use other values. The knobs are multiplicative or additive precisely so they do not depend on those.

**Defaults and neutrality.** `neutral_knobs()` in the header produces the all-neutral frame. Neutral defaults are neutral by definition, not by measurement.

---

### 2.3 Surprise: DECIDED 2026-12-09 (D-S1)

**Definition (Damian's choice):** surprise = Bayesian belief shift (KL between the learner's hypothesis distribution before and after seeing the chunk). It **counts only if** the prediction error is also above its running baseline.

```
surprise_gated = belief_shift_kl   if  (error is above its running baseline)
               = 0                 otherwise
```
Plain words: a change of belief on its own is not enough, and a big error on its own is not enough. Both have to happen together. That is what stops the learner from chasing random noise (Section 7).

**Where the pieces live**
- *Belief shift* (`belief_shift_kl`): learner-side. The learner keeps the hypothesis set (Track 2). It is copied into `KnobFrame` so logs and the core can see it.
- *Error check*: core-side numbers in `ReportFrame`: `nll_mean`, `nll_baseline_ema`, `error_excess_z`, `error_check_valid`.
- *Gate result*: `KnobFrame.surprise_gated` and `KnobFrame.surprise_flags`.

**Code:** `evaluate_surprise(belief_shift_kl, belief_valid, error_check_valid, error_check_passed)` in the header returns the gated value and flags. If either input is missing or not finite, the result is "not counted" and marked invalid.

**Still open inside D-S1 (not decided):**
- How far above the baseline counts as "above": any excess, or a margin/threshold. No threshold is written into the header; the caller passes in `error_check_passed`.
- How the baseline is formed: window length, smoothing, per-domain or global.
- Units and normalization of the KL (nats vs bits) and how a "novel" fallback hypothesis is handled.

**Considered, not chosen (kept for the record):** using error excess over baseline alone as the surprise; using a Titans-style gradient size as the surprise.

---

## 3. Memory/data plane (Option B)

Rule of thumb: **the learner owns knowledge that persists across episodes** (episodic store, schemas, schedule queue). **The core owns live state** (the anchor bank, latch, window). Anything that crosses is a copy or a request, never a shared pointer. Core and learner may live in different languages or on different devices (the core's state sits in GPU memory).

### 3.1 Summary table

| Structure | Owner | Written by | Read by | When written | When read |
|---|---|---|---|---|---|
| Episode record | Store: **learner**. Producer: core | Core builds it at episode end; learner copies it into its store | Learner (scoring, scheduling, schema induction); core's training loop via `IEpisodeStore` | End of each episode | Consolidation passes; practice batches |
| Anchor bank (live) | **Core** | Core, on its own gates or on learner requests | Core's attention | Per token (gate fires) or at chunk start (requests) | Per token |
| Anchor snapshot | Copy, owned by whoever requests it | Core | Learner (inspection, cold archive, analysis) | On request, at chunk boundary | Offline analysis; optional re-load |
| Schema record | **Learner** (read-only for core) | Learner at consolidation | Learner; core only through an agreed lookup (see below) | Consolidation phase | On probe, on retrieval, on anchor-write request that references a schema |
| Practice/replay queue | **Learner** | Learner scheduler | Core's training loop | Between episodes or in the consolidation phase | When the loop asks for the next batch |
| Practice results | Core produces, learner consumes | Core after each practice item | Learner (updates difficulty, stability, priority) | After each practice item | At the learner's next scheduling step |

### 3.2 Episode record (`EpisodeRecordHeader` + trailing arrays)
Fixed header (56 bytes): `episode_id`, `start_token_tick`, `n_tokens`, `state_summary_dim`, `state_summary_dtype`, `domain_id`, `concept_tag_id`, `flags`, plus `nll_mean`, `nll_max`, `error_excess_z` and the reserved slot (renamed from draft 0.1's `surprise_nll_z`).
Trailing payload: `int32 tokens[n_tokens]`, then `state_summary[dim]` (F32/F16/BF16). `dim = 0` means no summary.
Notes:
- This mirrors the normalized "EpisodeStep" idea in `science_of_learning.pdf` (domain, concept tag, observation, query, ground truth, step_dt). The ground-truth field is deliberately absent: reveal order ("predict before seeing the answer") is a protocol matter, enforced by the practice loop.
- The episode store is a learner-side buffer with a hard cap (D-S9). Eviction rules are the learner's (the paper's guardrail: "cap hypothesis counts, schema counts, and episodic buffers").
- Source of the pattern: fast episodic store feeding a slow learner, Kumaran, Hassabis & McClelland 2016 <https://doi.org/10.1016/j.tics.2016.05.004>.

### 3.3 Anchor snapshot (`AnchorSnapshotHeader` + trailing arrays)
Header (48 bytes): `snapshot_id`, `write_tick`, `layer`, `n_heads`, `n_slots`, `head_dim`, `dtype`, `n_valid`, `flags`.
Trailing payload in this order: `K[n_heads][n_slots][head_dim]`, `V[n_heads][n_slots][head_dim]`, `float salience[n_slots]`, `uint32 age_chunks[n_slots]`.
These shapes follow the anchor bank in the `compute_bloat.pdf` tensor spec (`[B,H,A,D_h]`, batch dropped). Salience is per slot, shared across heads; that is my simplification and could be per head (D-S10).
**Anchor write requests** (`AnchorWriteRequest`, 40 bytes) go the other way: `request_id`, `schema_id` (0 = none), `layer` (or all), `slot` (or auto), `payload_kind` (token ids, K/V vectors, or schema lookup), `n_payload`, `priority`. The core applies them at the next chunk boundary and may refuse; refusals are counted in `ReportFrame`. What the core does with `priority` and how a `SchemaLookup` turns into K/V vectors are open (D-S7).

### 3.4 Schema record (CSR graph form, per the Track 2 paper)
`SchemaRecordHeader` (64 bytes): `schema_id`, `created_tick`, `last_review_tick`, `n_vars`, `n_preconds`, `n_transform_ops`, `csr_blob_bytes`, `support`, `failures`, `stability_S`, `difficulty_D`, `domain_mask`, `flags`.
Trailing payload: the **CSRG0001 blob** (`csr_blob_bytes`), padding to 8, then `PrecondRecord[n_preconds]` and `TransformOpRecord[n_transform_ops]` (16 bytes each: a code and three ids).
The CSR blob is exactly the Track 2 binary format (`csr_export.py`):
- Header `<8sIII>`: magic `CSRG0001`, `num_nodes`, `num_edges`, `num_rels`, little-endian.
- Then, per node, `str(id)`, `str(kind)`; then the relation names; where `str` is a `u32` length plus UTF-8 bytes.
- Then `row_ptr u32[N+1]`, `col_idx i32[E]`, `edge_rel_id i32[E]`.
- Matches the Zig `CsrViewC` and `csr_has_edge` of that paper; the header has `CsrGraphView` and `csr_has_edge()` mirroring them.

**Two findings from checking that format:**
1. The Zig comment in the paper says the header is "16 bytes". The actual `<8sIII>` header is **20 bytes** (verified with Python `struct.calcsize` and with the ctypes mirror). The comment is wrong; the field layout is fine.
2. Because the string tables are variable length, `row_ptr`, `col_idx` and `edge_rel_id` land at **arbitrary byte offsets**. Casting those bytes to `uint32_t*` is undefined behaviour on some platforms. Parse with `memcpy`. Option: a `CSRG0002` that pads each array to 4 bytes (D-S8).

The core **never edits schemas**. It can only (a) be handed a schema by id through a retrieval agreed later, or (b) receive an anchor-write request that cites a schema id. How a symbolic schema becomes something the neural core can read (token ids, a learned embedding, a text-like serialization) is the neural-to-symbolic grounding gap from study area 2 and is not solved here (D-S7).

### 3.5 Replay / practice-schedule queue
The queue lives in the learner. What crosses is a **batch**: `PracticeBatchHeader` (32 bytes: `batch_id`, `created_tick`, `n_items`, `phase`) followed by `ScheduleItem[n_items]` (48 bytes each):
`item_id`, `episode_id`, `schema_id`, `due_tick`, `kind` (Replay / Practice / Probe), `category_id` (for interleaving), `priority`, `flags`.
- The core's training loop fetches each episode's tokens through `IEpisodeStore::get_episode(episode_id)` (implemented by the learner).
- After each item the core returns a `PracticeResult` (32 bytes): `item_id`, `loss`, `error`, `recall_fraction`, `n_tokens`, `flags`.
- **Spaced + interleaved lives in the learner.** The learner computes due-ness and interleaving. The Track 2 paper's equations are the starting point: power-law retrievability `R(dt, S)`, difficulty and stability updates, and the priority score `I_k = (1 − R) + λ_err·ē − λ_int·(same-category fraction)`. Every constant in them (`C`, `R_target`, the 0.65/0.25 recall-strain cut-offs, `λ`s) was invented in that chat. The interface carries only the **resulting order** and the **results**. Order of items inside a batch is meaningful (first = first to train).
- Background for the scheduling ideas: prioritized replay <https://arxiv.org/abs/1511.05952>, FSRS <https://github.com/open-spaced-repetition/free-spaced-repetition-scheduler>, spacing review Cepeda et al. 2006 <https://doi.org/10.1037/0033-2909.132.3.354>, interleaving Kornell & Bjork 2008 <https://doi.org/10.1111/j.1467-9280.2008.02127.x>. Those results are about people; transfer to a machine is an analogy to test.
- In `PlugMode::Off`, batches from the learner are ignored and the data loader's default order is used.

### 3.6 Memory budget (fixed parts only)
`ReportFrame` = 1,392 bytes, `KnobFrame` = 624 bytes, per chunk. The variable parts (episode tokens, snapshots, schemas) are bounded by the caps in D-S9. No timing or speed claim is made.

---

## 4. Shared clock and versioned message format

### 4.1 Tick model

Three nested counters, all monotonic, in a `ClockStamp` (24 bytes) carried by every message:

| Counter | Advances | Owner | Notes |
|---|---|---|---|
| `token_tick` (u64) | +`n_tokens` after each chunk | core | Per-token work happens inside the core; tokens are not individually exposed |
| `chunk_tick` (u32) | +1 per chunk | core | The unit the plug runs at |
| `episode_tick` (u32) | +1 per `begin_episode` | core | One story, puzzle or test sequence |
| `phase` | set by driver | shared | `Online`, `Consolidation` (offline replay/schema work), `Eval` (no learning, no writes) |

**Order of calls for one chunk** (implemented as `drive_chunk()` in the header):
1. Learner computes the knobs from reports up to the previous chunk. So every knob **lags by at least one chunk**. This is inherent, not a bug.
2. Knobs are validated under the caller's range policy (`Reject` or `Clamp`; non-finite is always rejected).
3. Core applies knobs, processes the chunk, returns a report.
4. Learner observes the report; in `ClosedLoop`, queued anchor writes are delivered.
5. At episode end: core emits an episode record; learner observes it. Consolidation and practice happen in a `Consolidation` phase between episodes (or on a rule still to be chosen; open part of D-S3).

**Causality rule:** a `KnobFrame.effective_chunk` earlier than the chunk being processed is a `ClockViolation`. A later value is allowed (an asynchronous learner may set `effective_chunk = chunk_tick + k`).

**Chunk size: DECIDED 2026-12-09 (D-S3).** The chunk size is adjustable at runtime/config and **starts at 64 tokens**. In the header: `kDefaultChunkTokens = 64`, `CoreConfig.chunk_tokens` (0 = use the default), `effective_chunk_tokens()` and `ICore::set_chunk_tokens()` for a runtime change. Whether a change may happen mid-run, and whether the chunk must divide an episode, are not decided. 64 is Damian's starting choice; it is not derived from a paper or a measurement.

**Still-open clock options (no source; not decided):**
- Knob lag: 1 chunk (synchronous learner), or 2+ chunks (learner runs asynchronously on the CPU while the GPU works).
- Episode: one story (TinyStories item), one recall sequence (MQAR-style), one ConceptARC task, or one OpenToM item.
- Consolidation trigger: every K episodes, when the episodic buffer is full, or when the core is idle.

### 4.2 Message header (`ElmdHeader`, 48 bytes)

| Offset | Size | Field | Notes |
|---|---|---|---|
| 0 | 4 | `magic` | `0x444D4C45` (bytes "ELMD") |
| 4 | 2 | `version_major` | change on any layout change; receivers reject a different major |
| 6 | 2 | `version_minor` | append-only additions; receivers accept a different minor | Current value: 0.2 (2026-12-09): reserved slots were given names for the surprise fields, sizes unchanged. |
| 8 | 2 | `msg_type` | Report 1, Knob 2, EpisodeRecord 3, AnchorSnapshot 4, AnchorWrite 5, SchemaRecord 6, ScheduleBatch 7, PracticeResult 8 |
| 10 | 2 | `flags` | reserved, 0 |
| 12 | 4 | `payload_bytes` | bytes after the header, including trailing arrays |
| 16 | 4 | `seq` | per sender, per message type; +1 per message; gaps are detectable |
| 20 | 4 | `reserved0` | |
| 24 | 24 | `stamp` | `ClockStamp` of the sender |

**Versioning rule:** new fields consume `reserved` slots first; if there are none left, bump major. Both sides compile against the same header file; a mismatch fails at the first message (`BadVersion`).

### 4.3 Wire layout of every struct (sizes verified with the ctypes mirror)

| Struct | Bytes | Notes |
|---|---|---|
| `ClockStamp` | 24 | |
| `ElmdHeader` | 48 | `stamp` at offset 24 |
| `LayerReport` | 40 | |
| `ReportFrame` | 1,392 | header 48 + scalars 64 + `layer[32]` at offset 112 |
| `LayerKnobs` | 16 | |
| `KnobFrame` | 624 | header 48 + scalars 64 + `layer[32]` at offset 112 |
| `EpisodeRecordHeader` | 56 | |
| `AnchorSnapshotHeader` | 48 | |
| `AnchorWriteRequest` | 40 | |
| `CsrGraphHeader` | 20 | = CSRG0001 header |
| `SchemaRecordHeader` | 64 | |
| `PrecondRecord`, `TransformOpRecord` | 16 each | |
| `ScheduleItem` | 48 | |
| `PracticeBatchHeader` | 32 | |
| `PracticeResult` | 32 | |

`kMaxLayers = 32` is a **capacity** that covers the 24–32-layer examples in `compute_bloat.pdf`; it is not a model-size decision. Only the first `n_layers` entries are examined.

Rules for all wire structs: fixed-width fields only; no pointers; explicit `reserved` fields (no hidden padding); little-endian; `static_assert` on size and (for the two big frames) offsets. Variable-length data are trailing arrays. A message log (`.elmdlog`: headers + payloads concatenated) is the natural record/replay format for the puppet tests in Section 6.

CUDA note: the knob frame is small enough to pass to a kernel as an argument or place in constant memory; check the current limits in NVIDIA's CUDA documentation before relying on that (not re-verified here).

---

## 5. C++ header sketch

The real file is `src/include/elmd/interface.hpp` (about 680 lines). What is in it:
- **Constants and enums:** `Status`, `MsgType`, `PlugMode { Off, OpenLoop, ClosedLoop }`, `Phase`, `LayerMode`, `RangePolicy`, `DType`, `ScheduleKind`, `AnchorPayload`, flag bits.
- **Wire structs** from Section 4.3 with `static_assert` layout pins.
- **Non-owning views:** `EpisodeRecordView`, `AnchorSnapshotView`, `SchemaRecordView`, `PracticeBatchView`, `CsrGraphView`, plus `csr_has_edge()`.
- **Helpers:** `make_header`, `check_header`, `neutral_knobs`, `is_finite`, `is_little_endian`, `evaluate_surprise()` / `set_surprise()` (the D-S1 AND gate), `effective_chunk_tokens()` (D-S3 default 64), `RangeSpec`, `candidate_ranges()` (the guesses from Section 2.2), `validate_knobs()` (Reject or Clamp, never clamps NaN/Inf).
- **Abstract interfaces:** `IEpisodeStore`, `ICore`, `ILearner`, and a reference driver `drive_chunk()`.

Shape of the two interfaces (abridged; see the header for exact signatures):

```cpp
class ICore {
 public:
  virtual Status configure(const CoreConfig&) = 0;
  virtual Status set_mode(PlugMode) = 0;                       // Off = baseline
  virtual Status set_chunk_tokens(std::uint32_t n) = 0;        // runtime chunk size; 0 = default 64 (D-S3)
  virtual Status begin_episode(std::uint64_t id, const ClockStamp&) = 0;
  virtual Status apply_knobs(const KnobFrame&) = 0;            // takes effect at next chunk boundary
  virtual Status process_chunk(const TokenChunk&, ReportFrame*) = 0;
  virtual Status end_episode(EpisodeRecordView*) = 0;
  virtual Status snapshot_anchors(std::uint32_t layer, AnchorSnapshotView*) = 0;
  virtual Status submit_anchor_write(const AnchorWriteItem&) = 0;
  virtual Status train_on(const PracticeBatchView&, IEpisodeStore&, PracticeResult*, std::uint32_t cap, std::uint32_t* n) = 0;
  virtual Status reset() = 0;
};
class ILearner : public IEpisodeStore {
 public:
  virtual Status observe_report(const ReportFrame&) = 0;
  virtual Status observe_episode(const EpisodeRecordView&) = 0;
  virtual Status compute_knobs(const ClockStamp&, KnobFrame*) = 0;
  virtual Status collect_anchor_writes(AnchorWriteItem*, std::uint32_t cap, std::uint32_t* n) = 0;
  virtual Status next_practice_batch(const ClockStamp&, std::uint32_t max_items, ScheduleItem*, PracticeBatchHeader*) = 0;
  virtual Status observe_practice_results(const PracticeResult*, std::uint32_t n) = 0;
  virtual Status consolidate(const ClockStamp&) = 0;           // offline phase
  virtual Status get_schema(std::uint64_t id, SchemaRecordView*) = 0;
  virtual Status reset() = 0;
};
```

Design choices to know about:
- Plain pointers and counts, no `std::vector`/`std::string`/`std::span` in the interface. That keeps it usable from CUDA host code, Zig and Python.
- Views stay valid only until the next call on the same object; the receiver copies what it keeps.
- `PlugMode::Off` is a first-class mode on both sides, and `drive_chunk()` honours it by not calling the learner for knobs or anchor writes at all. (The reference driver still lets the learner *observe* reports in `Off`, so it can be watched without influencing anything; skipping that too is an option.)
- The header contains **no pass/fail logic about model behaviour**. It validates structure, finiteness and ranges against a `RangeSpec` that the caller supplies.

---

## 6. Puppet tests and contract tests

All tests assume the **ablation switch** (`PlugMode::Off`) exists on both sides. "Scripted" means a stand-in that plays back a fixed script and does not learn.

### 6.1 Scripted learner against the real core (P1)
- **Setup:** `ScriptedLearner` emits `KnobFrame`s from a script. Open loop: it ignores the core's reports.
- **Sweeps (one knob at a time, others neutral):** step each knob across the candidate range (low, neutral, high); then step changes mid-sequence (to see the lag); then all knobs at once at their extremes.
- **Observe (per chunk):** the real core's `ReportFrame` fields: `nll_*`, latch/refractory/anchor occupancy, `clamp_frac`, `grad_norm`, `nan_inf_count`, `step_time_us`.
- **Questions this answers:** does each knob move the thing it is supposed to move, in the expected direction? Is the core stable at the ends of every range? Does the knob take effect exactly at `effective_chunk` and not before?
- **What counts as "moves" or "stable" is Damian's** (D-S5). The test records; it does not judge.

### 6.2 Scripted core against the real learner (P2)
- **Setup:** `ScriptedCore` replays `ReportFrame` streams (synthetic, or recorded from a real core later).
- **Streams to feed:**
  1. stationary noise at a constant level;
  2. an abrupt regime switch (error jumps and then settles);
  3. **pure unlearnable noise** (high, flat error that no model can reduce; the Pathak case);
  4. slow drift;
  5. latch lock-up (`latch_sat_frac` pinned high, flip rate zero);
  6. NaN/Inf event.
- **Observe:** the learner's `KnobFrame`s, its uncertainty estimates, anchor-write requests, and its practice batches.
- **Questions this answers:** does the learner tell "usually noisy" from "something changed"? Does it avoid raising write-readiness on pure noise (Section 7)? Does it respond to a regime switch? Does it stay inside its own caps (hypotheses, schemas, buffers, queue length)? Do due items come back and categories mix in practice batches?
- For the practice scheduler specifically, feed scripted `PracticeResult`s (always-right, always-wrong, mixed) and check ordering behaviour.

### 6.3 Contract tests (C1–C8), core-independent and learner-independent
| ID | Checks | Method |
|---|---|---|
| C1 Structure | Sizes, offsets, magic, version, `payload_bytes`, trailing-array bounds | `static_assert` in the header; runtime round-trip through an independent reference parser (Python `ctypes`/`struct`) on logged messages |
| C2 Ranges | In-range frames pass; out-of-range follow the chosen policy (`Reject` or `Clamp`); NaN/Inf are always rejected; unused layers are not examined | `validate_knobs()` |
| C3 Clock | Ticks monotonic; `seq` +1 per message; no skipped chunk; stale `effective_chunk` rejected | `drive_chunk()` + logs |
| C4 Off-switch | In `Off` the core's outputs equal those of a build without the plug (what "equal" means, bitwise or within a tolerance, is D-S5); learner is never asked for knobs; anchor writes and practice batches ignored | Run both builds on the same seed and compare |
| C5 Version/magic | A bad magic or different major is refused on the first message | corrupt a header on purpose |
| C6 CSR round-trip | Python exporter (Track 2's `export_csr_binary`) → C++ parser → `csr_has_edge` agrees; header is 20 bytes; arrays parsed with `memcpy`, not casts | Fixture graphs, including empty graph, one node, no edges |
| C7 Determinism | Same seed and same messages give the same outputs | Run twice and compare |
| C8 Caps | Episode store, schema store, anchor queue and schedule stay within their caps under overload | Feed more items than capacity |

### 6.4 What exists now
`src/tests/puppet_contract_test.cpp` is a small stub with a **fake core** and a **scripted learner**. It checks: header/magic/version/size handling (C1, C5), range handling including NaN and unused layers (C2), the off-switch (C4), clock monotonicity and stale-knob rejection (C3), anchor-write delivery in closed loop, the CSR edge lookup, and (added 2026-12-09) the surprise AND gate truth table (counted only when the belief shift is valid **and** the error check is valid and passed; missing or NaN inputs are never counted) and the chunk-size default/adjustability (default 64, 0 means default, runtime change works). It only tests plumbing. **It was compiled and run on the box on 2026-12-09 (g++ 14.2.0): `all contract checks passed`.** It contains no behavioural pass/fail thresholds. P1, P2 and C6–C8 are described but not written.

---

## 7. Guarding against noise-chasing surprise

The worry (Pathak et al. 2017, <https://arxiv.org/abs/1705.05363>): raw prediction error can be dominated by randomness no model can learn, so a surprise-driven system can keep reacting to noise. Their abstract says curiosity is measured in a learned feature space that "ignores the aspects of the environment that cannot affect the agent". `study_areas.pdf` raises the same concern as aleatoric vs epistemic uncertainty. **DECIDED 2026-12-09:** the guard is the **AND gate of D-S1**: the Bayesian belief shift counts as surprise only if the prediction error is also above its running baseline (Section 2.3). The list below is kept as a record of what was considered and as optional extras Damian may add later. Nothing in it is chosen.

1. **Excess over a noise floor.** Surprise = error minus a running per-source estimate of irreducible error (what `nll_baseline_ema` and `surprise_nll_z` enable). Cheap. Risk: the baseline itself can chase a slow drift. Mirrors acetylcholine's "expected uncertainty" (Yu & Dayan 2005).
2. **Two uncertainties, not one.** Keep "usually noisy" and "something changed" separate and only let the second raise write-readiness (`unc_expected`, `unc_unexpected`). Source: Yu & Dayan 2005.
3. **Learned feature space** (Pathak): measure error only on features that the model can influence. Heavy; needs an extra model.
4. **Information-gain instead of raw error.** Reward the reduction of the learner's uncertainty about its hypotheses (the Itti & Baldi KL over hypotheses is already of this kind) rather than the size of the error; VIME's information-gain exploration is a related published form <https://arxiv.org/abs/1605.09674>.
5. **Learning progress, not error level.** React to error that is *dropping*, not error that is high (Schmidhuber's formal theory of curiosity, <https://doi.org/10.1109/TAMD.2010.2056368>; I have not re-read its abstract this session, so check the exact claim before relying on it).
6. **Persistence / debounce.** Require surprise to persist across several chunks, or to repeat when the same input is replayed, before moving any knob. Cheap; adds lag.
7. **Replay-consistency check.** Replay the same segment twice; if the error differs between replays with the model unchanged, treat the difference as noise. Needs deterministic replay (C7).
8. **Counterfactual confirmation (Track 2's own tool).** Only treat a surprise as structural if a do-probe changes the outcome; noise should not respond to interventions. Uses what Track 2 already has.
9. **Rate and budget limits.** Cap how far a knob can move per chunk (slew limit) and how many writes are allowed per window, so even a wrong signal cannot do unbounded damage.
10. **Uncertainty-gated relaxation.** Let the learner move slower when its own epistemic uncertainty is low, a pattern in BiMU <https://proceedings.mlr.press/v306/cottart26a.html> (a loose analogy; that paper is about binary neural networks).

**How to test the guard:** use P2 stream 3 (pure unlearnable noise) and stream 2 (regime switch). A guard is useful if the learner leaves write-readiness alone on stream 3 and still reacts on stream 2. The numbers that define "leaves alone" and "reacts" are Damian's (D-S5, D-S6).

---

## 8. Decisions: what Damian decided, and what is still open

**D-S1. Surprise definition. DECIDED 2026-12-09.** Bayesian belief shift (KL over hypotheses), counted only if prediction error is also above its running baseline (AND gate; this is the noise guard). *Considered, not chosen:* error excess over baseline alone; Titans-style gradient size. *Still open within it:* how far above baseline counts, how the baseline is formed, and KL units (Section 2.3).

**D-S2. Ranges and units of every knob.** Options: physical units with the candidate ranges above, or all knobs normalized to one bipolar range with the core mapping to physical units. Also: one set of dials for all layers (`GlobalOnly`) or per layer (`PerLayer`) in version 1. Out-of-range policy: `Reject` or `Clamp`.

**D-S3. Clock. PARTLY DECIDED 2026-12-09.** Decided: chunk size is adjustable at runtime/config and starts at 64 tokens. *Still open:* knob lag (1 chunk, or 2+ if the learner runs asynchronously), what an episode is for each data domain, what triggers consolidation, and whether the chunk size may change mid-run.

**D-S4. Learner reward. PARTLY DECIDED 2026-12-09.** Decided, in Damian's words: "biggest importance is prediction and retention ... can you predict and can it retain the ability to predict over time and how accurate is that prediction and how efficiently did we get there". So **prediction accuracy and retention of predictive ability over time come first; efficiency (compute, memory writes) is secondary.** Damian has **not** set weights or a combination formula. Three open options for combining them:
1. **Lexicographic (priority order).** Rank candidates first by prediction + retention; use efficiency only to break ties (or near-ties). Matches "biggest importance is prediction and retention" most literally, but needs a rule for what counts as a tie.
2. **Weighted sum.** One score = w1·prediction + w2·retention − w3·efficiency cost, with weights Damian sets. Simple and tunable, but a big efficiency saving can trade away accuracy unless the weights are chosen carefully.
3. **Constrained.** Maximize prediction + retention **subject to** a compute/write budget (or: hold accuracy fixed and minimize compute, "same accuracy, less compute"). Needs a budget number, and a rule for what happens when no candidate fits the budget.

Also still open inside D-S4: **how "retention" is measured**, e.g. accuracy on earlier material after later training (a forgetting check), and over what time span; and how "efficiency" is measured (compute per token, memory writes per chunk, wall time). The telemetry for it exists (`step_time_us`, `peak_state_bytes`, `anchor_writes`).

**D-S5. Pass/fail rules and tolerances for the puppet and contract tests.** In particular: what counts as a knob "moving the right thing", what counts as "stable at the extremes", what "equal" means for the off-switch (bitwise vs within a tolerance), and how many seeds and runs are needed.

**D-S6. Noise guard. DECIDED 2026-12-09 (as part of D-S1):** the AND gate. *Still open:* the threshold/margin for "above baseline" (Section 2.3) and whether any extra guard from the Section 7 list is added later.

**D-S7. How schemas reach the core.** Options: token ids, learned embeddings, a text-like serialization, or "schemas stay outside the model in the first merge". Also: what the core does with `AnchorWriteRequest.priority`.

**D-S8. CSR format.** Keep Track 2's `CSRG0001` as-is (unaligned arrays, parse with `memcpy`) or define an aligned `CSRG0002`.

**D-S9. Caps.** Episode store size, schema store size, schedule-queue length, anchor slots per layer.

**D-S10. Semantics left open in v0.1.** Whether `third_factor` exists in the core at all (it needs eligibility traces); whether anchor salience is per slot or per head; what `domain_id` and `concept_tag_id` vocabularies are.

**D-S11. Persistence.** Where and how the learner's stores and the message logs are saved (checkpoint format, location on the PC, Hugging Face or Kaggle for storage).

**D-S12. Threading.** Learner inline between chunks, or on a separate CPU thread (which implies lag of 2+ chunks).

---

## 9. What I could not verify or did not do
- **Compiled and run on the box** with g++ 14.2.0 (Linux). **Not** compiled with MSVC on Damian's Windows PC and not with CUDA; behaviour there is unverified.
- Candidate knob ranges have no published source; they are labelled as guesses throughout. The 64-token chunk default is Damian's starting choice, not a derived value.
- The mapping of Track 2's counterfactual probes and Theory-of-Mind states into the core's gates is not designed here; it remains the weakest link noted in `interface_research.md`.
- The CUDA constant-memory/argument-size note was not checked against current NVIDIA documentation.
- I did not re-read Schmidhuber's paper abstract this session (Section 7, option 5).
- P1, P2 and contract tests C6–C8 are described, not written.
