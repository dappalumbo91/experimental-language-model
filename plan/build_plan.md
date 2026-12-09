# Build Plan: Experimental Language Model Design (Damian Arthur Palumbo)

Written: Wed Dec 9, 2026 (America/Indianapolis).
Status: **planning only.** Nothing was built or trained. The only downloads were tiny web-page and metadata lookups used to check citations.

Ground rules used for this plan:
- Nothing here is a result. No benchmark or performance number appears unless it comes from a source you can open, or from arithmetic anyone can redo. Where the PDFs state numbers, I say whether they check out.
- Every rule, gate, tolerance and pass/fail test is **your decision**. Section 9 lists options only. I did not pick any.
- "Verified" means I opened the arXiv, Crossref, PubMed/PMC or publisher record this session and the title and authors matched. Anything else is marked **unverified**.

---

## 0. Source files

The PDFs are on the box, but under shorter file names than you gave:

| On the box (`sources/`) | Gemini chat title | Pages |
|---|---|---|
| `compute_bloat.pdf` | LLM Compute Bloat | 65 |
| `science_of_learning.pdf` | The Science of Learning | 73 |
| `study_areas.pdf` | Pre-Implementation Architectural Study Areas | 8 |

All three are Gemini chat exports from 12/9/26. They are chat transcripts, not papers. Treat them as brainstorming plus code sketches. See Section 4 for what that means for trust.

---

## 1. What each PDF actually proposes

### 1.1 `compute_bloat.pdf` is Track 1, hardware-aligned stateful compute
Flow of the chat:
1. **Diagnosis.** It names three sources of LLM bloat:
   - dense per-token matrix multiplies;
   - quadratic attention plus a KV cache that grows with context;
   - high-precision weights.
2. **Existing fixes it lists.** MoE, grouped-query attention, SSM/linear attention (Mamba, RWKV, RetNet, GLA), PagedAttention, quantization.
3. **Alternative memory media.** It then explores alternatives to weights as memory: external stores, key-value banks, recurrent state.
4. **Idea of a third cached vector per token.** It adds a "C" beside K and V. That is only discussed, with no math or test.
5. **Biology and physics analogies.** Threshold gating, leaky decay, refractory periods, synaptic tagging and metaplasticity. It also reaches for excitable chemical media (Belousov–Zhabotinsky), mycorrhizal networks, optical wavefront shaping, bistable snap-through mechanics and active matter.
6. **"Math sketches" for five mechanisms.**
   - threshold plus refractory recovery;
   - path reinforcement;
   - phase-addressed state;
   - double-well latch;
   - local alignment plus a global bias field.
7. **A unified block with four stages.**
   - A: fast oscillatory (complex-diagonal) track plus a slow bistable latch track.
   - B: refractory-gated salience, with top-k routing in the style of Mixture-of-Depths.
   - C: a local sliding window plus a small bank of "salience anchors".
   - D: ternary or 4-bit weights.
8. **Tensor shapes and a per-layer memory table.**
9. **Hardware sizing for your HP Omen 35L** (RTX 5070 12 GB, 32 GB DDR5).
10. **A fused Triton kernel** for oscillator, refractory and latch.
11. **A small PyTorch synthetic test.** It compares "WaveRefractoryLatch" against a plain decaying recurrent baseline on a delayed-recall task over lengths 16, 32, 64 and 128.

**What the PDF does not contain:** any measured result from running that test or the kernel. It ends with "run this and share the table".

### 1.2 `science_of_learning.pdf` is Track 2, closed-loop cognitive/learning control
Flow of the chat:
1. **Learning science overview.** Spacing, retrieval practice, interleaving, metacognition, transfer.
2. **An abstract "thought and learn" loop.**
   - Steps: predict, error and salience gating, credit assignment, consolidation.
   - It adds Theory of Mind (ToM) as a separate model per other agent.
   - The chat also states design guardrails: keep error, surprise and plasticity separate, and separate your beliefs from another agent's.
3. **Formal pieces:**
   - Prediction error and "recall strain".
   - Bayesian surprise as the KL divergence between belief distributions, over a hypothesis set that includes a "novel" fallback hypothesis.
   - A plasticity gate.
4. **Spacing and interleaving equations** in the style of FSRS spaced repetition:
   - power-law forgetting curve;
   - difficulty and stability updates;
   - an interleaving priority score.
5. **A relational schema as a 5-tuple** (variables, preconditions, pattern graph, transform, stats), with structural matching and anti-unification, tightened by near-miss negatives.
6. **Python sketches:**
   - parsers for ConceptARC grids and OpenToM stories into graphs;
   - `thought_engine.py` with surprise, do-intervention probes, anti-unification and matching;
   - multi-step schema induction and pruning;
   - Hugging Face loaders;
   - a benchmark runner;
   - CSR graph arrays with a binary export (`CSRG0001` header);
   - second-order and multi-hop ToM;
   - a Zig `extern struct` FFI sketch.
7. **A long "build prompt"** to hand to a coding LLM to generate the whole `thought_algo/` folder (about 15 files).

**What this track is not.**
- The chat explicitly says to keep it independent of any architecture or hardware ("no tying it to a specific system").
- Its "learning" is mostly symbolic graph and schema code in Python. It does not change language-model weights.
- So the PDFs describe two parts but **never specify how they plug together** (see Section 9, decision D1).

### 1.3 `study_areas.pdf` is the pre-implementation study list
It states the two-track split, then gives four study areas, each in a short and a long pass. Details are in Section 5. It ends with a three-step pre-build checklist and a suggested order. One chat prompt there says "the two papers I have going on" (see Section 6).

---

## 2. Claims without sources, and citations I checked

### 2.1 Citation check (done this session)
Each item below is a source the PDFs cite or lean on. "Found" means I opened the record and it matched.

**Found and correct as cited:**
- Mamba-2 / SSD, Gu & Dao: <https://arxiv.org/abs/2405.21060>
- RWKV: <https://arxiv.org/abs/2305.13048>
- RWKV-7 "Goose": <https://arxiv.org/abs/2503.14456>
- Mixture-of-Depths: <https://arxiv.org/abs/2404.02258>
- Gated Delta Networks: <https://arxiv.org/abs/2412.06464>
- "Transformers are RNNs" (linear attention): <https://arxiv.org/abs/2006.16236>
- StreamingLLM / attention sinks: <https://arxiv.org/abs/2309.17453>
- Surrogate Gradient Learning in SNNs: <https://arxiv.org/abs/1901.09948>
- Chollet, On the Measure of Intelligence: <https://arxiv.org/abs/1911.01547>
- OpenToM: <https://arxiv.org/abs/2402.06044>
- Zoology / MQAR: <https://arxiv.org/abs/2312.04927>
- Itti & Baldi, Bayesian surprise, Vision Research 2009: <https://doi.org/10.1016/j.visres.2008.09.007>
- Frey & Morris 1997, Nature, synaptic tagging: <https://doi.org/10.1038/385533a0>
- Abraham & Bear 1996, Metaplasticity, Trends in Neurosciences: <https://doi.org/10.1016/s0166-2236(96)80018-x>
- Araque et al. 1999, Tripartite synapses: <https://doi.org/10.1016/s0166-2236(98)01349-6>
- London & Häusser 2005, Dendritic computation: <https://doi.org/10.1146/annurev.neuro.28.061604.135703>
- Adamatzky, Street map analysis with excitable chemical medium, PRE 2018: <https://doi.org/10.1103/PhysRevE.98.012306>
- Self-aligning polar active matter, Rev. Mod. Phys. 2025: <https://doi.org/10.1103/RevModPhys.97.015007>
- A review of active matter reviews: <https://arxiv.org/abs/2405.15751>
- PagedWeight: <https://arxiv.org/abs/2607.16184>
- Grouped Query Experts: <https://arxiv.org/abs/2606.20945>
- "Every Attention Matters" (Ring-linear): <https://arxiv.org/abs/2510.19338>
- "Lyapunov Stable Graph Neural Flow": <https://arxiv.org/abs/2603.12557>
- SymbolLKG: <https://arxiv.org/abs/2608.26836>
- "Lifting Traces to Logic" (programmatic skill induction): <https://arxiv.org/abs/2605.01293>
- BiMU, "Active Continual Learning with Metaplastic Binary Bayesian Neural Networks", ICML 2026, PMLR v306: <https://proceedings.mlr.press/v306/cottart26a.html>
- "Optics Express 2026 Modelling light focusing…" (oe-34-3-4259): <https://doi.org/10.1364/OE.585757>
- Cheng et al., Nature Photonics, wavefront shaping: <https://doi.org/10.1038/s41566-022-01142-4> (published Jan 2023)
- ITQ3_S / "TurboQuant" rotation-quantization preprint: <https://arxiv.org/abs/2603.27914>. The record is real, but it is a **single-author, non-peer-reviewed preprint**. Treat its claims as unconfirmed.

**Real, but described wrongly by the PDF (flag, do not copy blindly):**
- "Street map analysis…" is given the arXiv ID 1807.09023. That ID is actually titled "Exploring Tehran with excitable medium" (Adamatzky & Dehshibi). The PRE paper with the DOI above is the published version of the street-map work. The ID and title do not match.
- arXiv 1612.08254 is described as "BZ wave-fragment & logic computing". Its real title is "Fredkin and Toffoli gates implemented in Oregonator model of Belousov-Zhabotinsky medium". The topic is similar, the label is loose.
- arXiv 2512.05465 is called "Asymmetric Double-Well Dynamics". Its real title is "Dynamic hysteresis and transitions controlled by asymmetry in potential: energetic and entropic aspects". The topic is similar, the label is loose.
- RWKV-X (arXiv 2504.21463) is attributed to "Peng et al." Its authors are Hou et al. The paper is real.
- The mycorrhizal review (PMC10512311) is dated 2023. It is Frontiers in Fungal Biology, 2021.
- The snap-through metamaterials review is dated 2026. The DOI record says Oct 2025.
- "Integrated mechanical computing for autonomous soft machines" (PMC10995184) is labelled "PMC / Soft Materials (2024)". It is Nature Communications, 2024.
- "Attractor neural networks with double well synapses" (PMC10878535) is real: PLoS Comput Biol 2024.
- "Lyapunov Stable Graph Neural Flow" is real on arXiv. The PDF adds "IEEE Trans. Multimedia 2026". I did not verify that venue. Also, it is about graph neural networks, so it is only loosely relevant to your recurrence stability.
- BiMU is real, but it is about *binary Bayesian neural network* continual learning. It is not hypothesis tracking for language or ToM, so it is an analogy and not a method to copy.

**Does not check out (flag):**
- The reference "Reinforcement learning for active matter (10.1063/5.025xxxx / Biophysics Reviews 6, 031302)" has a **placeholder DOI**. The `xxxx` means it was made up. The real paper exists: <https://doi.org/10.1063/5.0273201>. Use that DOI.
- **"Otte et al. — Effective Online SNN Training with One-Step Backpropagation"** has no year, venue or link. I searched and found no paper by that title. The closest real work I found is "Online Training Through Time for SNNs" (Xiao et al., NeurIPS 2022, <https://arxiv.org/abs/2210.04195>), but I cannot say that is what Gemini meant. **Unverified. Do not rely on it.**
- **"Dual-uncertainty filtering over aleatoric vs. epistemic uncertainty (Findings of ACL 2026)"** has no title or authors. I searched and found related ACL-2026-era uncertainty papers, but nothing matching that description. **Unverified.**
- "stone-linux 2.10.0a0 - PyPI", cited as a source for Triton kernel writing, looks irrelevant. I did not verify it and would ignore it.
- Several "sources" are bare titles with no link: "The Ultimate Guide to LLM Inference Optimization – Towards AI", the "Devansh" Medium post, a Scribd PDF, and the Hugging Face "AI Trends 2026" page. These are blog-grade, not primary literature.

**Other checkable things I tested:**
- The weights-plus-state arithmetic in the memory table (per-layer 1.31 MB, ×24 ≈ 31.5 MB) is correct for the stated config.
- The decode "ceiling" of about 165 tokens/s is just 672 GB/s ÷ 4.05 GB. That is a bandwidth upper bound, not a measurement. The follow-on "200+ tokens/s with 30–40% layer skipping" assumes the skipping works with no quality loss, and nothing in the PDF shows that.
- **Internal inconsistency.** The hardware section says the state "fits in the 48 MB L2". Its own sizing table gives ~45–90 MB for W=512, A=128 in 28–32 layers, which can exceed 48 MB. The L2 size itself I did not independently confirm. The 12 GB / 192-bit bus fits 672 GB/s only if the memory runs at 28 Gbps, which matches the PDF's stated speed.
- **The Bayesian-surprise "synthetic test result" in `science_of_learning.pdf` does not add up.**
  - It states prior = (0.65, 0.30, 0.05) and posterior ≈ (0.191, 0.794, 0.015), and then a surprise "≈ 0.779 nats".
  - I computed KL(posterior‖prior) from those exact numbers: **≈ 0.521 nats**. The reverse direction gives ≈ 0.564.
  - Neither equals 0.779. Treat every "Running this produces…" result in that chat as **unexecuted and unreliable** until you run the code yourself.
- The 0.65/0.25 recall-strain cutoffs in the grade table, and constants like `novelty_threshold=0.35`, `fit_floor=1e-4` and the double-well/refractory defaults, have **no source**. They are chat-invented defaults, and this plan treats them as such.

### 2.2 Ideas stated as fact with no evidence in the PDFs
- That a dual-timescale oscillator, a bistable latch and a refractory gate together beat a plain gated recurrence. No published support for this specific combination was found. It is a hypothesis for the prototype to test.
- That the biology/physics analogies (BZ waves, mycorrhizae, speckle) improve a language model. They are metaphors. The concrete things the PDF takes from them (refractory decay, double-well latch, phase rotation) can be tested directly without the analogy.
- That ternary/4-bit weights plus a fused kernel will give the claimed throughput on the 5070. No measurement is given.

---

## 3. Components: closest published footing, what must be adjusted, what is plain engineering

Status key: **P** = published and verified, can start from it. **A** = needs adjustment or research for your target behavior. **E** = pure engineering.

### Track 1: stateful compute

| Component | Closest established work (verified links) | What must be adjusted | Pure engineering |
|---|---|---|---|
| Fixed-size recurrent state instead of a KV cache (the base idea) | S4 <https://arxiv.org/abs/2111.00396>; Mamba <https://arxiv.org/abs/2312.00752>; Mamba-2/SSD <https://arxiv.org/abs/2405.21060>; LRU <https://arxiv.org/abs/2303.06349>; RWKV-7 <https://arxiv.org/abs/2503.14456>; linear attention <https://arxiv.org/abs/2006.16236>; Gated Delta Nets <https://arxiv.org/abs/2412.06464>; xLSTM <https://arxiv.org/abs/2405.04517> | Choose which of these is your *baseline* (Section 8). | Reuse existing implementations for baselines. |
| Fast oscillatory track (complex diagonal rotation with decay) | Complex diagonal recurrences in S4 and LRU (above); coRNN <https://arxiv.org/abs/2010.00951>; Oscillatory SSMs (LinOSS) <https://arxiv.org/abs/2410.03943> | The PDF's input-dependent phase and decay is close to LRU/Mamba-style selective decay. Must show what the *oscillation* adds beyond a gated complex-diagonal recurrence. | Diagonal updates fuse easily into one kernel. |
| Refractory gating (cooldown after a "fire") | LIF/spiking dynamics: Neftci et al. surrogate gradients <https://arxiv.org/abs/1901.09948>; free textbook *Neuronal Dynamics* <https://neuronaldynamics.epfl.ch/online/index.html>; token/depth routing with fixed capacity: Mixture-of-Depths <https://arxiv.org/abs/2404.02258> | Spiking models use refractory periods mainly for biological realism. Using it as a *salience throttle for token routing or state writes* is not a standard recipe, so it is mostly your design. Needs a differentiable training path (surrogate or straight-through, Section 5.1). | Fixed-capacity top-k gather and static shapes. |
| Bistable "latch" (double-well state, snaps to ±1) | Double-well/attractor memory in neuroscience: PLoS CB 2024 <https://doi.org/10.1371/journal.pcbi.1011354>; surrogate/straight-through estimators: Bengio et al. <https://arxiv.org/abs/1308.3432>. No published language-model layer with exactly this latch was found. | **Largest unknown.** Stability of the cubic term needs a step-size/damping analysis (study area 1). Real risk of getting stuck in one state. | Clamping and fp32 math inside the kernel. |
| **Training the nonlinear recurrence** | Parallel-scan training works for *linear* recurrences (Mamba, Mamba-2, LRU, linear attention above). | **Key issue, my reading, to be tested:** the refractory and latch updates depend on their own previous state through clamps and thresholds. That likely breaks the associative parallel scan, so training would loop one step at a time over the sequence. The PDF's own test uses a Python `for t in range(T)` loop. This limits sequence length and speed at training time. Options in D3. | Chunked/truncated BPTT, CUDA graphs. |
| Bounded sliding window + salience anchors | Sliding window + attention sinks: StreamingLLM <https://arxiv.org/abs/2309.17453>; window attention mixed with gated recurrences: Griffin <https://arxiv.org/abs/2402.19427>; keeping "heavy hitter" tokens: H2O <https://arxiv.org/abs/2306.14048>; recall-throughput tradeoff: Based <https://arxiv.org/abs/2402.18668>; memory driven by surprise: Titans <https://arxiv.org/abs/2501.00663> | StreamingLLM keeps the *first* few tokens as sinks and a recent window. Your idea writes anchors when the salience gate fires, which is closer to H2O/Titans. How anchors are chosen, evicted and read is your design. | Ring buffers, fixed shapes. |
| Exact long-range recall check | MQAR synthetic task from Zoology <https://arxiv.org/abs/2312.04927> | Use it as your recall test, not just the PDF's custom delayed-recall task. | Task generator is a few lines of code. |
| Low-bit / ternary weights | BitNet b1.58 <https://arxiv.org/abs/2402.17764>; llama.cpp/GPTQ/AWQ (the PDFs' own mentions); ITQ3_S is a preprint only | Quantization-aware training matters for ternary. Defer until the architecture works at full precision. | Packing formats and kernels. |
| Fused Triton kernel | Triton docs and the `triton-windows` fork <https://github.com/triton-lang/triton-windows>. Mamba and Mamba-2 are public examples of fusing recurrent state updates: <https://github.com/state-spaces/mamba> | The PDF's kernel was never run. Needs correctness tests against a plain PyTorch step before any speed claim. | All of it. |

### Track 2: cognitive/learning control

| Component | Closest established work (verified links) | What must be adjusted | Pure engineering |
|---|---|---|---|
| Bayesian surprise (KL of posterior vs prior over hypotheses) | Itti & Baldi <https://doi.org/10.1016/j.visres.2008.09.007> (the formula is standard, KL(posterior‖prior)). Related: Titans uses a different "surprise" (gradient size) for memory writes, <https://arxiv.org/abs/2501.00663> | The "novel hypothesis" fallback, spawn and prune rules and likelihood model are your design. The PDF's own example numbers are wrong (Section 2.1). | Tiny numeric code. Easy to unit-test. |
| Counterfactual "do" probing | Pearl, *Causal diagrams for empirical research*, Biometrika 1995 <https://doi.org/10.1093/biomet/82.4.702> | The PDF's `apply_do_intervention` removes edges or sets attributes on a *hand-built graph*, which is a simple structural intervention. It is not full do-calculus. Real causal identification would need a causal model that the system does not have. State this plainly in the design. | Graph edit operations. |
| Multi-hop / second-order Theory of Mind | OpenToM <https://arxiv.org/abs/2402.06044> (first- and second-order questions, false beliefs) | The PDF's belief-chain code is a hand-written event-tracking rule set. OpenToM is a *natural-language* benchmark, so parsing stories into events is the hard step. The PDF only parses simplified event dicts. | Data structures and tests. |
| Spaced repetition / forgetting curve | FSRS: <https://github.com/open-spaced-repetition/free-spaced-repetition-scheduler>; Cepeda et al. 2006 <https://doi.org/10.1037/0033-2909.132.3.354>; Roediger & Karpicke 2006 <https://doi.org/10.1111/j.1467-9280.2006.01693.x> | These results are about *human* memory and flashcard scheduling. Transfer to an artificial schema store is an unproven analogy. All constants must be your choices, not FSRS's. | Scheduler code. |
| Interleaving | Kornell & Bjork 2008 <https://doi.org/10.1111/j.1467-9280.2008.02127.x>; Rohrer & Taylor 2007 <https://doi.org/10.1007/s11251-007-9015-8> | Same caveat. Human-learning benefits do not automatically apply to a machine consolidation loop. | Batch sampler. |
| Schema induction by anti-unification | Anti-unification / program synthesis; DreamCoder <https://arxiv.org/abs/2006.08381>; ConceptARC <https://arxiv.org/abs/2305.07141>; ARC <https://arxiv.org/abs/1911.01547> | The PDF uses exact-attribute matching on hand-parsed graphs. Real grids and text need learned perception (study area 2). | Graph matching code. |
| Slot-style object grounding | Slot Attention <https://arxiv.org/abs/2006.15055> | Only needed when you leave pre-parsed inputs. | n/a |
| Continual learning / bounded forgetting | MESU, Bonnet et al., Nature Communications 2025 <https://doi.org/10.1038/s41467-025-64601-w>; BiMU above | Binary/Bayesian NN literature. An analogy to your schema store at best. | n/a |
| CSR graph + binary export + Zig FFI | CSR is a standard sparse format (SciPy docs). Zig `extern struct` is in the language docs <https://ziglang.org/documentation/master/> | Nothing published to adjust. The risk is the byte layout contract, which the PDF's own checklist already calls out. **It is premature**: Python-only is enough for the prototype. | All of it, and best postponed. |

---

## 4. How much trust the PDFs deserve (short version)
- Good: the *vocabulary and structure*. Most mainstream references hold up.
- Weak: anything stated as a result ("running produces…"). In the one case I could recompute, the numbers are inconsistent.
- Unknown: whether the proposed layer helps at all. That is exactly what the first prototype is for.
- Missing: a stated link between the two tracks.

---

## 5. Pre-implementation study areas (own section)

`study_areas.pdf` lists four areas. For each: what it is, what must be learned or decided *before coding*, and what the PDF cites for it.

### 5.1 Area 1: Training dynamics and gradient flow through stateful/hybrid loops
**What it is.** How to get gradients through a recurrence that has hard thresholds, a cooldown and a two-well latch without exploding, vanishing or locking up.
**Learn before coding:**
- Truncated vs full backprop-through-time, and online or "eligibility"-style updates (memory vs credit assignment over long distances).
- Straight-through and surrogate-gradient estimators, their bias, and temperature annealing (Neftci <https://arxiv.org/abs/1901.09948>; Bengio <https://arxiv.org/abs/1308.3432>).
- Stability of the discrete update `m_{t+1} = clamp(m_t + Δτ[a·m_t(1−m_t²) − λ·m_t + u_t], −1, 1)`. This is a standard Euler step on a double-well, so basic numerical-analysis stability applies (step size vs well slope).
- Why linear recurrences train in parallel (Mamba-2 <https://arxiv.org/abs/2405.21060>) and what breaks when you add state-dependent clamps (my Section 3 note).
- Oscillatory recurrent nets with proven gradient bounds: coRNN <https://arxiv.org/abs/2010.00951>; LinOSS <https://arxiv.org/abs/2410.03943>.

**Decide before coding:** D3 (how you will train it), D4 (what "stable" means).
**PDF's citations:** Neftci (verified); Mamba-2 (verified); "Otte et al." (**unverified**); Lyapunov-stable graph flows 2603.12557 (real, loosely relevant).

### 5.2 Area 2: Neural-to-symbolic grounding and program/rule induction
**What it is.** Going from clean, pre-parsed graphs to raw language or pixels. Latent vectors have to become nodes, edges and executable transform operations.
**Learn before coding:**
- Object-centric and slot-based binding (Slot Attention <https://arxiv.org/abs/2006.15055>) and discrete assignment (Gumbel-softmax / Sinkhorn).
- Program synthesis and library learning (DreamCoder <https://arxiv.org/abs/2006.08381>).
- Anti-unification over-generalization, and the near-miss negatives rule.
- ARC-family evaluation: ConceptARC <https://arxiv.org/abs/2305.07141>.

**Decide before coding:** D5 (how tightly the symbolic part is allowed to be hand-built in v1).
**PDF's citations:** Chollet (verified); ConceptARC (named, link not given in the PDF; the verified paper is above); SymbolLKG and 2605.01293 (real, but they are 2026 preprints I did not read in depth).

### 5.3 Area 3: Systems profiling, low-bit quantization, memory-tier scheduling
**What it is.** Whether fusing the state update actually pays off in practice. This covers GPU occupancy, register pressure, memory-bandwidth limits, quantization-aware training vs post-training quantization, and cheap data handoffs between Python, GPU and Zig.
**Learn before coding:**
- Roofline analysis (bytes moved vs math), measured on your own GPU, not assumed from a spec sheet.
- Triton basics and a correctness-first workflow: write the plain PyTorch step, then a kernel, then compare outputs on the same inputs.
- Ternary/low-bit (BitNet b1.58 <https://arxiv.org/abs/2402.17764>) and why outlier handling matters.
- FFI byte-layout discipline (struct packing, alignment, integer widths).

**Decide before coding:** D6 (hardware target and when to start kernels).
**PDF's citations:** ITQ3_S/TurboQuant (real preprint, single author, **treat as unconfirmed**); Mamba-2, RWKV (verified); "AWQ/GPTQ/FP8/FP4 workflows" (generic, no specific papers given).
**Practical note:** Triton needs an NVIDIA GPU. It does not run on this box. See Section 7.

### 5.4 Area 4: Epistemic calibration, active exploration, continual stability
**What it is.** Making sure confidence numbers mean something, and that the system neither thrashes nor freezes as it learns.
**Learn before coding:**
- Proper scoring rules, temperature/confidence calibration.
- Active learning and information-gain exploration.
- Stability–plasticity trade-offs and bounded forgetting (MESU <https://doi.org/10.1038/s41467-025-64601-w>; BiMU <https://proceedings.mlr.press/v306/cottart26a.html>).
- The aleatoric vs epistemic split. The PDF's cited ACL-2026 item is **unverified**. Search "epistemic aleatoric uncertainty language models" for real entries.

**Decide before coding:** D7 (surprise, error and plasticity thresholds and how they are scored).
**PDF's citations:** Itti & Baldi (verified); OpenToM (verified); BiMU (verified, loosely relevant); the dual-uncertainty paper (**unverified**).

### 5.5 The PDF's own suggested order and checklist (kept as stated)
1. Verify math and stability on small synthetic tasks first: the wave/refractory/latch step, and the do-probe + surprise + ToM logic.
2. Check numerical and FFI boundaries: step-size stability, clamp bounds, binary round-trips.
3. Record baseline telemetry on small runs: step time, memory, recall/transfer accuracy, false-belief leakage.

**Gaps the PDF does not mention (my additions):**
- How the two tracks connect (D1).
- Which strong baselines to use (the PDF compared against only a plain decaying recurrence).
- Whether training can be parallel (Area 1 note).
- A reproducible evaluation protocol, with seeds and fixed splits.

---

## 6. The "two papers" referred to in `study_areas.pdf`
This section records exactly what the PDF says, so you can ask Damian where they are. The PDF gives **no titles, authors, dates, links or file names** for them.

Exact wording in `study_areas.pdf`:
1. User prompt, page 1: *"I am exploring a new approach to language model design. These are the two papers I have going on for the structure and different routes to go. And I want to know, is there any other area of study I should go into before I start implementing this build?"*
2. Response, page 1: *"Your two documents establish a clear division between hardware-aligned stateful compute (dual-timescale oscillatory + bistable latch dynamics, refractory gating, bounded sliding window + salience anchors, fused Triton kernels) and closed-loop cognitive/learning control (Bayesian surprise, counterfactual do-probing, multi-hop Theory of Mind, spaced/interleaved schema induction, and CSR/Zig FFI representations)."*
3. User prompt, page 3: *"Awesome. Let's dive into it and get all of these areas of studies brought in to the same depth that the other two papers, which obviously are conversations with you and a different conversation saved to a PDF. Let's get the same amount of rigor and research done."*
4. Response, page 3: *"…bring your pre-build research up to the depth of your two earlier threads…"*
5. Per-area "What your docs cover" lines (pages 1–2) say the two documents contain: forward equations, surrogate/straight-through intuition and synthetic recall sweeps; graph parsers for ConceptARC grids and OpenToM event dicts; anti-unification over `RelationalGraph`/`CSRGraph`; VRAM budgets, L2 cache sizing, fused Triton step kernels; CSR binary export (`CSRG0001`); Zig `extern struct` FFI definitions; KL Bayesian surprise with a novel fallback; power-law spacing `R(dt, S)`; schema pruning.

**What this tells us:**
- The "two papers" are described as **two Gemini conversations saved as PDFs**. Those two chats are probably the other two PDFs in the folder: `compute_bloat.pdf` for Track 1 and `science_of_learning.pdf` for Track 2.
- Evidence: every item the study-areas chat lists for the two documents appears in them. Triton/latch/refractory/L2/VRAM are in `compute_bloat.pdf`. ConceptARC/OpenToM parsers, `CSRG0001`, Zig FFI, multi-hop ToM and spacing are in `science_of_learning.pdf`.
- It is **not certain**. The PDF itself never names them. The folder-export timestamps (12/9/26, 9:11 AM and 10:40 AM) are export times, not chat dates.
- Chat URLs, in case they help find the originals:
  - Study areas: `https://gemini.google.com/app/bc0e6b10a0b5c9fc`
  - Compute bloat: `https://gemini.google.com/app/eec3350b7a140f4f`
  - Science of learning: `https://gemini.google.com/app/38c66e221216bb5b`

**Questions for Damian:**
- Are `compute_bloat.pdf` and `science_of_learning.pdf` the two papers, or are there separate write-ups?
- Do the original chats continue past where the PDFs stop? `compute_bloat.pdf` ends with "Let's go ahead and do the sweep… and then once we have that data will move onto linking in the training loop", so any run results and the follow-up are missing.
- Is the actual `thought_algo/` code folder (the one the build prompt generated) on his Windows machine? Only the *prompt* to generate it is in the PDF, not the generated files or any run results.

---

## 7. What will not work on CPU / this box / the free tier
- **Triton kernels need an NVIDIA GPU.** They will not run on this CPU-only box or on a plain CPU. Free options:
  - Google Colab free tier (a T4-class GPU is typically offered, not guaranteed).
  - Kaggle free GPU notebooks (weekly quota).
  - Your own RTX 5070. On Windows you need the `triton-windows` fork <https://github.com/triton-lang/triton-windows> and a PyTorch build for Blackwell (CUDA 12.8 or newer), as the PDF itself notes. Check version compatibility first.
- Consequences: the fused kernel is **phase 3**, not phase 1. Phase 1 uses plain PyTorch on CPU, or on a free GPU if you want faster runs.
- The nonlinear step loop (Section 3) will be slow on CPU for long sequences, which is another reason to start with short sequences.
- FP8/FP4 tensor-core paths and register-pressure/occupancy tuning only mean anything on a real GPU. Nothing in them can be tested on CPU.
- Ternary/4-bit training is best deferred. CPU speedups from low-bit math need specialized kernels that do not exist yet in this design.
- ConceptARC/OpenToM loaders use the Hugging Face `datasets` and `huggingface_hub` libraries, which are small. The datasets are modest in size but I did not measure them. **Check sizes before downloading.**
- PyTorch is **not installed** on this box right now. A CPU-only wheel is a few hundred MB, which is about the whole budget. Either Damian approves it, or phase 1 runs on Colab/Kaggle where PyTorch is preinstalled. This is decision D2.

---

## 8. Smallest-possible first prototype (costs nothing)

**Goal of the prototype:** answer one question, "does the wave + refractory + latch state do anything useful compared with simpler recurrences and a same-size dense transformer, at tiny scale?" It does not try to prove the whole design.

### Phase 0: no downloads, no GPU
- Write a tiny synthetic task generator: delayed recall plus an MQAR-style key-value recall task (Zoology <https://arxiv.org/abs/2312.04927>). The data is generated locally, with zero download.
- Unit tests for the three pieces the PDF itself says to test first, run in plain Python/NumPy: the double-well step stability, the surprise calculation, and the false-belief tracker. Fix the numeric inconsistency from Section 2.1 first.

### Phase 1: language-model task, CPU-friendly
- **Data:** TinyStories (Eldan & Li, <https://arxiv.org/abs/2305.07759>). Use **only** the validation file, `TinyStories-valid.txt`, **19,447,282 bytes (about 19 MB)** per the dataset file listing on <https://huggingface.co/datasets/roneneldan/TinyStories>. Split it yourself into train and held-out parts. **Do not download the 1.9 GB train file.** Alternative, smaller: WikiText-2, with its train parquet about 6 MB <https://huggingface.co/datasets/Salesforce/wikitext>.
- **Tokenization:** character-level first. It needs no tokenizer training and keeps the vocabulary tiny.
- **Models (same parameter count, within a tolerance you choose, D8):**
  1. Dense causal-attention transformer baseline.
  2. Sliding-window transformer, with and without attention-sink tokens (StreamingLLM idea).
  3. A plain gated linear recurrence (LRU/GRU-style), as the "simple state" baseline.
  4. Your hybrid: wave + refractory + latch state, plus window and anchors.
- **Measure, never assume** (all measured on the same machine):
  - held-out loss/perplexity at equal training steps and at equal wall-clock time;
  - recall accuracy vs distance on the Phase 0 tasks;
  - peak memory and step time vs context length (this is where the "no growing cache" claim gets tested);
  - training stability: loss curves, how often the latch saturates, gradient norms (from the PDF's own telemetry list).
- **Seeds:** at least several, so one lucky run is not mistaken for a result. How many is D9.

### Phase 2: Track 2 in pure Python, still free
- Get the real `thought_algo/` code from Damian (Section 6) or regenerate it from the PDF's build prompt.
- Run its own checks on the synthetic cases only. Do not wire it into the language model yet.
- Run ConceptARC-100 and OpenToM *only after* checking dataset size and getting an okay.

### Phase 3: GPU, only if Phase 1 shows promise by Damian's own criteria
- Triton kernel with a correctness test against the plain PyTorch step, then a speed comparison on the 5070.
- Quantization, CSR/Zig FFI and the Track 2 ↔ Track 1 link come after that.

### Explicitly not in the first prototype
Ternary weights, Zig FFI, kernel fusion, a big model, the full ConceptARC/OpenToM pipeline, any claim of speedup.

---

## 9. Open decisions Damian must make (options only)

I have **not** chosen any of these.

**D1. How the two tracks connect.** The PDFs never say. Options:
- (a) Track 2 sits outside the model as a controller that decides when to read, write and consolidate, and the model is a plain component.
- (b) Track 2's surprise signal drives Track 1's gates (salience, latch writes).
- (c) Keep them separate research projects for now and only build Track 1 as the language model.
- (d) Something else Damian has in mind.

**D2. Compute setup for phase 1.**
- (a) Approve a CPU-only PyTorch install on the box (check the size first, about the budget).
- (b) Run on Colab/Kaggle free GPUs.
- (c) Run on his Windows machine with the 5070.
- (d) NumPy-only, which is impractical beyond toy tests.

**D3. How to train the nonlinear recurrence.**
- (a) Accept sequential step-by-step training and keep sequences short.
- (b) Make the gates depend on the *input only*, not the state, so a parallel scan can work (this changes the design).
- (c) Chunked or truncated backprop.
- (d) Online/eligibility-style updates.

**D4. What "stable" means for the latch/oscillator, and the pass/fail rule.** Possible measures: gradient-norm bounds, fraction of saturated units, no NaNs over N steps, eigenvalue/damping bounds. Damian sets the thresholds.

**D5. How much hand-built structure is allowed in v1 of Track 2.** Options: hand-parsed graphs only; a learned extractor on toy inputs; none yet.

**D6. Hardware target and kernel timing.** Options: CPU first, then free GPU, then the 5070; or go straight to the 5070.

**D7. Scoring of Track 2.** For each of the following Damian sets the rule: surprise threshold, novelty/fit thresholds, plasticity gating, the recall-strain grade cutoffs, whether to score with KL(post‖prior) or another divergence, and how false-belief leakage is counted.

**D8. What "same size" means for the baseline.** Options: equal parameter count; equal state memory; equal training FLOPs; equal wall-clock. And the allowed tolerance (e.g. within some percent). Damian picks the percent.

**D9. Success and failure rules for the prototype.** Options: beats the dense baseline on loss at equal size; matches it with less memory at long context; beats the simple-recurrence baseline on recall at long distance; or any combination. Also the number of seeds, what counts as a real difference, and what result would make him drop the idea.

**D10. Which benchmark(s) are the official test.** Options: TinyStories held-out loss, MQAR, a long-context needle test, ConceptARC/OpenToM, or a mix.

**D11. Which mechanisms to ablate, and in what order.** Options: add one at a time (oscillator → refractory → latch → anchors), or all together then remove one at a time.

**D12. Where the two source papers are.** See Section 6.

**D13. Cutoffs for dropping a component** (for example, if the latch never beats the simple state in ablations). He should write the rule *before* seeing results.

---

## 10. Suggested next steps (nothing started)
1. Damian answers D1, D2 and the Section 6 questions.
2. Phase 0: write the task generators and the three small tests, and fix the surprise-number inconsistency.
3. Damian reviews the metrics, tolerances and pass/fail choices (D4, D8, D9) before any model is trained.
4. Then Phase 1.

Verification scripts and raw lookups are in `verify/` (small helper scripts only).
