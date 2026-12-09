# Interface Research: How a learning/control side connects to a main model

Project: Damian Arthur Palumbo's experimental language model.
Written: Wed Dec 9, 2026 (America/Indianapolis). Companion to `build_plan.md`.
Status: **research only.** No code was written, nothing was built, and nothing large was downloaded.

## 0. The question and ground rules
Damian's decision (D1): build the **main brain** (Track 1, the stateful compute core) and the **learning side** (Track 2) separately, under the same rules and constraints, and merge them later. The merge point should copy how biology and established AI systems already connect a learning/control system to a main model.

Rules for this document:
- Every paper or link below was opened this session and the title and authors matched (arXiv page, Crossref/PubMed record, or publisher page). What each one says is taken from its abstract or text. Where I add an opinion about how it maps to this design, it is labelled **"Maps to our design (suggestion)"**.
- **No numbers, thresholds, tolerances or pass/fail rules are set here.** Those are in Section 8 as open decisions for Damian.
- **Limits of the search.** I verified the specific works named below. I did not run an exhaustive literature survey. When I say "I did not find a paper that does X", it means none of the works I checked do X.

### Vocabulary (plain words)
- **Core** = the main brain: the oscillator/latch/refractory state, the window and the anchors (Track 1).
- **Learner** = the learning side: surprise scoring, "what if" probes, belief tracking about other agents, spaced/interleaved schema building (Track 2).
- **Plug** = the set of signals and data structures that cross between the two.
- Four kinds of thing can cross:
  1. **Reports** going up from the core: errors, surprise, uncertainty, "I'm about to write this".
  2. **Knob settings** going down to the core: how strongly to learn right now, how easily to write to memory, how sticky to be.
  3. **Training data and order**: which examples the core sees, and when.
  4. **Edits to the core's weights or fast state**: a slow learner writes into a fast learner.

---

## 1. Biology: what flows between the learner and the main system

For each system: the signal, which direction, how fast, and a suggested mapping. The mappings are suggestions, not conclusions.

### 1.1 Dopamine and reward-prediction error
- **Source:** Schultz, Dayan & Montague, "A neural substrate of prediction and reward", *Science* 1997. <https://doi.org/10.1126/science.275.5306.1593> (PubMed record: <https://pubmed.ncbi.nlm.nih.gov/9054347/>). Its abstract says dopamine neurons in primates have output that "apparently signals changes or errors in the predictions of future salient and rewarding events", understood through theories of adaptive optimizing control.
- **Signal:** one number, "better or worse than I expected".
- **Direction:** from a small midbrain system out to wide areas of the brain (a broadcast). It does not carry content, only how much to change.
- **Timescale:** fast, phasic (events), rather than slow drift. This comes from the abstract's description of signals tracking prediction changes. I did not extract the milliseconds.
- **Maps to our design (suggestion):** a single "prediction-error broadcast" scalar from the learner to the core's learning-rate/write gates. It would say "just now the core was wrong in a way that matters; learn more here" or "nothing new; hold still".
- **Related and verified:** Dabney et al., distributional dopamine code, *Nature* 2020 <https://doi.org/10.1038/s41586-019-1924-6>. It is a refinement where different dopamine cells carry different predictions. It suggests a *vector* of error signals rather than one scalar could be an option.

### 1.2 The full set of neuromodulators as "knobs"
- **Doya, "Metalearning and neuromodulation", *Neural Networks* 2002.** <https://doi.org/10.1016/S0893-6080(02)00044-8>. Abstract: dopamine signals the error in reward prediction, serotonin controls the time scale of reward prediction, noradrenaline controls the randomness in action selection, and acetylcholine controls the speed of memory update.
- **Direction:** from slow global chemical systems down to the learning machinery spread across the brain.
- **Maps to our design (suggestion):**
  - "speed of memory update" is a plasticity or write-rate knob on the core.
  - "randomness" is a sampling temperature or exploration knob.
  - "time scale of prediction" is a decay or horizon knob for the oscillator and latch.
  - The shape of the idea is a **small panel of global knobs**, each with one meaning, rather than a detailed message.

### 1.3 Acetylcholine and norepinephrine as uncertainty signals
- **Yu & Dayan, "Uncertainty, neuromodulation, and attention", *Neuron* 2005.** <https://doi.org/10.1016/j.neuron.2005.04.026>. Abstract: acetylcholine signals **expected uncertainty** (known unreliability of cues in a context); norepinephrine signals **unexpected uncertainty** (e.g. an unsignalled context switch). Together they enable inference and learning in noisy, changeable environments.
- **Aston-Jones & Cohen 2005** (locus coeruleus–norepinephrine, adaptive gain). <https://doi.org/10.1146/annurev.neuro.28.061604.135709>. Abstract: phasic LC activity is linked to exploitation and tonic activity to disengagement and search for alternatives, with frontal areas monitoring utility.
- **Direction:** the learner or monitoring areas compute the uncertainty, then broadcast it to the processing areas, changing how much new evidence counts.
- **Timescale:** the two uncertainty types differ: one is slowly learned context reliability, the other is a fast alarm. I am describing this from the abstracts.
- **Maps to our design (suggestion):** keep two separate quantities, "this input source is usually noisy" and "something just changed". This matches `science_of_learning.pdf`'s own advice to keep error, surprise and plasticity separate. The "something changed" alarm could raise write-readiness (lower latch threshold or raise anchor salience). The "usually noisy" quantity could lower how much a single event moves the core.

### 1.4 Basal ganglia gating of cortex and thalamus
- **O'Reilly & Frank, "Making working memory work: a computational model of learning in the prefrontal cortex and basal ganglia", *Neural Computation* 2006.** <https://doi.org/10.1162/089976606775093909>. Abstract: midbrain, basal ganglia and amygdala together form an actor-critic architecture; the critic learns which prefrontal representations are task relevant and trains the actor, which provides **a dynamic gating mechanism for controlling working memory updating**.
- **Earlier model:** Frank, Loughry & O'Reilly 2001, *Cognitive, Affective & Behavioral Neuroscience*, <https://doi.org/10.3758/cabn.1.2.137>.
- **Action-selection model:** Gurney, Prescott & Redgrave 2001, *Biological Cybernetics*, <https://doi.org/10.1007/pl00007984>.
- **Signal:** a discrete "open the gate / keep it shut" decision per memory slot.
- **Direction:** the gate controller reads the state, then writes a permission signal down to the memory it controls. A reward-style error trains the controller.
- **Timescale:** per step or per event for gating; slower learning for the controller.
- **Maps to our design (suggestion):** this is the closest biological match to **"refractory gating + latch + anchor writes"**. The "gate controller" could be the learner. It decides when a latch may flip or an anchor slot may be written, using the surprise report, and is itself trained by the error broadcast from 1.1.

### 1.5 Hippocampal replay and complementary learning systems
- **McClelland, McNaughton & O'Reilly 1995**, *Psychological Review*. <https://doi.org/10.1037/0033-295X.102.3.419>
- **Kumaran, Hassabis & McClelland, "What learning systems do intelligent agents need?", *Trends in Cognitive Sciences* 2016.** <https://doi.org/10.1016/j.tics.2016.05.004>. Abstract: two learning systems; neocortex slowly acquires structured knowledge, hippocampus quickly learns individual experiences; replay allows **goal-dependent weighting of experience statistics**; the paper notes relevance to designing AI agents.
- **Replay evidence:** Wilson & McNaughton 1994, *Science*, <https://doi.org/10.1126/science.8036517>; Foster & Wilson 2006, *Nature*, <https://doi.org/10.1038/nature04587>.
- **Signal:** stored episodes (data), not a scalar. A fast memory re-presents selected experiences to the slow learner.
- **Direction:** the fast store sends replay batches to the slow core. The slow core's errors and the goal feed back into what gets replayed.
- **Timescale:** online writes into the fast store, offline (rest/sleep-like) consolidation into the slow system.
- **Maps to our design (suggestion):** the anchor bank and an episodic buffer are the fast store, the main weights are the slow store, and the spaced/interleaved scheduler decides what is replayed. This is the natural home for Track 2's **scheduler picks training data**.

### 1.6 Prefrontal cortex as a meta-learner
- **Wang et al., "Prefrontal cortex as a meta-reinforcement learning system", *Nature Neuroscience* 2018.** <https://doi.org/10.1038/s41593-018-0147-8>. Abstract: the dopamine system trains the prefrontal cortex to operate as **its own free-standing learning system**.
- **Companion AI paper (same group):** "Learning to reinforcement learn", <https://arxiv.org/abs/1611.05763>: a recurrent network trained with one RL algorithm whose dynamics implement a second, learned RL procedure.
- **Signal / direction:** a slow outer process shapes the weights, and then a fast recurrent network "learns inside its activations" without further weight changes.
- **Maps to our design (suggestion):** the core's recurrent state could itself be the "fast learner". The learner side trains it over many episodes (slow), and during use the core adapts through state alone. This is also a hint that **some learning can live in the core's state and not in separate machinery**.

### 1.7 The common rule: three-factor learning
- **Frémaux & Gerstner, "Neuromodulated spike-timing-dependent plasticity, and theory of three-factor learning rules", *Frontiers in Neural Circuits* 2016.** <https://doi.org/10.3389/fncir.2015.00085>.
- **Plain meaning:** a synapse changes when (1) the sending cell and (2) the receiving cell were active together *and* (3) a global broadcast says "this mattered". Local activity makes a temporary candidate; the broadcast decides whether it sticks.
- **Maps to our design (suggestion):** the core keeps local "eligibility" in its state, and the learner broadcasts the third factor. This is the cleanest biological template for the plug in Section 4, Option A.

---

## 2. AI systems: what flows between learner and model

### 2.1 Actor-critic RL
- **Source:** Mnih et al., A3C, <https://arxiv.org/abs/1602.01783>. Textbook: Sutton & Barto, *Reinforcement Learning: An Introduction* (author site <http://incompleteideas.net/book/the-book-2nd.html>; the link returned an HTTP 500 error on my check, so verify it yourself).
- **Signal:** the critic sends a value estimate and error (advantage) to the actor. The actor sends actions to the world.
- **Direction:** critic → actor (teaching signal); actor → environment (behavior).
- **Timescale:** per step, with batch updates.
- **Biological link:** O'Reilly & Frank (1.4) explicitly model basal ganglia and midbrain as an actor-critic.
- **Maps to our design (suggestion):** learner = critic (judges "was that write/gate decision good?"); core's gates = actor. The reward is defined by Damian (see Section 8).

### 2.2 Surprise and curiosity
- **Pathak et al. 2017, curiosity from prediction error in a learned feature space.** <https://arxiv.org/abs/1705.05363>. Abstract: curiosity is the error in the agent's ability to predict the consequence of its actions, in a learned feature space that ignores aspects of the environment that cannot affect the agent.
- **Burda et al., Random Network Distillation.** <https://arxiv.org/abs/1810.12894>
- **Houthooft et al., VIME**, information-gain exploration. <https://arxiv.org/abs/1605.09674>
- **Schmidhuber 2010, "Formal theory of creativity, fun, and intrinsic motivation".** <https://doi.org/10.1109/TAMD.2010.2056368>
- **Itti & Baldi** (already in the plan), Bayesian surprise as KL from prior to posterior. <https://doi.org/10.1016/j.visres.2008.09.007>
- **Signal:** a number, "how unpredicted was this". It is used as a reward (to explore) or as a priority (what to store/replay).
- **Direction:** from a predictor (often a separate small model) to the policy or memory.
- **Timescale:** per step.
- **Lesson from Pathak:** raw prediction error can be dominated by noise that can't be learned. They deal with this by predicting in a learned space that ignores irrelevant parts. That matches the aleatoric vs epistemic warning in `study_areas.pdf`.
- **Maps to our design (suggestion):** surprise scales the **latch threshold** or the **anchor salience**. The same number can also rank episodes for replay.

### 2.3 Prioritized replay and curricula
- **Schaul et al. 2015, Prioritized Experience Replay.** <https://arxiv.org/abs/1511.05952>. Abstract: replay important transitions more frequently instead of uniformly.
- **Bengio et al. 2009, Curriculum learning, ICML.** <https://doi.org/10.1145/1553374.1553380>
- **Graves et al. 2017, Automated curriculum learning for neural networks.** <https://arxiv.org/abs/1704.03003>
- **Shin et al., generative replay for continual learning.** <https://arxiv.org/abs/1705.08690>
- **Mnih et al., DQN, *Nature* 2015** (the original experience-replay buffer in deep RL). <https://doi.org/10.1038/nature14236>
- **Signal:** a priority score per stored item or per task, going from the learner to the data sampler.
- **Direction:** learner → data pipeline → core.
- **Timescale:** per batch or per epoch.
- **Maps to our design (suggestion):** the spaced/interleaved scheduler is the sampler. The score could come from recall strain or surprise. Note the schemas in `science_of_learning.pdf` come from human-learning research and FSRS-style scheduling. Using them as an ML sampling rule is an analogy to test, not a proven method.

### 2.4 Meta-learning and learned optimizers
- **MAML**, <https://arxiv.org/abs/1703.03400>: train initial parameters so a few gradient steps adapt quickly.
- **RL²** <https://arxiv.org/abs/1611.02779> and "Learning to reinforcement learn" <https://arxiv.org/abs/1611.05763>: a recurrent network learns the learning algorithm in its state.
- **Learned optimizers:** Andrychowicz et al. <https://arxiv.org/abs/1606.04474>; VeLO <https://arxiv.org/abs/2211.09760>.
- **Survey:** Hospedales et al. <https://arxiv.org/abs/2004.05439>.
- **Signal:** outer loop gives *initializations or update rules*, inner loop gives *performance on tasks*.
- **Direction:** both ways, on two timescales (outer slow, inner fast).
- **Maps to our design (suggestion):** the learner could set *how* the core updates (a learned update rule or plasticity gain), trained across many small tasks.
- **Caution:** these need second-order or unrolled training, which is expensive and costs engineering effort in C++/CUDA.

### 2.5 Hypernetworks and fast weights
- **HyperNetworks**, Ha et al. <https://arxiv.org/abs/1609.09106>. Abstract: one network generates the weights for another; they show it for LSTMs.
- **Fast weights**, Ba et al. <https://arxiv.org/abs/1610.06258>. Abstract: variables that change slower than activities but much faster than ordinary weights store temporary memories of the recent past.
- **Linear transformers as fast weight programmers**, Schlag et al. <https://arxiv.org/abs/2102.11174>: a link between linear attention and weight-writing memories.
- **Signal:** the slow network sends weight values or low-rank weight updates to a fast memory.
- **Direction:** slow → fast, per step or per chunk.
- **Maps to our design (suggestion):** the oscillator/latch state could be treated as "fast weights" and the learner as the programmer.

### 2.6 Mixture-of-experts and routing gates
- **Sparsely-gated MoE**, Shazeer et al. <https://arxiv.org/abs/1701.06538>; **Switch Transformers**, <https://arxiv.org/abs/2101.03961>; **Mixture-of-Depths** (already in the plan), <https://arxiv.org/abs/2404.02258>.
- **Signal:** a router scores each token and chooses which experts or layers run.
- **Direction:** the router reads the token or state, and sends a "go here" mask to the compute.
- **Timescale:** per token.
- **Maps to our design (suggestion):** this is the hardware-friendly template for **refractory-gated routing**. A learned router is the "controller" and its inputs could include learner signals as well as the token.

### 2.7 Test-time training / learning inside the model
- **Sun et al. 2019**, test-time training for distribution shift. <https://arxiv.org/abs/1909.13231>
- **TTT layers**, Sun et al. 2024. <https://arxiv.org/abs/2407.04620>. Abstract: the hidden state is a machine learning model and the update rule is a step of self-supervised learning.
- **Titans**, Behrouz et al. <https://arxiv.org/abs/2501.00663>. From the paper's text: a neural long-term memory where surprising events are more memorable; **surprise is measured by a gradient** on the memory's loss; a decay mechanism generalizes forgetting in modern recurrent models; and it is equivalent to meta-optimizing with mini-batch gradient descent, momentum and weight decay.
- **Signal:** the self-supervised loss on the incoming data *is* the learning signal. No outside teacher.
- **Direction:** the model updates its own fast memory using its own surprise.
- **Timescale:** per token or per chunk.
- **Maps to our design (suggestion):** an in-core alternative to a separate learner: the core measures its own surprise and writes accordingly. Track 2's Bayesian surprise is a *different*, probability-over-hypotheses definition. Whether to use gradient surprise, hypothesis-KL surprise, or both is an open decision (D-I5).

### 2.8 Published work where a controller modulates gates or state of a recurrent or state-space model
These are the closest direct precedents I verified. None combines all of: slow learner side + Bayesian surprise + oscillator/latch core.

| Work | What crosses | Direction and timescale | Why it matters here |
|---|---|---|---|
| **Backpropamine**, Miconi et al. 2020 <https://arxiv.org/abs/2002.10585> | A learned "neuromodulation" signal controls how much each fast Hebbian synapse changes. | The network itself computes the signal each step. Slow weights trained by gradient descent. Abstract: neuromodulated plastic LSTMs outperformed standard LSTMs on a language modeling benchmark with matched parameter count. | Closest published form of "three-factor" plasticity inside a recurrent net, trained with gradients. Predecessor: Differentiable plasticity <https://arxiv.org/abs/1804.02464>. |
| **ANML**, Beaulieu et al. 2020 <https://arxiv.org/abs/2002.09571> | A neuromodulatory network gates the forward pass of a prediction network, which also indirectly controls which parts learn. | Meta-learned over sequences of tasks. | A clean example of a **separate gating network** that keeps a main network from forgetting. |
| **HyperNetworks** (above) | A small network generates the main LSTM's weights. | Per step. | A recurrent core controlled from the side. |
| **Hierarchical multiscale RNN**, Chung et al. 2016 <https://arxiv.org/abs/1609.01704> | Learned boundary/timescale mechanism lets layers update at different rates. | Different layers on different timescales. | Direct precedent for **dual-timescale** state with learned update timing. |
| **Neuromodulated State Space Models (NeuSSM)**, *Scientific Reports* 2026 <https://www.nature.com/articles/s41598-026-69365-x> | Dopamine-inspired gain operators that gate an SSM. The paper states it recovers S4 as a special case and approximates Mamba-style selectivity, and gives a stability analysis. | Gain λ set within the model. | The nearest published SSM + neuromodulation work I found. It is a single 2026 journal paper at modest scale. Do not read more into it than its own limitations section. |
| **Metacontroller** (Kobayashi et al., Google) <https://arxiv.org/abs/2512.20605> | A higher-order sequence model emits internal controllers that change the residual stream of a base autoregressive model, with a learned switch and termination condition. | Controllers change sparsely over long timescales, while the base runs per token. | A published example of a slow controller steering a fast sequence model, with a learned "when to switch". |
| **EM-LLM**, Fountas et al. 2024 <https://arxiv.org/abs/2407.09450> | **Bayesian surprise** segments token streams into episodic events, which are retrieved later. | Online segmentation, retrieval at read time. | The only verified language-model paper I found that uses *Bayesian surprise* to organize memory. It does this with no fine-tuning, outside the model's weights. |
| **Adaptive Computation Time**, Graves <https://arxiv.org/abs/1603.08983> | A learned halting signal decides how many steps a recurrent network takes. | Per input step. | Template for a "think longer when unsure" signal. |
| **Recurrent Independent Mechanisms**, Goyal et al. <https://arxiv.org/abs/1909.10893> | Modules compete for access, and only some update at each step. | Per step. | A precedent for sparse, competitive state updates. |
| **Neuromodulation-inspired gated associative memory**, Goto et al. <https://arxiv.org/abs/2512.13859> | An auxiliary layer of neuromodulators multiplicatively gates a recurrent memory network. | Activity-dependent. | A theory paper on how gating changes memory capacity and stability. Useful for reasoning about the latch, not a language-model recipe. |
| **Surprise as a Signal for Plasticity and Metacognition**, Mouchon 2026 <https://arxiv.org/abs/2606.31495> | A prediction-error gate decides what is written to a fast memory; a replay phase consolidates writes into a slow readout. | Online writes, offline replay. | Matches the fast-store/slow-store + surprise gate pattern. It is a **single-author independent preprint**. Treat as unreviewed. |

**Gap statement:** I did not find a paper that has a *separate slow learner* feeding Bayesian-surprise and uncertainty signals into the *latch and refractory gates* of an oscillator-style recurrent core. The pieces exist separately (EM-LLM for Bayesian surprise, Backpropamine/NeuSSM for neuromodulation, Metacontroller for slow-controller-over-fast-model, Titans for surprise-driven memory writes). The combination is new ground, so the plug should be built to be tested step by step.

---

## 3. Patterns that repeat across biology and AI
1. **Broadcast scalars are cheap and common.** Dopamine (1.1), the neuromodulator panel (1.2), three-factor rules (1.7), Backpropamine and NeuSSM (2.8). They say *how much to change*, not *what*.
2. **Gates are usually decided locally and trained by a slower signal.** Basal ganglia and PBWM (1.4), MoE routers (2.6), ANML (2.8).
3. **Fast store plus slow store, with replay in between.** CLS (1.5), Titans/TTT (2.7), the Mouchon preprint (2.8).
4. **Two timescales are normal.** Fast online effects (state, gates) and slow offline effects (weights, schemas, replay).
5. **Raw surprise can mislead.** Noise can look surprising (Pathak), so uncertainty has to be split into "expected noise" and "something changed" (Yu & Dayan).
6. **Learning can live inside the recurrent state** (Wang et al., RL², TTT). That reduces how much separate machinery is needed.

---

## 4. Candidate interface designs ("the plug")
These are options only. None is chosen. Quantities written in `[brackets]` are placeholders for Damian to define.

### Option A: "Neuromodulator bus" (a few scalar knobs plus a few reports)
**Idea:** the biology-style design (1.1–1.3, 1.7). Almost nothing crosses.

| Crosses | Direction | Form | Timescale |
|---|---|---|---|
| Prediction error / surprise summary | core → learner | a few numbers per chunk (per-layer or global) | per chunk |
| Expected-uncertainty and unexpected-uncertainty estimates | learner → both | two numbers | per chunk, with slow drift |
| Write-readiness (shifts latch threshold, anchor salience, refractory strength) | learner → core | a few numbers, optionally per layer | per chunk |
| Plasticity gain (how much the core's own learning should change) | learner → core | a number | per chunk |
| Third-factor "stamp in" broadcast | learner → core | a number | per event |

- **Pros:** tiny interface, easy to define as a fixed struct in C++/CUDA (scalars can live in constant memory); the core stays usable alone with the knobs left at defaults; closest to published neuromodulation work; easiest to log and inspect.
- **Cons:** scalars are coarse. The learner cannot say *which* memory or *which* schema. The learner needs its own way to turn "what it knows about schemas and beliefs" into a handful of numbers. If the core ignores the knobs, the learner has no effect.
- **How to test each side alone before the merge:**
  - *Core alone:* a "puppet" learner that sets the knobs from a script or a fixed sweep. Check whether each knob changes the core's behavior in the intended direction (open-loop). Also check that the core is stable at the ends of every knob's range.
  - *Learner alone:* a "puppet" core, a simple recurrent model or a scripted stream that reports error and surprise. Check the learner's outputs behave sensibly (e.g. the two uncertainty values respond differently to noise vs a regime switch).
  - *Contract test:* round-trip the knob/report struct between the C++ side and a reference implementation, checking sizes, ranges and clamping.

### Option B: "Memory and data plane" (episodes, schemas and training order cross)
**Idea:** the complementary-learning-systems design (1.5, 2.3). The learner owns an episodic store, a schema store and a scheduler. The core exposes a **write port** (anchor bank, replay buffer) and a **read port**.

| Crosses | Direction | Form | Timescale |
|---|---|---|---|
| Episode records (input snippet, core state summary, error, surprise) | core → learner | records appended to a buffer | per event |
| Priority/schedule for what to replay or train on next | learner → data loader | a ranked list or sampling weights | per batch / per consolidation pass |
| Schema retrieval (key → stored pattern) | learner → core | vectors or tokens inserted as context or anchors | on demand |
| Anchor write requests | learner → core | slot index + content + priority | per event |
| Consolidation batches | learner → core training loop | a mix of spaced and interleaved examples | offline phase |

- **Pros:** the clearest separation of timescales (online writing vs offline consolidation). It lets Track 2's spaced and interleaved scheduling act on real training data. The schemas stay readable. It matches Kumaran et al.'s "goal-dependent weighting of experience statistics".
- **Cons:** more data structures to define. Byte layouts for the CSR/Zig-style formats matter here. Consolidation still needs a training loop to turn schemas into weight changes (not specified in the PDFs). Retrieval inserts the learner's symbols into a neural core, which is the neural-to-symbolic grounding problem from study area 2.
- **How to test each side alone:**
  - *Core alone:* feed it scripted replay batches and anchor writes. Check it reads and writes correctly, and that bounded memory really stays bounded.
  - *Learner alone:* give it a recorded stream of fake episodes from a simulated core. Check scheduling behaviors it is supposed to have (due items come back, categories mix) and that it respects its own memory caps.
  - *Contract test:* serialize and deserialize episode records and schedules, and run them through both languages.

### Option C: "Slow learner writes into the fast core" (fast weights or a hypernetwork / controller)
**Idea:** the meta-learning design (1.6, 2.4, 2.5, 2.8). The learner outputs a **compact control signal** that edits the core's fast state or generates low-rank weight updates, like the Metacontroller, HyperNetworks or Titans.

| Crosses | Direction | Form | Timescale |
|---|---|---|---|
| Controller code or low-rank edit to fast state | learner → core | a vector or small matrix per chunk | per chunk |
| Core activations or state summary | core → learner | vector | per chunk |
| Learned "switch" signal: when to change controllers | learner internal, shown to core | number in a range | sparse |
| Training signal for the learner | outer loop | loss gradient or RL reward | slow |

- **Pros:** most expressive. The learner can steer the core in detail, as in the published controller and hypernetwork work. Learning can happen inside the core's state, as in Wang et al. and TTT.
- **Cons:** the hardest to build and test. It needs outer-loop training through the core, which is heavy and, for this core, complicated by its step-by-step state updates (see `build_plan.md`, Section 3). The Track 2 pieces (Bayesian hypotheses, ToM chains) would have to be turned into something differentiable or into learned controllers, which loses their readability.
- **How to test each side alone:**
  - *Core alone:* inject random or scripted low-rank edits and measure whether the core stays stable and responds as intended.
  - *Learner alone:* train it against a frozen simple core, such as a small recurrent model, on one synthetic task where the correct control is known.
  - *Contract test:* check shapes, dtype and in-place update safety (especially for fast state in CUDA).

### Possible staging (not a recommendation)
A and B use different channels (knobs vs data) and could coexist in one build. C could come later if A and B show a ceiling. Whether to stage that way is Damian's call (D-I1).

### Rules the two sides would have to share (the "same rules and constraints")
Options for what "same rules" can mean. Values are Damian's.
- One **clock**: what a "step", a "chunk" and an "episode" mean on both sides.
- One **signal dictionary**: names, units, valid ranges and what happens outside the range (clamp, reject, or log).
- One **memory-cap policy**: how each side bounds its stores (the PDFs already ask for caps on hypotheses, schemas and buffers).
- One **numeric policy**: which parts run in what precision, and how NaNs are handled.
- One **logging format** so both sides' diagnostics can be compared (the PDFs' telemetry list is a starting point).
- One **determinism policy**: seeds and reproducibility.
- A **versioned interface file** (a C/C++ header or schema) that both sides compile against, so mismatches fail early.

---

## 5. Which signals map where (summary table, suggestions only)

| Learner-side quantity (Track 2) | Core-side target (Track 1) | Biological analogue | AI analogue |
|---|---|---|---|
| Bayesian surprise (KL over hypotheses) | latch threshold or anchor salience | norepinephrine "unexpected uncertainty" | Titans surprise; EM-LLM event boundaries |
| Expected uncertainty | how much one event moves the state | acetylcholine | calibration / noise models |
| Prediction error (signed) | plasticity/learning-rate gain; third-factor stamp | dopamine | critic error; Backpropamine |
| Recall strain / schedule due-ness | replay priority | hippocampal replay weighting | prioritized replay; curricula |
| Counterfactual probe results | which anchors/schemas are load-bearing → keep vs prune | (no direct match found) | influence/ablation-style pruning (not verified here) |
| ToM belief state per agent | separate per-agent memory region or key | prefrontal modeling of other agents (loosely) | per-slot memories; gated low-rank memory banks, e.g. MEGa <https://arxiv.org/abs/2504.21239> |
| Write permission | latch flip, anchor write | basal ganglia gate | PBWM gating; MoE/MoD router |

The counterfactual-probe and ToM rows are the weakest. I found no established way of feeding those two into a recurrent core's gates. They are the part most likely to need Damian's own design.

---

## 6. What I could not verify or would not rely on
- I did not read the full text of every cited paper. Mapped behaviors come from abstracts or the text I quoted above. Anything beyond that is labelled as a suggestion.
- The "NeuSSM" paper is a single 2026 journal article. Its benchmark claims should be re-checked by running it, not repeated.
- Mouchon 2026 is a single-author independent preprint.
- The Sutton & Barto link returned an HTTP 500 on my check. The book is real, but verify the URL.
- I did not locate a published counterfactual-"do" mechanism that feeds a recurrent core's gates.
- The timescales in Sections 1 and 2 are qualitative (per event, per chunk, offline). I did not extract numeric time constants and none should be assumed.

---

## 7. Isolation-test principle (applies to every option)
Before any merge:
1. **Core-only tests** with a scripted or "puppet" learner.
2. **Learner-only tests** with a scripted or "puppet" core.
3. **Interface tests** that check both sides agree on structure, ranges and clock.
4. **Open-loop then closed-loop:** first drive the knobs from a script and watch effects, and only afterwards let the learner drive them.
5. **Ablation switch:** a way to turn the plug off completely so the core runs as a plain baseline. This also gives a no-learner comparison.

What counts as "works", how close counts as close enough, and how many runs are needed are Damian's decisions (Section 8).

---

## 8. Open decisions for Damian (options only)

**D-I1. Which option or mix to build first.** A (scalar knobs), B (data/memory plane), C (slow learner writes into the core), A + B, or something else.

**D-I2. What the learner is rewarded for.** Options: lower held-out loss, better long-distance recall, lower memory use, fewer wasted writes, a blend, or no reward at first (open-loop only).

**D-I3. Which surprise definition drives the core.** Hypothesis-KL (Itti & Baldi style), gradient-based (Titans style), prediction error in a learned space (Pathak style), or several.

**D-I4. How many separate signals cross, and which.** Everything in the Option A table, a subset, or a larger panel (Doya's four neuromodulators as a reference point).

**D-I5. How uncertainty is split and used.** One uncertainty number, or two ("usually noisy" vs "something changed").

**D-I6. The shared clock.** What a step, chunk, and episode are, and how often each signal updates.

**D-I7. Valid ranges, clamping and "out of range" behavior** for every signal. I have not proposed any values.

**D-I8. Memory caps and forgetting rules** for both sides' stores.

**D-I9. How consolidation turns schemas or episodes into core changes.** Options: replay into the weights, write to anchors only, edit fast state, or leave schemas outside the model.

**D-I10. How Track 2's symbolic structures (schemas, beliefs) are encoded for the core.** Fixed keys/IDs, learned embeddings, or text-like tokens.

**D-I11. How the counterfactual and Theory-of-Mind parts influence the core, if at all, in the first merge.**

**D-I12. The pass/fail rules, scoring and tolerances** for the core alone, learner alone, interface tests and merged system. Plus how many seeds and what counts as a real difference.

**D-I13. The interface file's form and who owns it.** For example a versioned C++ header with a matching reference implementation, and how versions are bumped.

---

## 9. Files
- This file: `plan/interface_research.md`
- Build plan: `plan/build_plan.md`
- Citation lookup scripts and logs: `verify/`
