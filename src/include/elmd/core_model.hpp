// elmd/core_model.hpp -- Track 1 "main brain" (compute_bloat.pdf): dual-timescale oscillatory state, bistable
// latch, refractory-gated salience, bounded sliding window + salience anchor slots, gated MLP, output head.
// Hand-written forward/backward; trained with truncated BPTT over chunks (Williams & Peng 1990,
// doi:10.1162/neco.1990.2.4.490) and a surrogate gradient for the salience "fired" step (SuperSpike,
// doi:10.1162/neco_a_01086). Every departure from the paper is listed in DEVIATIONS.md.
#pragma once
#include <vector>

#include "elmd/interface.hpp"
#include "elmd/lm.hpp"

namespace elmd {

struct CoreHyper {
  int V = 256, D = 128, H = 4, Dh = 32, M = 32 /*oscillator modes per head*/, W = 64, A = 16, L = 2, F = 384;
  // Paper defaults (chat-invented in compute_bloat.pdf, no published source):
  double dt_latch = 0.08, well_a = 0.8, leak_m = 0.03, salience_thresh = 0.45, refrac_decay = 0.12,
         refrac_gain = 0.35;
  // Values the paper names but does not give; STARTING GUESSES:
  double refrac_max = 1.0, min_mlp_gate = 0.5, wave_scale = 1.0, latch_scale = 1.0;
  // Training choices (starting guesses): surrogate slope, oscillator init ranges (LRU-style, arXiv:2303.06349)
  double surrogate_beta = 10.0;
  bool use_surrogate = true;  // false = exact almost-everywhere gradient (used by the gradient check)
  double gamma_rmin = 0.9, gamma_rmax = 0.999, phase_max = 3.14159265358979;

  // ---- Anchor write gate (gate v1, 2026-12-09). Defaults reproduce the original gate exactly. ----
  // All numbers are STARTING GUESSES chosen by the code author, not decisions. See DEVIATIONS.md D17-D21.
  bool gate_learned = false;      // straight-through write gradient (Bengio et al. 2013, arXiv:1308.3432)
  double write_cost = 0.0;        // loss cost per anchor write, per token (only used when gate_learned)
  int budget_K = -1;              // hard cap of anchor writes per head per chunk (top-K by salience); -1 = no cap
  int surprise_M = 0;             // extra writes per head allowed in a chunk where the learner's gated surprise fired
  double novelty_cos = 2.0;       // skip a write whose key has cosine similarity > this with a stored anchor; > 1 = off
  int replace_policy = 0;         // 0 = original: always evict lowest stored salience (oldest on ties)
                                  // 1 = age-decayed: evict lowest salience * 0.5^(age/halflife), and only if the
                                  //     candidate's salience is higher than that; otherwise skip the write
  double replace_halflife = 1024; // tokens, for replace_policy 1
  // ---- Gate v2 (2026-12-09): where the learned gate's training signal comes from (only if gate_learned) ----
  // 0 = v1: straight-through gradient from use INSIDE the chunk the anchor was written in (still inside the window)
  // 1 = v2: delayed credit. Each anchor keeps a write-time eligibility (the inputs of its salience pre-activation and
  //     the surrogate slope). Whenever it is attended while OUTSIDE the sliding window, d(loss)/d(omega) of that
  //     use is sent back through the eligibility to the salience parameters (truncated BPTT along the write path only).
  int gate_signal = 0;
  int credit_horizon_chunks = 16;  // credit only uses within this many chunks of the write (starting guess)
};

struct CoreRuntimeKnobs {  // what the knob bus maps to inside the core (neutral = no effect)
  double thr_offset[kMaxLayers];
  double sal_boost[kMaxLayers];
  double refr_scale[kMaxLayers];
  double decay_scale[kMaxLayers];
  bool write_enable = true;
  bool surprise = false;  // learner's gated surprise fired for this chunk (enables surprise_M extra writes)
  CoreRuntimeKnobs() {
    for (std::uint32_t i = 0; i < kMaxLayers; ++i) {
      thr_offset[i] = 0;
      sal_boost[i] = 0;
      refr_scale[i] = 1;
      decay_scale[i] = 1;
    }
  }
};

struct CoreLayerState {
  std::vector<nn::real> zr, zi;            // [B][H*M]
  std::vector<nn::real> m;                 // [B][D]
  std::vector<nn::real> r;                 // [B][H]
  std::vector<nn::real> win_k, win_v;      // [B][H][W][Dh]
  std::vector<long long> win_pos;          // [B][W] global position of the token in the slot, -1 = empty
  std::vector<nn::real> anc_k, anc_v;      // [B][H][A][Dh]
  std::vector<nn::real> anc_sal;           // [B][H][A]
  std::vector<long long> anc_time;         // [B][H][A]
  std::vector<unsigned char> anc_valid;    // [B][H][A]
  // training-only write eligibility (gate_signal 1); not part of the inference state and not counted in bytes()
  std::vector<nn::real> anc_z;             // [B][H][A][D]  d(salience pre-activation)/d(salience weights) at write
  std::vector<nn::real> anc_g;             // [B][H][A]     surrogate slope d(write)/d(pre-activation) at write
};

struct CoreState : ModelState {
  int B = 0;
  std::vector<CoreLayerState> layers;
  std::vector<long long> tglob;  // [B] tokens consumed per stream
  double bytes() const override;
  std::unique_ptr<ModelState> clone() const override { return std::make_unique<CoreState>(*this); }
};

struct CoreLayerStats {
  double latch_sat = 0, flips = 0, refrac_mean = 0, fire_frac = 0, anchor_fill = 0, clamp_frac = 0;
  long long writes = 0, evictions = 0;
  long long candidates = 0, budget_dropped = 0, novelty_rejected = 0, replace_skipped = 0;
  double domega_sum = 0;  // sum of straight-through write gradients (for the gate gradient check)
  // later use of anchors once OUTSIDE the window (diagnostic, all gate settings)
  double oow_mass = 0;          // attention probability mass given to out-of-window anchors (forward)
  long long oow_entries = 0;    // (query, out-of-window anchor) pairs
  double oow_domega_sum = 0;    // sum of d(mean loss)/d(omega) over those uses (backward only)
  double credit_applied = 0;    // sum |delayed credit| sent to the salience weights (gate_signal 1)
};

class CoreModel : public LMModel {
 public:
  CoreModel(const CoreHyper& h, std::uint64_t seed);
  ~CoreModel() override;
  const char* kind() const override { return "elmd_core"; }
  nn::ParamSet& params() override { return ps_; }
  std::unique_ptr<ModelState> new_state(int B) const override;
  double run(const int* tokens, const int* targets, int B, int T, ModelState& st, bool backward,
             float* per_tok_loss) override;
  double flops_per_token_fwd() const override;
  double state_bytes_at(long long context_len) const override;
  double state_writes_per_token() const override;

  const CoreHyper& hyper() const { return h_; }
  // test accessors: column of the salience pre-activation for head h in the fused input projection, and the
  // salience value computed in the last run() for layer l, row (b*T + t), head h
  int salience_col(int h) const { return oS_ + h; }
  int fused_width() const { return Nin_; }
  double debug_salience(int l, std::size_t row, int h) const;
  CoreRuntimeKnobs knobs;                 // set by the plug before each chunk
  std::vector<CoreLayerStats> last_stats;  // filled by run()
  // Test hook: multiplies the value of every anchor written in the current chunk (forward). 1 = normal.
  // d(loss)/d(this) equals the sum of the straight-through write gradients (checked by elmd_gradcheck).
  double debug_write_scale = 1.0;
  // Test hook: multiplies the value of every anchor attended while outside the window. d(loss)/d(this) equals
  // the sum of d(loss)/d(omega) over those uses (the delayed credit before the eligibility is applied).
  double debug_bank_scale = 1.0;

 private:
  struct LayerP {
    nn::Param *g1, *Win, *bin, *Wwo, *Wlw, *Wo, *Wlo, *g2, *W1, *b1, *W2, *b2;
  };
  struct Cache;
  void layer_fwd(int l, Cache& c, CoreLayerState& s, const std::vector<long long>& tg0, int B, int T);
  void layer_bwd(int l, Cache& c, const CoreLayerState& s0, int B, int T, nn::real* dY, nn::real* dX);

  CoreHyper h_;
  nn::ParamSet ps_;
  nn::Param *emb_, *gf_, *Wout_, *bout_;
  std::vector<LayerP> lp_;
  int HM_, E_, Nin_, oU_, oG_, oP_, oPsi_, oLd_, oS_, oQ_, oK_, oV_;
  std::vector<double> slope_;
  std::vector<std::unique_ptr<Cache>> caches_;
};

}  // namespace elmd
