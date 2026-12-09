// elmd/baselines.hpp -- comparison models in the same codebase, same tokenizer/data/metrics as the core.
//  * TransformerModel: dense pre-norm causal transformer (Vaswani et al. 2017) with ALiBi position bias
//    (arXiv:2108.12409) and a detached memory of the previous `mem` tokens' keys/values per layer, i.e.
//    Transformer-XL-style segment recurrence (arXiv:1901.02860). With mem = W it sees the same recent window
//    the core's sliding window sees.
//  * GruModel: plain gated linear recurrence "minGRU" (Feng et al. 2024, arXiv:2410.01201) in a pre-norm
//    residual block with the same MLP as the others.
#pragma once
#include <vector>

#include "elmd/lm.hpp"

namespace elmd {

struct TransformerHyper {
  int V = 256, D = 128, H = 4, L = 3, F = 512, mem = 64;
};

struct TransformerState : ModelState {
  int B = 0;
  std::vector<std::vector<nn::real>> memK, memV;  // per layer [B][H][mem][Dh]
  std::vector<int> nmem;                           // [B] valid memory entries (same for all layers)
  std::vector<long long> tglob;
  double bytes() const override;
  std::unique_ptr<ModelState> clone() const override { return std::make_unique<TransformerState>(*this); }
};

class TransformerModel : public LMModel {
 public:
  TransformerModel(const TransformerHyper& h, std::uint64_t seed);
  const char* kind() const override { return "transformer"; }
  nn::ParamSet& params() override { return ps_; }
  std::unique_ptr<ModelState> new_state(int B) const override;
  double run(const int* tokens, const int* targets, int B, int T, ModelState& st, bool backward,
             float* per_tok_loss) override;
  double flops_per_token_fwd() const override;
  double state_bytes_at(long long context_len) const override;
  double state_writes_per_token() const override;
  double full_attention_kv_bytes_at(long long context_len) const;  // what an unbounded KV cache would need

 private:
  struct LayerP {
    nn::Param *g1, *Wqkv, *Wo, *g2, *W1, *b1, *W2, *b2;
  };
  struct Cache {
    std::vector<nn::real> X, N1, inv1, QKV, attn, probs, hmid, N2, inv2, Hpre, Hact, MO, Y, mK, mV;
    std::vector<int> nm;
  };
  TransformerHyper h_;
  nn::ParamSet ps_;
  nn::Param *emb_, *gf_, *Wout_, *bout_;
  std::vector<LayerP> lp_;
  std::vector<Cache> c_;
  std::vector<double> slope_;
  std::vector<nn::real> Nf_, invf_, logits_, dlogits_;
};

struct GruHyper {
  int V = 256, D = 128, L = 3, F = 512;
};

struct GruState : ModelState {
  int B = 0;
  std::vector<std::vector<nn::real>> h;  // per layer [B][D]
  double bytes() const override;
  std::unique_ptr<ModelState> clone() const override { return std::make_unique<GruState>(*this); }
};

class GruModel : public LMModel {
 public:
  GruModel(const GruHyper& h, std::uint64_t seed);
  const char* kind() const override { return "gated_recurrence"; }
  nn::ParamSet& params() override { return ps_; }
  std::unique_ptr<ModelState> new_state(int B) const override;
  double run(const int* tokens, const int* targets, int B, int T, ModelState& st, bool backward,
             float* per_tok_loss) override;
  double flops_per_token_fwd() const override;
  double state_bytes_at(long long context_len) const override;
  double state_writes_per_token() const override;

 private:
  struct LayerP {
    nn::Param *g1, *Wg, *bg, *Wo, *g2, *W1, *b1, *W2, *b2;
  };
  struct Cache {
    std::vector<nn::real> X, N1, inv1, G, z, hs, h0, hmid, N2, inv2, Hpre, Hact, MO, Y;
  };
  GruHyper h_;
  nn::ParamSet ps_;
  nn::Param *emb_, *gf_, *Wout_, *bout_;
  std::vector<LayerP> lp_;
  std::vector<Cache> c_;
  std::vector<nn::real> Nf_, invf_, logits_, dlogits_;
};

}  // namespace elmd
