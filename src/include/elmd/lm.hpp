// elmd/lm.hpp -- common interface for every language model in this codebase (core, transformer, gated
// recurrence), so the trainer measures all of them the same way (same tokenizer, data and metrics).
#pragma once
#include <memory>

#include "elmd/nn.hpp"

namespace elmd {

struct ModelState {
  virtual ~ModelState() = default;
  virtual double bytes() const = 0;  // bytes actually allocated for this state object
  virtual std::unique_ptr<ModelState> clone() const = 0;
};

class LMModel {
 public:
  virtual ~LMModel() = default;
  virtual const char* kind() const = 0;
  virtual nn::ParamSet& params() = 0;
  virtual std::unique_ptr<ModelState> new_state(int B) const = 0;
  // tokens/targets are [B][T] (row = b*T + t). Targets < 0 are ignored. If backward, gradients are
  // ACCUMULATED into params().g for loss = mean over valid targets. Returns the summed loss (nats).
  virtual double run(const int* tokens, const int* targets, int B, int T, ModelState& st, bool backward,
                     float* per_tok_loss) = 0;
  // Analytic estimates (documented in BUILD.md / metrics): forward FLOPs per token, per-stream inference
  // state bytes (fp32) at a given context length, and state values written per token.
  virtual double flops_per_token_fwd() const = 0;
  virtual double state_bytes_at(long long context_len) const = 0;
  virtual double state_writes_per_token() const = 0;
};

}  // namespace elmd
