// elmd/evals.hpp -- long-range evaluations that work on any LMModel (core, transformer, gated recurrence):
//   eval_recall    : accuracy and bits-per-byte on the ANSWER bytes of generated key=value recall episodes, by distance
//   eval_long_bpc  : bits-per-byte versus position inside long documents (fresh state at position 0)
// No thresholds or pass/fail rules. "Recall" is defined from per-byte loss (the model interface gives losses, not
// logits): an answer counts as recalled if EVERY answer byte was given probability above 1/2, which implies it is the
// arg-max. This is therefore a (slightly conservative) lower bound on arg-max accuracy.
#pragma once
#include <string>
#include <vector>

#include "elmd/lm.hpp"
#include "elmd/recall.hpp"

namespace elmd {

struct RecallBucket {
  int distance = 0;               // nominal
  double mean_distance = 0;       // measured mean of distance_actual
  int n = 0;
  double bpc = 0;                 // bits per answer byte
  double recall = 0;              // fraction of episodes with every answer byte at p > 1/2
  double mean_digit_p = 0;        // mean probability given to the correct answer byte
};
struct RecallEval {
  std::vector<RecallBucket> buckets;
  double chance_bpc = 0;          // log2(10): uniform guess over the digits
};
// Each bucket: n_per episodes, fresh state per episode, chunks of T tokens, state carried across chunks.
RecallEval eval_recall(LMModel& m, const RecallConfig& cfg, const std::string& pool, int n_per, int T, std::uint64_t seed);

struct PosBucket {
  int lo = 0, hi = 0;  // positions [lo, hi) within the document
  long long tokens = 0;
  double bpc = 0;
};
std::vector<PosBucket> eval_long_bpc(LMModel& m, const std::vector<std::vector<int>>& streams, int T,
                                     const std::vector<int>& edges);

}  // namespace elmd
