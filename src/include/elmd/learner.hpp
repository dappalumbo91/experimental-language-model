// elmd/learner.hpp -- Track 2 learner (science_of_learning.pdf) behind the ILearner plug.
//  * Bayesian belief shift over a bounded hypothesis set with a novel fallback (update_bayesian_surprise in
//    the PDF), counted as surprise ONLY when the core's prediction error is above its running baseline
//    (D-S1, decided 2026-12-09). The "above" margin is a config value (starting guess), not a rule.
//  * Spaced + interleaved practice scheduler using the PDF's retrievability / grade / difficulty / stability
//    equations and interleaving priority I_k. Every constant is a labelled starting guess.
//  * Schema store: anti-unified relational graphs per hypothesis, pruned by counterfactual do-probes
//    (remove an edge, see whether the schema still explains the episode), stored as CSRG0001.
//  * A second-order belief: the learner's estimate of what the core knows per category (from practice
//    results), used in scheduling. A general multi-hop belief tracker lives in elmd/tom.hpp.
#pragma once
#include <deque>
#include <map>
#include <vector>

#include "elmd/csr.hpp"
#include "elmd/interface.hpp"

namespace elmd {

struct LearnerParams {
  int streams = 16;
  int vocab = 256;
  int sep_token = 0x1E;
  // --- belief tracking (PDF defaults where the PDF gives one, otherwise STARTING GUESSES) ---
  int max_hyp = 16;                 // PDF max_hypotheses = 32; smaller here (guess) to bound memory
  double lik_temper = 0.05;         // guess: tempered likelihood exponent per chunk (power posterior)
  double prior_mix = 0.1;           // guess: prior_t = (1-mix) posterior_{t-1} + mix uniform
  double novelty_threshold = 0.35;  // PDF default
  double fit_floor = 1e-4;          // PDF default (applied to the per-byte geometric-mean likelihood)
  double smoothing = 1.0;           // guess: add-k smoothing toward the global bigram model
  // --- D-S1 error check margin (OPEN decision; starting guess) ---
  double error_z_threshold = 1.0;
  // --- knob mapping from gated surprise (starting guesses) ---
  double surprise_cap = 1.0, lr_gain_per_surprise = 0.5, thr_offset_per_surprise = 0.1, sal_boost_per_surprise = 0.2;
  // --- scheduler (PDF equations; C and R_target are the PDF's examples, the rest are guesses) ---
  double C = 0.5, R_target = 0.9, D0 = 5, alpha_d = 0.5, gamma_d = 0.05, alpha_s = 0.2, beta_s = 0.2, kappa_s = 1.0;
  double m_hard = 0.6, m_good = 1.0, m_easy = 1.3, lambda_f = 0.5, beta_f = 0.3, zeta = 0.5, kappa_f = 0.5;
  double S_init = 64, S_min = 4;     // in chunk ticks (guess)
  double strain_hi = 0.65, strain_lo = 0.25;  // PDF grade cut-offs (chat-invented)
  double fail_margin = 0.0;          // guess: fail if practice loss rises above the previous one by this fraction
  double lambda_err = 0.5, lambda_int = 0.5, lambda_comp = 0.25;
  int max_episodes = 512, max_episode_tokens = 4096;
  // --- schemas (PDF anti-unification default min_support_ratio = 1.0) ---
  int schema_support = 3, schema_topk = 2, schema_min_count = 2;
  double probe_eps = 0.0;  // keep an edge if removing it lowers the schema log-likelihood by more than this
};

struct LearnerStats {
  long long chunks = 0, gate_valid = 0, gate_passed = 0, error_passed = 0, spawned = 0, episodes_seen = 0,
            practice_items = 0, schemas = 0, schema_edges_before_probe = 0, schema_edges_after_probe = 0;
  long long grades[5] = {0, 0, 0, 0, 0};
  double belief_shift_sum = 0, gated_sum = 0;
  int n_hyp = 0, n_episodes = 0;
};

class Learner : public ILearner {
 public:
  explicit Learner(const LearnerParams& p);
  std::uint32_t interface_version() const noexcept override { return elmd::interface_version(); }
  Status configure(const LearnerConfig& cfg) override;
  Status set_mode(PlugMode mode) override;
  Status observe_report(const ReportFrame& report) override;
  Status observe_chunk(const TokenChunk& chunk) override;
  Status observe_episode(const EpisodeRecordView& record) override;
  Status compute_knobs(const ClockStamp& now, KnobFrame* out) override;
  Status collect_anchor_writes(AnchorWriteItem* out, std::uint32_t capacity, std::uint32_t* n_out) override;
  Status next_practice_batch(const ClockStamp& now, std::uint32_t max_items, ScheduleItem* items_out,
                             PracticeBatchHeader* header_out) override;
  Status observe_practice_results(const PracticeResult* results, std::uint32_t n) override;
  Status consolidate(const ClockStamp& now) override;
  Status get_schema(std::uint64_t schema_id, SchemaRecordView* out) override;
  Status reset() override;
  Status get_episode(std::uint64_t episode_id, EpisodeRecordView* out) override;

  const LearnerStats& stats() const { return st_; }
  const LearnerParams& params() const { return p_; }
  // exposed for unit tests
  double retrievability(double dt, double S) const;
  int grade(double loss, double last_loss, double ref_loss) const;
  void update_memory(double& D, double& S, int g, double R) const;
  static double schema_loglik(const std::vector<std::vector<int>>& succ, const std::vector<int>& tokens);

 private:
  struct Hyp {
    std::vector<float> cnt, row;
    double mass = 0;
    int id = 0;
  };
  struct Item {
    std::vector<std::int32_t> tokens;
    EpisodeRecordHeader hdr{};
    int category = -1;
    double S = 0, D = 0, ref_loss = -1, last_loss = -1;
    long long last_tick = 0;
    int reviews = 0, lapses = 0;
  };
  struct Schema {
    SchemaRecordHeader hdr{};
    std::vector<unsigned char> blob;
  };
  double logp(const Hyp* h, int a, int b) const;  // h == nullptr -> global fallback
  int categorize(const std::vector<std::int32_t>& toks) const;

  LearnerParams p_;
  PlugMode mode_ = PlugMode::Off;
  LearnerStats st_;
  Hyp global_;
  std::vector<Hyp> hyps_;
  int next_hyp_id_ = 0;
  std::vector<std::vector<double>> post_;  // per stream, over [hyps..., fallback]
  std::vector<int> last_tok_;
  double pending_shift_ = 0;
  bool pending_valid_ = false;
  SurpriseEval last_eval_{};
  std::map<std::uint64_t, Item> store_;
  std::map<std::uint64_t, std::uint64_t> item_to_episode_;
  std::uint64_t next_item_id_ = 1, next_batch_id_ = 1;
  long long now_tick_ = 0;
  std::map<int, double> competence_;  // category -> EMA of the core's practice loss (learner's model of the core)
  std::map<std::uint64_t, Schema> schemas_;
  std::uint64_t knob_seq_ = 0;
};

}  // namespace elmd
