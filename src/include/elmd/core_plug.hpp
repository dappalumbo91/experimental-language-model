// elmd/core_plug.hpp -- the core (CoreModel) behind the ICore plug: applies knobs, trains per chunk with
// truncated BPTT + AdamW, reports per chunk, emits episode records at story boundaries, runs practice batches.
#pragma once
#include <deque>
#include <memory>
#include <vector>

#include "elmd/core_model.hpp"
#include "elmd/interface.hpp"

namespace elmd {

struct CorePlugParams {
  int sep_token = 0x1E;            // story separator byte (episode boundary)
  double clip = 1.0;               // global grad-norm clip (guess, same for every model)
  double baseline_alpha = 0.05;    // EMA rate of the core's error baseline (starting guess)
  int baseline_warmup = 20;        // chunks before error_check_valid = 1 (starting guess)
  int max_episode_tokens = 4096;
};

class CorePlug : public ICore {
 public:
  CorePlug(CoreModel& m, const CorePlugParams& p);
  std::uint32_t interface_version() const noexcept override { return elmd::interface_version(); }
  Status configure(const CoreConfig& cfg) override;
  Status set_mode(PlugMode mode) override;
  Status set_chunk_tokens(std::uint32_t n) override;
  Status begin_episode(std::uint64_t episode_id, const ClockStamp& now) override;
  Status apply_knobs(const KnobFrame& knobs) override;
  Status process_chunk(const TokenChunk& chunk, ReportFrame* report) override;
  // Batched streams finish stories at different times: end_episode() drains one finished episode record per
  // call and returns NotFound when none is waiting. The view stays valid until the next call.
  Status end_episode(EpisodeRecordView* record) override;
  Status snapshot_anchors(std::uint32_t layer, AnchorSnapshotView* out) override;
  Status submit_anchor_write(const AnchorWriteItem& item) override;  // Unsupported for now (D-S7), counted
  Status train_on(const PracticeBatchView& batch, IEpisodeStore& store, PracticeResult* results_out,
                  std::uint32_t results_capacity, std::uint32_t* n_results) override;
  Status reset() override;

  void set_lr(double lr) { lr_ = lr; }
  nn::AdamW& optimizer() { return opt_; }
  ModelState& main_state() { return *main_; }
  long long replay_tokens() const { return replay_tokens_; }
  long long anchor_writes_total() const { return anchor_writes_total_; }
  long long tokens_seen() const { return tokens_seen_; }
  double last_lr_gain() const { return lr_gain_; }
  // anchor gate counters (training chunks; practice replays use a scratch state and are not counted)
  long long gate_candidates_ = 0, gate_budget_dropped_ = 0, gate_novelty_rejected_ = 0, gate_replace_skipped_ = 0,
            gate_evictions_ = 0, surprise_chunks_ = 0, oow_entries_ = 0;
  // later use of anchors once outside the window (training chunks): attention mass, and the first-order loss
  // reduction -d(sum of token losses)/d(omega) (only measured on training chunks, where a backward pass runs)
  double oow_mass_ = 0, oow_benefit_nats_ = 0, credit_applied_ = 0;

 private:
  struct Episode {
    EpisodeRecordHeader hdr{};
    std::vector<std::int32_t> tokens;
  };
  CoreModel& m_;
  CorePlugParams p_;
  CoreConfig cfg_{};
  PlugMode mode_ = PlugMode::Off;
  std::uint32_t chunk_tokens_ = kDefaultChunkTokens;
  nn::AdamW opt_;
  std::unique_ptr<ModelState> main_;
  double lr_ = 1e-3, lr_gain_ = 1.0;
  bool learn_enable_ = true;
  double ema_ = 0, var_ = 0;
  long long nchunks_ = 0, replay_tokens_ = 0, anchor_writes_total_ = 0, tokens_seen_ = 0;
  std::uint32_t report_seq_ = 0, rejected_ = 0;
  std::vector<std::vector<std::int32_t>> ep_tok_;
  std::vector<double> ep_loss_, ep_max_;
  std::uint64_t next_episode_id_ = 1;
  std::deque<Episode> finished_;
  Episode held_;
  std::vector<float> per_tok_;
  // snapshot buffers
  AnchorSnapshotHeader snap_hdr_{};
  std::vector<float> snap_k_, snap_v_, snap_sal_;
  std::vector<std::uint32_t> snap_age_;
};

}  // namespace elmd
