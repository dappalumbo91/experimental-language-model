// puppet_contract_test.cpp -- tiny wiring/contract test for elmd/interface.hpp.
// STATUS: compiled and run on the box with g++ 14.2.0 (-std=c++20 -Wall -Wextra) on 2026-12-09: no warnings, "all contract checks passed". Not yet built with MSVC on Damian's PC.
//   g++ -std=c++20 -Wall -Wextra -I src/include src/tests/puppet_contract_test.cpp -o puppet_contract_test
// It uses a FAKE core and a SCRIPTED learner, so it tests plumbing only (structure, ranges, clock, off-switch,
// CSR lookup, anchor-write delivery). It says nothing about whether the real core or learner behave well.
// It contains no pass/fail thresholds about model behavior; those are Damian's decisions.
#include <cstdio>
#include <cstdint>
#include <limits>

#include "elmd/interface.hpp"

using namespace elmd;

static int g_failures = 0;
#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);              \
      ++g_failures;                                                            \
    }                                                                          \
  } while (0)

// ---- fake core: records what it was given, returns a fixed-shape report ------------------------------
class StubCore : public ICore {
 public:
  std::uint32_t interface_version() const noexcept override { return elmd::interface_version(); }
  Status configure(const CoreConfig& cfg) override { n_layers_ = cfg.n_layers; return Status::Ok; }
  Status set_mode(PlugMode) override { return Status::Ok; }
  Status set_chunk_tokens(std::uint32_t n) override {
    chunk_tokens = effective_chunk_tokens(n);
    return Status::Ok;
  }
  Status begin_episode(std::uint64_t, const ClockStamp&) override { return Status::Ok; }
  Status apply_knobs(const KnobFrame& k) override { last_knobs = k; ++knob_calls; return Status::Ok; }
  Status process_chunk(const TokenChunk& chunk, ReportFrame* r) override {
    *r = ReportFrame{};
    r->header = make_header(MsgType::Report, static_cast<std::uint32_t>(sizeof(ReportFrame) - sizeof(ElmdHeader)),
                            report_seq++, chunk.stamp);
    r->n_layers = n_layers_;
    r->n_tokens = chunk.n_tokens;
    return Status::Ok;
  }
  Status end_episode(EpisodeRecordView*) override { return Status::Unsupported; }
  Status snapshot_anchors(std::uint32_t, AnchorSnapshotView*) override { return Status::Unsupported; }
  Status submit_anchor_write(const AnchorWriteItem&) override { ++anchor_writes_received; return Status::Ok; }
  Status train_on(const PracticeBatchView&, IEpisodeStore&, PracticeResult*, std::uint32_t, std::uint32_t* n) override {
    if (n) *n = 0;
    return Status::Unsupported;
  }
  Status reset() override { return Status::Ok; }

  KnobFrame last_knobs{};
  std::uint32_t knob_calls = 0;
  std::uint32_t anchor_writes_received = 0;
  std::uint32_t report_seq = 0;
  std::uint32_t n_layers_ = 4;
  std::uint32_t chunk_tokens = kDefaultChunkTokens;
};

// ---- scripted learner: ignores reports, plays back a fixed script of lr_gain values -----------------------
class ScriptedLearner : public ILearner {
 public:
  std::uint32_t interface_version() const noexcept override { return elmd::interface_version(); }
  Status configure(const LearnerConfig&) override { return Status::Ok; }
  Status set_mode(PlugMode) override { return Status::Ok; }
  Status observe_report(const ReportFrame&) override { ++reports_seen; return Status::Ok; }
  Status observe_episode(const EpisodeRecordView&) override { return Status::Ok; }
  Status compute_knobs(const ClockStamp& now, KnobFrame* out) override {
    ++compute_calls;
    *out = neutral_knobs(now, compute_calls);
    out->lr_gain = script[(compute_calls - 1) % 3];
    out->effective_chunk = stale ? (now.chunk_tick == 0 ? 0 : now.chunk_tick - 1) : now.chunk_tick;
    if (stale && now.chunk_tick == 0) out->effective_chunk = 0;  // nothing earlier to point at
    return Status::Ok;
  }
  Status collect_anchor_writes(AnchorWriteItem* out, std::uint32_t capacity, std::uint32_t* n_out) override {
    *n_out = 0;
    if (queue_one_write && capacity > 0) {
      out[0] = AnchorWriteItem{};
      out[0].req.request_id = 1;
      out[0].req.layer = kAllLayers;
      out[0].req.slot = kAutoSlot;
      *n_out = 1;
    }
    return Status::Ok;
  }
  Status next_practice_batch(const ClockStamp&, std::uint32_t, ScheduleItem*, PracticeBatchHeader* h) override {
    *h = PracticeBatchHeader{};
    return Status::Ok;
  }
  Status observe_practice_results(const PracticeResult*, std::uint32_t) override { return Status::Ok; }
  Status consolidate(const ClockStamp&) override { return Status::Ok; }
  Status get_schema(std::uint64_t, SchemaRecordView*) override { return Status::NotFound; }
  Status reset() override { return Status::Ok; }
  Status get_episode(std::uint64_t, EpisodeRecordView*) override { return Status::NotFound; }

  float script[3] = {0.5f, 1.0f, 2.0f};
  std::uint32_t compute_calls = 0;
  std::uint32_t reports_seen = 0;
  bool stale = false;
  bool queue_one_write = false;
};

static ClockStamp stamp_at(std::uint64_t token, std::uint32_t chunk) {
  ClockStamp s{};
  s.token_tick = token;
  s.chunk_tick = chunk;
  return s;
}

static void test_header() {
  const ClockStamp now = stamp_at(0, 0);
  ElmdHeader h = make_header(MsgType::Knob, 100, 1, now);
  CHECK(check_header(h, MsgType::Knob, 100) == Status::Ok);
  CHECK(check_header(h, MsgType::Report, 100) == Status::Unsupported);
  CHECK(check_header(h, MsgType::Knob, 101) == Status::BadSize);
  h.magic ^= 1u;
  CHECK(check_header(h, MsgType::Knob, 100) == Status::BadMagic);
  h.magic = kMagic;
  h.version_major = static_cast<std::uint16_t>(kVersionMajor + 1);
  CHECK(check_header(h, MsgType::Knob, 100) == Status::BadVersion);
  CHECK(is_little_endian());
}

static void test_ranges() {
  const RangeSpec spec = candidate_ranges();
  const ClockStamp now = stamp_at(0, 0);
  KnobFrame k = neutral_knobs(now);
  std::uint32_t bad = 99;
  CHECK(validate_knobs(k, spec, RangePolicy::Reject, 4, &bad) == Status::Ok);
  CHECK(bad == 0);

  k.lr_gain = spec.lr_gain.hi + 1.0f;
  KnobFrame k2 = k;
  CHECK(validate_knobs(k, spec, RangePolicy::Reject, 4) == Status::OutOfRange);
  CHECK(validate_knobs(k2, spec, RangePolicy::Clamp, 4) == Status::Ok);
  CHECK(k2.lr_gain == spec.lr_gain.hi);

  KnobFrame k3 = neutral_knobs(now);
  k3.layer[1].refractory_scale = std::numeric_limits<float>::quiet_NaN();
  CHECK(validate_knobs(k3, spec, RangePolicy::Clamp, 4) == Status::NonFinite);
  // a NaN in a layer that is not in use (index >= n_layers) is not examined
  KnobFrame k4 = neutral_knobs(now);
  k4.layer[10].refractory_scale = std::numeric_limits<float>::quiet_NaN();
  CHECK(validate_knobs(k4, spec, RangePolicy::Reject, 4) == Status::Ok);
}

static void test_off_switch() {
  StubCore core;
  ScriptedLearner learner;
  CoreConfig cc{};
  cc.n_layers = 4;
  core.configure(cc);
  ReportFrame rep{};
  KnobFrame used{};
  const RangeSpec spec = candidate_ranges();
  TokenChunk chunk{};
  chunk.stamp = stamp_at(0, 0);
  chunk.n_tokens = 16;
  CHECK(drive_chunk(core, learner, PlugMode::Off, chunk, spec, RangePolicy::Reject, 4, 1, &rep, &used) == Status::Ok);
  CHECK(learner.compute_calls == 0);  // Off: the learner is not even asked for knobs
  CHECK(used.lr_gain == 1.0f);
  CHECK(used.third_factor == 0.0f);
  CHECK(used.exploration_temp == 1.0f);
  CHECK(used.layer[0].latch_write_thr_offset == 0.0f && used.layer[0].refractory_scale == 1.0f);
  CHECK(used.mode == static_cast<std::uint32_t>(PlugMode::Off));
  CHECK(core.last_knobs.lr_gain == 1.0f);
}

static void test_clock_and_closed_loop() {
  StubCore core;
  ScriptedLearner learner;
  learner.queue_one_write = true;
  CoreConfig cc{};
  cc.n_layers = 4;
  core.configure(cc);
  const RangeSpec spec = candidate_ranges();
  ReportFrame rep{};
  KnobFrame used{};
  std::uint32_t prev_chunk = 0;
  for (std::uint32_t c = 0; c < 3; ++c) {
    TokenChunk chunk{};
    chunk.stamp = stamp_at(static_cast<std::uint64_t>(c) * 16u, c);
    chunk.n_tokens = 16;
    CHECK(drive_chunk(core, learner, PlugMode::ClosedLoop, chunk, spec, RangePolicy::Reject, 4, c + 1, &rep, &used) ==
          Status::Ok);
    CHECK(rep.header.stamp.chunk_tick == c);
    if (c > 0) CHECK(rep.header.stamp.chunk_tick == prev_chunk + 1);
    CHECK(check_header(rep.header, MsgType::Report, static_cast<std::uint32_t>(sizeof(ReportFrame) - sizeof(ElmdHeader))) ==
          Status::Ok);
    prev_chunk = rep.header.stamp.chunk_tick;
  }
  CHECK(learner.compute_calls == 3);
  CHECK(learner.reports_seen == 3);
  CHECK(core.anchor_writes_received == 3);
  CHECK(used.lr_gain == 2.0f);  // third scripted value

  // stale knobs (effective_chunk earlier than the chunk being processed) must be rejected
  ScriptedLearner stale_learner;
  stale_learner.stale = true;
  TokenChunk later{};
  later.stamp = stamp_at(100, 5);
  later.n_tokens = 16;
  CHECK(drive_chunk(core, stale_learner, PlugMode::OpenLoop, later, spec, RangePolicy::Reject, 4, 9, &rep, &used) ==
        Status::ClockViolation);
}

static void test_csr_lookup() {
  // 3 nodes, edges: 0 -[rel 0]-> 1, 1 -[rel 0]-> 2
  const std::uint32_t row_ptr[4] = {0, 1, 2, 2};
  const std::int32_t col_idx[2] = {1, 2};
  const std::int32_t rel[2] = {0, 0};
  CsrGraphView v{};
  v.num_nodes = 3;
  v.num_edges = 2;
  v.num_rels = 1;
  v.row_ptr = row_ptr;
  v.col_idx = col_idx;
  v.edge_rel_id = rel;
  CHECK(csr_has_edge(v, 0, 0, 1));
  CHECK(csr_has_edge(v, 1, 0, 2));
  CHECK(!csr_has_edge(v, 0, 0, 2));
  CHECK(!csr_has_edge(v, 2, 0, 0));
  CHECK(!csr_has_edge(v, 7, 0, 0));   // out-of-range node
  CHECK(!csr_has_edge(v, 0, 1, 1));   // wrong relation id
}

static void test_surprise_and_gate() {
  // D-S1 (DECIDED 2026-12-09): counted only if BOTH the belief shift is valid AND the error check passed.
  SurpriseEval e = evaluate_surprise(0.7f, true, true, true);
  CHECK(e.gated == 0.7f && (e.flags & kSurpriseGatePassed) != 0);
  e = evaluate_surprise(0.7f, true, true, false);          // error not above baseline: not counted
  CHECK(e.gated == 0.0f && (e.flags & kSurpriseGatePassed) == 0 && e.belief_shift_kl == 0.7f);
  e = evaluate_surprise(0.7f, true, false, true);          // error check unavailable: not counted
  CHECK(e.gated == 0.0f && (e.flags & kSurpriseErrorValid) == 0);
  e = evaluate_surprise(0.7f, false, true, true);          // belief shift unavailable: not counted
  CHECK(e.gated == 0.0f && (e.flags & kSurpriseBeliefValid) == 0);
  e = evaluate_surprise(std::numeric_limits<float>::quiet_NaN(), true, true, true);
  CHECK(e.gated == 0.0f && (e.flags & kSurpriseGatePassed) == 0);

  ClockStamp now = stamp_at(0, 0);
  KnobFrame k = neutral_knobs(now);
  set_surprise(k, evaluate_surprise(0.7f, true, true, true));
  CHECK(k.belief_shift_kl == 0.7f && k.surprise_gated == 0.7f && (k.surprise_flags & kSurpriseGatePassed) != 0);
}

static void test_chunk_size_default() {
  // D-S3 (DECIDED 2026-12-09): adjustable chunk size, default 64 tokens; 0 means "use default".
  CHECK(kDefaultChunkTokens == 64);
  CHECK(effective_chunk_tokens(0) == 64);
  CHECK(effective_chunk_tokens(16) == 16);
  StubCore core;
  CHECK(core.chunk_tokens == 64);
  CHECK(core.set_chunk_tokens(128) == Status::Ok && core.chunk_tokens == 128);
  CHECK(core.set_chunk_tokens(0) == Status::Ok && core.chunk_tokens == 64);
  CoreConfig cc{};  // zero-initialised: chunk_tokens 0 means default
  CHECK(effective_chunk_tokens(cc.chunk_tokens) == 64);
}

int main() {
  test_header();
  test_ranges();
  test_off_switch();
  test_clock_and_closed_loop();
  test_csr_lookup();
  test_surprise_and_gate();
  test_chunk_size_default();
  if (g_failures == 0) std::printf("all contract checks passed\n");
  else std::printf("%d check(s) failed\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
