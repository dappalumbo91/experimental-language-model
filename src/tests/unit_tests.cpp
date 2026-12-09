// unit_tests.cpp -- per-component checks. Two kinds of output:
//   CHECK(...)  exact structural facts that must hold by construction (round trips, identities, wiring)
//   OBS ...     measured observations about behaviour, printed only. No pass/fail tolerance is set on them.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "elmd/core_model.hpp"
#include "elmd/core_plug.hpp"
#include "elmd/csr.hpp"
#include "elmd/learner.hpp"
#include "elmd/tom.hpp"

using namespace elmd;
static int g_fail = 0;
#define CHECK(c)                                                    \
  do {                                                              \
    if (!(c)) {                                                     \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c);      \
      ++g_fail;                                                     \
    }                                                               \
  } while (0)

static void test_csr() {
  RelGraph g;
  g.node_id = {"sally", "basket", "box", "marble"};
  g.node_kind = {"agent", "loc", "loc", "obj"};
  g.rel_name = {"believes_in", "in"};
  g.edges = {{3, 1, 2}, {0, 0, 1}, {3, 1, 1}};
  const auto blob = csr_export(g);
  CsrGraph p;
  CHECK(csr_parse(blob.data(), blob.size(), &p));
  const CsrGraphView v = p.view();
  CHECK(v.num_nodes == 4 && v.num_edges == 3 && v.num_rels == 2);
  CHECK(csr_has_edge(v, 0, 0, 1));
  CHECK(csr_has_edge(v, 3, 1, 2));
  CHECK(csr_has_edge(v, 3, 1, 1));
  CHECK(!csr_has_edge(v, 1, 0, 0));
  CHECK(p.node_id[3] == "marble" && p.rel_name[1] == "in");
  CHECK(csr_export(g) == blob);  // deterministic
  auto bad = blob;
  bad.resize(bad.size() / 2);
  CsrGraph q;
  CHECK(!csr_parse(bad.data(), bad.size(), &q));
  std::printf("csr: %zu-byte CSRG0001 blob round-trips\n", blob.size());
}

static void test_sally_anne() {
  NestedBeliefTracker t(3);
  const int sally = t.add_agent(), anne = t.add_agent(), marble = t.add_object();
  const int basket = 1, box = 2;
  t.move(marble, basket);
  t.set_present(sally, false);
  t.move(marble, box);
  t.set_present(sally, true);
  CHECK(t.world(marble) == box);
  CHECK(t.belief({sally}, marble) == basket);          // first order: Sally thinks basket
  CHECK(t.belief({anne}, marble) == box);
  CHECK(t.belief({anne, sally}, marble) == basket);    // second order: Anne knows Sally thinks basket
  CHECK(t.belief({sally, anne}, marble) == basket);    // Sally thinks Anne thinks basket (she missed the move)
  std::printf("sally-anne: world=box sally=basket anne=box anne->sally=basket\n");
}

static void test_fsrs() {
  LearnerParams p;
  Learner L(p);
  for (double S : {4.0, 64.0, 1000.0}) CHECK(std::fabs(L.retrievability(S, S) - p.R_target) < 1e-12);  // identity
  CHECK(L.retrievability(0, 64) == 1.0);
  CHECK(L.retrievability(10, 64) > L.retrievability(100, 64));
  CHECK(L.grade(1.0, -1, -1) == 3);           // first test: no reference yet
  CHECK(L.grade(1.2, 1.0, 2.0) == 1);         // worse than last time -> fail
  CHECK(L.grade(0.9, 1.0, 1.0) == 2);         // 90% of reference loss left -> hard
  CHECK(L.grade(0.5, 1.0, 1.0) == 3);         // good
  CHECK(L.grade(0.1, 1.0, 1.0) == 4);         // easy
  double D = p.D0, S = 64;
  L.update_memory(D, S, 3, 0.9);
  const double S_good = S;
  double D2 = p.D0, S2 = 64;
  L.update_memory(D2, S2, 1, 0.9);
  std::printf("OBS fsrs: S after Good = %.2f, after Fail = %.2f (from 64); D after Good %.2f, after Fail %.2f\n", S_good,
              S2, D, D2);
}

// Learner wiring: surprise gate (belief shift AND error above baseline), knobs, practice batch interleaving,
// consolidation (schema + do-probe), all through the public ILearner interface.
static void test_learner() {
  LearnerParams p;
  p.streams = 1;
  Learner L(p);
  LearnerConfig lc{1, 2, uint32_t(PlugMode::ClosedLoop), 64, 16, 64, 0};
  CHECK(L.configure(lc) == Status::Ok);
  L.set_mode(PlugMode::ClosedLoop);
  const std::string A = "the cat sat on the mat. the cat sat on the mat. the cat sat on the mat. the cat sat",
                    Bt = "1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3";
  auto chunk_of = [](const std::string& s, std::vector<int32_t>& buf, uint32_t tick) {
    buf.assign(s.begin(), s.begin() + 64);
    TokenChunk c{};
    c.stamp = ClockStamp{uint64_t(tick) * 64, tick, 0, 0, 0};
    c.tokens = buf.data();
    c.n_tokens = 64;
    return c;
  };
  std::vector<int32_t> buf;
  uint32_t tick = 0;
  auto feed = [&](const std::string& s, float z, bool valid) {
    TokenChunk c = chunk_of(s, buf, tick);
    CHECK(L.observe_chunk(c) == Status::Ok);
    ReportFrame r{};
    r.error_check_valid = valid ? 1 : 0;
    r.error_excess_z = z;
    CHECK(L.observe_report(r) == Status::Ok);
    KnobFrame k{};
    L.compute_knobs(ClockStamp{uint64_t(tick) * 64, tick, 0, 0, 0}, &k);
    ++tick;
    return k;
  };
  for (int i = 0; i < 5; ++i) feed(A, 0.f, true);
  KnobFrame k_switch_low = feed(Bt, 0.0f, true);   // content shift, error NOT above baseline
  for (int i = 0; i < 5; ++i) feed(A, 0.f, true);
  KnobFrame k_switch_high = feed(Bt, 3.0f, true);  // content shift AND error above baseline
  KnobFrame k_same_high = feed(Bt, 3.0f, true);    // error high, little new content shift
  CHECK(k_switch_low.lr_gain == 1.0f);             // AND gate: no error excess -> neutral
  std::printf("OBS gate: lr_gain shift+low_err=%.3f shift+high_err=%.3f repeat+high_err=%.3f; gate_passed=%lld/%lld\n",
              k_switch_low.lr_gain, k_switch_high.lr_gain, k_same_high.lr_gain, L.stats().gate_passed, L.stats().chunks);
  // episodes of two kinds, alternating; then ask for practice far in the future so everything is due
  std::vector<int32_t> ep;
  std::vector<EpisodeRecordHeader> hs(8);
  for (int i = 0; i < 8; ++i) {
    const std::string& s = (i % 2) ? Bt : A;
    ep.assign(s.begin(), s.end());
    hs[i] = EpisodeRecordHeader{};
    hs[i].episode_id = uint64_t(100 + i);
    hs[i].n_tokens = uint32_t(ep.size());
    hs[i].nll_mean = 1.0f;
    EpisodeRecordView v{&hs[i], ep.data(), nullptr};
    CHECK(L.observe_episode(v) == Status::Ok);
  }
  ScheduleItem items[8];
  PracticeBatchHeader hdr{};
  const ClockStamp far{1000000, 100000, 0, 0, 0};
  CHECK(L.next_practice_batch(far, 8, items, &hdr) == Status::Ok);
  int same_adjacent = 0;
  std::printf("OBS practice batch categories:");
  for (uint32_t i = 0; i < hdr.n_items; ++i) {
    std::printf(" %u", items[i].category_id);
    if (i && items[i].category_id == items[i - 1].category_id) ++same_adjacent;
  }
  std::printf("  (n=%u, same-category neighbours=%d)\n", hdr.n_items, same_adjacent);
  // consolidation: schema per category from >= 3 episodes, pruned by do-probes
  CHECK(L.consolidate(far) == Status::Ok);
  const LearnerStats& s = L.stats();
  std::printf("OBS consolidation: schemas=%lld edges before do-probe=%lld after=%lld\n", s.schemas,
              s.schema_edges_before_probe, s.schema_edges_after_probe);
  CHECK(s.schema_edges_after_probe <= s.schema_edges_before_probe);
  int found = 0;
  for (uint64_t id = 0; id < 64 && !found; ++id) {
    SchemaRecordView v{};
    if (L.get_schema(id, &v) != Status::Ok) continue;
    CsrGraph g;
    CHECK(csr_parse(v.csr_blob, v.header->csr_blob_bytes, &g));
    std::printf("OBS schema %llu: %u nodes %u edges, support %u\n", (unsigned long long)id, g.view().num_nodes,
                g.view().num_edges, v.header->support);
    found = 1;
  }
  if (!found) std::printf("OBS no schema retrievable by id 0..63\n");
}

// Off-switch equivalence (C4): the core driven through the plug in PlugMode::Off must train exactly like the
// bare core with the same optimizer steps.
static void test_off_equivalence() {
  CoreHyper h;
  h.D = 32; h.H = 2; h.Dh = 16; h.M = 8; h.W = 16; h.A = 4; h.L = 2; h.F = 64;
  CoreModel a(h, 5), b(h, 5);
  CorePlug plug(a, CorePlugParams{});
  CoreConfig cc{5, 2, 16, uint32_t(PlugMode::Off), 2};
  CHECK(plug.configure(cc) == Status::Ok);
  LearnerParams lp;
  lp.streams = 2;
  Learner learner(lp);
  LearnerConfig lc{5, 2, uint32_t(PlugMode::Off), 16, 4, 16, 0};
  learner.configure(lc);
  nn::AdamW opt;
  auto sb = b.new_state(2);
  std::vector<int32_t> tok(32), tgt(32);
  std::vector<int> ti(32), gi(32);
  for (int c = 0; c < 4; ++c) {
    for (int i = 0; i < 32; ++i) {
      tok[i] = (i * 7 + c * 13) % 97 + 30;
      tgt[i] = (i * 7 + c * 13 + 7) % 97 + 30;
      ti[i] = tok[i];
      gi[i] = tgt[i];
    }
    plug.set_lr(1e-3);
    TokenChunk ch{};
    ch.stamp = ClockStamp{uint64_t(c) * 32, uint32_t(c), 0, 0, 0};
    ch.tokens = tok.data();
    ch.targets = tgt.data();
    ch.n_tokens = 32;
    ReportFrame rep{};
    CHECK(drive_chunk(plug, learner, PlugMode::Off, ch, candidate_ranges(), RangePolicy::Clamp, 2, uint32_t(c + 1), &rep,
                      nullptr) == Status::Ok);
    b.params().zero_grad();
    b.run(ti.data(), gi.data(), 2, 16, *sb, true, nullptr);
    const double gn = b.params().grad_norm();
    if (gn > 1.0) b.params().scale_grad(1.0 / gn);
    opt.step(b.params(), 1e-3);
  }
  double md = 0;
  for (std::size_t i = 0; i < a.params().list.size(); ++i)
    for (std::size_t j = 0; j < a.params().list[i]->w.size(); ++j)
      md = std::max(md, std::fabs(double(a.params().list[i]->w[j]) - double(b.params().list[i]->w[j])));
  std::printf("OBS off-equivalence: max |param difference| after 4 chunks = %.3g (0 = bitwise identical)\n", md);
}

static void test_core_state_constant() {
  CoreHyper h;
  CoreModel m(h, 3);
  auto st = m.new_state(2);
  const double b0 = st->bytes();
  std::vector<int> tok(128), tgt(128);
  for (int i = 0; i < 128; ++i) { tok[i] = 'a' + i % 26; tgt[i] = 'a' + (i + 1) % 26; }
  double bmax = b0;
  long long writes = 0;
  for (int c = 0; c < 6; ++c) {
    m.run(tok.data(), tgt.data(), 2, 64, *st, false, nullptr);
    bmax = std::max(bmax, st->bytes());
    for (int l = 0; l < h.L; ++l) writes += m.last_stats[l].writes;
  }
  CHECK(bmax == b0);  // bounded state: does not grow with context
  std::printf("OBS core state: %.0f bytes for 2 streams before and after 768 tokens; anchor writes seen: %lld\n", b0,
              writes);
}

int main() {
  test_csr();
  test_sally_anne();
  test_fsrs();
  test_learner();
  test_off_equivalence();
  test_core_state_constant();
  std::printf(g_fail ? "%d structural check(s) FAILED\n" : "all structural checks passed (%d failures)\n", g_fail);
  return g_fail ? 1 : 0;
}
