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
#include "elmd/baselines.hpp"
#include "elmd/csr.hpp"
#include "elmd/data.hpp"
#include "elmd/evals.hpp"
#include "elmd/recall.hpp"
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

// ---- anchor gate v1 ----
struct GateRun {
  long long writes = 0, cands = 0, dropped = 0, novelty = 0, rskip = 0, evict = 0;
};
static GateRun gate_run(const CoreHyper& h, bool surprise, int chunks) {
  CoreModel m(h, 9);
  m.knobs.surprise = surprise;
  const int B = 2, T = 64;
  auto st = m.new_state(B);
  std::vector<int> tok(B * T), tgt(B * T);
  GateRun g;
  for (int c = 0; c < chunks; ++c) {
    for (int i = 0; i < B * T; ++i) {
      tok[i] = 'a' + (i * 7 + c * 3) % 26;
      tgt[i] = 'a' + (i * 7 + c * 3 + 1) % 26;
    }
    m.run(tok.data(), tgt.data(), B, T, *st, false, nullptr);
    for (int l = 0; l < h.L; ++l) {
      const CoreLayerStats& s = m.last_stats[l];
      g.writes += s.writes; g.cands += s.candidates; g.dropped += s.budget_dropped; g.novelty += s.novelty_rejected;
      g.rskip += s.replace_skipped; g.evict += s.evictions;
    }
  }
  return g;
}

static void test_gate_v1() {
  CoreHyper base;
  base.salience_thresh = 0.2;  // fire often so the limits matter
  const long long slots = 2LL * base.H * base.L;  // B * H * L (per chunk)
  // default settings = original gate: every candidate is written
  GateRun g0 = gate_run(base, false, 1);
  CHECK(g0.writes == g0.cands && g0.dropped == 0 && g0.novelty == 0);
  // budget: at most K writes per head per chunk
  CoreHyper hb = base;
  hb.budget_K = 2;
  GateRun gb = gate_run(hb, false, 3);
  CHECK(gb.writes <= 3 * slots * 2);
  CHECK(gb.writes + gb.dropped == gb.cands);
  // surprise override: up to K + M per head per chunk, only when the surprise flag is set
  CoreHyper hs = hb;
  hs.surprise_M = 3;
  GateRun gs_off = gate_run(hs, false, 3), gs_on = gate_run(hs, true, 3);
  CHECK(gs_off.writes <= 3 * slots * 2);
  CHECK(gs_on.writes <= 3 * slots * 5);
  CHECK(gs_on.writes >= gs_off.writes);
  // surprise-only gate (K = 0): no writes unless surprise fired
  CoreHyper hz = base;
  hz.budget_K = 0;
  hz.surprise_M = 3;
  GateRun gz_off = gate_run(hz, false, 2), gz_on = gate_run(hz, true, 2);
  CHECK(gz_off.writes == 0);
  CHECK(gz_on.writes > 0 && gz_on.writes <= 2 * slots * 3);
  // novelty: threshold -1 treats every key as a duplicate of any stored anchor -> at most one write per head ever
  CoreHyper hn = base;
  hn.novelty_cos = -1.0;
  GateRun gn = gate_run(hn, false, 2);
  CHECK(gn.writes <= slots);
  CHECK(gn.novelty > 0);
  CoreHyper hn2 = base;
  hn2.novelty_cos = 0.9;
  GateRun gn2 = gate_run(hn2, false, 2);
  // replacement policy 1: with 16 slots full, weaker candidates are skipped instead of evicting
  CoreHyper hr = base;
  hr.replace_policy = 1;
  GateRun gr = gate_run(hr, false, 4), gr0 = gate_run(base, false, 4);
  CHECK(gr.writes + gr.rskip == gr.cands);
  std::printf("OBS gate v1 (2 streams x 64 tokens, thr 0.2): original writes/cands=%lld/%lld per chunk; budget K=2: %lld "
              "writes, %lld dropped over 3 chunks; K=2+M=3 surprise off/on: %lld/%lld; surprise-only off/on: %lld/%lld; "
              "novelty 0.9: %lld writes, %lld rejected (2 chunks); replace policy 0 vs 1 over 4 chunks: evictions %lld vs "
              "%lld, skipped %lld\n",
              g0.writes, g0.cands, gb.writes, gb.dropped, gs_off.writes, gs_on.writes, gz_off.writes, gz_on.writes,
              gn2.writes, gn2.novelty, gr0.evict, gr.evict, gr.rskip);
  // plug wiring: the surprise flag reaches the core only in ClosedLoop
  CoreModel m(hs, 1);
  CorePlug plug(m, CorePlugParams{});
  CoreConfig cc{1, std::uint32_t(hs.L), 64, std::uint32_t(PlugMode::ClosedLoop), 2};
  plug.configure(cc);
  plug.set_mode(PlugMode::ClosedLoop);
  KnobFrame k = neutral_knobs(ClockStamp{0, 0, 0, 0, 0}, 1);
  k.mode = std::uint32_t(PlugMode::ClosedLoop);
  k.surprise_flags = kSurpriseGatePassed;
  plug.apply_knobs(k);
  CHECK(m.knobs.surprise);
  k.surprise_flags = 0;
  plug.apply_knobs(k);
  CHECK(!m.knobs.surprise);
  plug.set_mode(PlugMode::Off);
  k.surprise_flags = kSurpriseGatePassed;
  plug.apply_knobs(k);
  CHECK(!m.knobs.surprise);
}

// gate v2: delayed credit reaches the salience weights only through out-of-window uses, within the horizon
static void test_gate_v2() {
  auto credit_run = [](int signal, int horizon, double* oow_mass, long long* oow_n) {
    CoreHyper h;
    h.salience_thresh = 0.2;
    h.gate_learned = true;
    h.write_cost = 0.0;
    h.gate_signal = signal;
    h.credit_horizon_chunks = horizon;
    CoreModel m(h, 4);
    const int B = 2, T = 64;
    auto st = m.new_state(B);
    std::vector<int> tok(B * T), tgt(B * T);
    double applied = 0;
    *oow_mass = 0;
    *oow_n = 0;
    for (int c = 0; c < 4; ++c) {
      for (int i = 0; i < B * T; ++i) {
        tok[i] = 'a' + (i * 5 + c) % 26;
        tgt[i] = 'a' + (i * 5 + c + 1) % 26;
      }
      m.params().zero_grad();
      m.run(tok.data(), tgt.data(), B, T, *st, true, nullptr);
      for (int l = 0; l < h.L; ++l) {
        applied += m.last_stats[l].credit_applied;
        *oow_mass += m.last_stats[l].oow_mass;
        *oow_n += m.last_stats[l].oow_entries;
      }
    }
    return applied;
  };
  double m1, m0, mz;
  long long n1, n0, nz;
  const double a1 = credit_run(1, 16, &m1, &n1), a0 = credit_run(0, 16, &m0, &n0), az = credit_run(1, 0, &mz, &nz);
  CHECK(n1 > 0);         // anchors are used after they leave the window
  CHECK(a1 > 0);         // ... and that use sends credit back
  CHECK(a0 == 0);        // signal 0 (v1) never applies delayed credit
  CHECK(az == 0);        // horizon 0: no credit
  std::printf("OBS gate v2 (2 streams, 4 chunks): out-of-window anchor uses=%lld, attention mass=%.2f, |credit| applied=%.3g\n",
              n1, m1, a1);
}

// ---- long-range recall generator, evals, mixed data ----
static void test_recall_and_mix() {
  RecallConfig rc;
  const std::string no_pool;
  // determinism: same seed -> identical episode; different seed -> different
  const RecallEpisode a1 = make_recall_episode(rc, no_pool, 256, 5), a2 = make_recall_episode(rc, no_pool, 256, 5),
                      a3 = make_recall_episode(rc, no_pool, 256, 6);
  CHECK(a1.bytes == a2.bytes && a1.answer == a2.answer && a1.queried == a2.queried);
  CHECK(a1.bytes != a3.bytes);
  // structure + answer-token masking
  int bad_structure = 0, bad_mask = 0, bad_digits = 0, bad_dist = 0;
  long long dist_sum = 0;
  for (int d : rc.distances)
    for (std::uint64_t sd = 0; sd < 20; ++sd) {
      const RecallEpisode e = make_recall_episode(rc, no_pool, d, sd);
      int n_ans = 0, n_digits = 0;
      for (std::size_t i = 0; i < e.bytes.size(); ++i) {
        n_ans += e.answer[i];
        n_digits += (e.bytes[i] >= '0' && e.bytes[i] <= '9') ? 1 : 0;
      }
      if (n_ans != rc.digits || e.answer_start + rc.digits != int(e.bytes.size())) ++bad_structure;
      if (n_digits != (rc.n_facts + 1) * rc.digits) ++bad_digits;  // digits only in fact values and the answer
      std::vector<int> tok, tgt;
      recall_lm_view(e, &tok, &tgt);
      int valid = 0;
      for (std::size_t i = 0; i < tgt.size(); ++i)
        if (tgt[i] >= 0) {
          ++valid;
          if (!e.answer[i + 1] || tgt[i] != e.bytes[i + 1]) ++bad_mask;
        }
      if (valid != rc.digits || tgt.back() != -1) ++bad_mask;
      if (e.distance_actual < d || e.distance_actual > d + 10 * rc.n_facts) ++bad_dist;
      dist_sum += e.distance_actual;
      // the queried value really appears earlier, right after its key
      std::string key, val;
      for (int i = e.answer_start - 1 - rc.key_len; i < e.answer_start - 1; ++i) key.push_back(char(e.bytes[i]));
      for (int i = 0; i < rc.digits; ++i) val.push_back(char(e.bytes[e.answer_start + i]));
      std::string text;
      for (int x : e.bytes) text.push_back(char(x));
      if (text.find(key + "=" + val + " ") == std::string::npos) ++bad_structure;
    }
  CHECK(bad_structure == 0);
  CHECK(bad_mask == 0);
  CHECK(bad_digits == 0);
  CHECK(bad_dist == 0);
  // evals on a tiny untrained model: structure only (values are observations)
  GruHyper gh;
  gh.D = 16; gh.L = 1; gh.F = 24;
  GruModel gm(gh, 3);
  RecallConfig small = rc;
  small.distances = {32, 200};
  const RecallEval r1 = eval_recall(gm, small, no_pool, 6, 64, 11), r2 = eval_recall(gm, small, no_pool, 6, 64, 11);
  CHECK(r1.buckets.size() == 2 && r1.buckets[0].n == 6);
  CHECK(r1.buckets[0].bpc == r2.buckets[0].bpc && r1.buckets[1].bpc == r2.buckets[1].bpc);  // deterministic
  CHECK(std::isfinite(r1.buckets[0].bpc) && r1.buckets[0].bpc > 0);
  std::vector<std::vector<int>> streams(3, std::vector<int>(300));
  for (auto& st : streams)
    for (std::size_t i = 0; i < st.size(); ++i) st[i] = 'a' + int(i * 7 % 26);
  const auto pb = eval_long_bpc(gm, streams, 64, {0, 64, 256, 4096});
  long long tot = 0;
  for (auto& b : pb) tot += b.tokens;
  CHECK(pb.size() == 3 && tot == 3 * 299);  // every predicted position counted exactly once
  std::printf("OBS recall generator: example episode: \"%.70s...\" | answer=%d%d%d%d distance=%d | untrained GRU bpc on answer bytes %.2f (chance %.2f), long-bpc buckets %zu\n",
              [&] { static std::string t; t.clear(); for (int x : a1.bytes) t.push_back(char(x)); return t.c_str(); }(),
              a1.bytes[a1.answer_start] - '0', a1.bytes[a1.answer_start + 1] - '0', a1.bytes[a1.answer_start + 2] - '0',
              a1.bytes[a1.answer_start + 3] - '0', a1.distance_actual, r1.buckets[0].bpc, r1.chance_bpc, pb.size());
  // mixed streams
  std::vector<std::string> stories;
  for (int i = 0; i < 40; ++i) stories.push_back("story number " + std::to_string(i) + " is about a small fox and a river.");
  Books none;
  MixConfig only;
  StoryStreams ss(stories, 2);
  MixedStreams ms0(stories, none, rc, no_pool, only, 2, 9);
  std::vector<int> t1, g1, t2, g2;
  bool same = true;
  for (int c = 0; c < 6; ++c) {
    ss.next(16, t1, g1);
    ms0.next(16, t2, g2);
    same = same && t1 == t2 && g1 == g2;
  }
  CHECK(same);  // stories-only mix == the old StoryStreams, byte for byte
  MixConfig mx;
  mx.share_stories = 0.6; mx.share_recall = 0.4;
  RecallConfig r64 = rc;
  r64.distances = {32, 128};
  MixedStreams ma(stories, none, r64, no_pool, mx, 2, 9), mb(stories, none, r64, no_pool, mx, 2, 9);
  bool det = true;
  for (int c = 0; c < 40; ++c) {
    ma.next(64, t1, g1);
    mb.next(64, t2, g2);
    det = det && t1 == t2 && g1 == g2;
  }
  CHECK(det);
  CHECK(ma.docs_recall() > 0 && ma.docs_stories() > 0 && ma.docs_books() == 0);
  const double tot_t = double(ma.tokens_stories() + ma.tokens_recall());
  std::printf("OBS mix: requested token share stories 0.60 / recall 0.40; produced %.2f / %.2f (%lld story docs, %lld recall docs)\n",
              double(ma.tokens_stories()) / tot_t, double(ma.tokens_recall()) / tot_t, ma.docs_stories(), ma.docs_recall());
  CHECK(load_books("/nonexistent-dir-for-test", {}).train.empty());
}

int main() {
  test_csr();
  test_sally_anne();
  test_fsrs();
  test_learner();
  test_off_equivalence();
  test_core_state_constant();
  test_gate_v1();
  test_gate_v2();
  test_recall_and_mix();
  std::printf(g_fail ? "%d structural check(s) FAILED\n" : "all structural checks passed (%d failures)\n", g_fail);
  return g_fail ? 1 : 0;
}
