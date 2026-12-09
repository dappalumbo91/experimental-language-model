// elmd_train -- tiny end-to-end CPU training on TinyStories-valid.txt for one model:
//   core          : the Track 1 core through the plug in PlugMode::Off (learner watches, outputs unused)
//   core_learner  : the core + Track 2 learner in PlugMode::ClosedLoop (knobs + spaced/interleaved practice)
//   transformer   : same-size dense transformer baseline
//   gru           : same-size plain gated-recurrence (minGRU-style) baseline
// Every model gets the same data, byte tokenizer, budget of processed tokens (practice replay counts),
// optimizer, LR schedule and the same measurements. Writes JSON lines to <out>/<model>.jsonl.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "elmd/baselines.hpp"
#include "elmd/core_model.hpp"
#include "elmd/core_plug.hpp"
#include "elmd/data.hpp"
#include "elmd/evals.hpp"
#include "elmd/learner.hpp"

using namespace elmd;
using clk = std::chrono::steady_clock;
static double secs(clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); }

struct Args {
  std::string model = "core", data = "data/TinyStories-valid.txt", out = "runs";
  long long budget = 1500000;
  int B = 16, T = 64, evals = 10, val_stories = 200, final_val_stories = 1000, control = 64, gru_F = 576;
  int practice_every = 8, practice_max = 16, consolidate_every = 200, warmup = 100;
  double lr = 2e-3, lr_floor = 0.1;
  unsigned long long seed = 1;
  int threads = 0;
  // anchor gate v1 (starting guesses; see DEVIATIONS.md): old | learned | budget | surprise | hybrid
  std::string gate = "old";
  int K = 4, M = 4;
  double write_cost = 0.01, novelty = 0.9;
  // long-range data and evals (gate v3 / big run). Defaults keep the old behaviour: stories only, no extra evals.
  std::string mix = "stories=1";              // token shares, e.g. stories=0.7,recall=0.2,books=0.1 (starting guess)
  std::string books_dir = "data/pg19", book_eval_ids = "22424,2544,24553";
  std::string recall_dists = "32,128,256,1024,4096";
  int recall_n = 32, long_len = 16384, ext_evals = 0;  // ext_evals: 0 none, 1 final only, 2 midpoint + final
  int signal = 0, horizon = 16;  // gate v2: learned-gate training signal (0 = in-chunk STE, 1 = delayed credit)
};

// bits per byte over contiguous eval streams, state carried across chunks
static double eval_streams(LMModel& m, const std::vector<std::vector<int>>& streams, int T, double* tok_per_s) {
  const int B = int(streams.size());
  const std::size_t L = streams[0].size();
  auto st = m.new_state(B);
  std::vector<int> tok(std::size_t(B) * T), tgt(std::size_t(B) * T);
  double loss = 0;
  long long n = 0;
  const auto t0 = clk::now();
  for (std::size_t p = 0; p + 1 < L; p += std::size_t(T)) {
    for (int b = 0; b < B; ++b)
      for (int t = 0; t < T; ++t) {
        const std::size_t i = p + std::size_t(t);
        tok[std::size_t(b) * T + t] = i < L ? streams[b][i] : 0;
        tgt[std::size_t(b) * T + t] = i + 1 < L ? streams[b][i + 1] : -1;
        if (i + 1 < L) ++n;
      }
    loss += m.run(tok.data(), tgt.data(), B, T, *st, false, nullptr);
  }
  if (tok_per_s) *tok_per_s = double(B) * double(L) / secs(t0);
  return loss / double(n) / std::log(2.0);
}

// retention probe: first `len` bytes of each story, fresh state per story (all stories in one batch)
static double eval_openings(LMModel& m, const std::vector<std::string>& stories, int T, int len) {
  const int B = int(stories.size());
  auto st = m.new_state(B);
  std::vector<int> tok(std::size_t(B) * T), tgt(std::size_t(B) * T);
  double loss = 0;
  long long n = 0;
  for (int p = 0; p < len; p += T) {
    for (int b = 0; b < B; ++b)
      for (int t = 0; t < T; ++t) {
        const std::string& s = stories[b];
        const int i = p + t;
        tok[std::size_t(b) * T + t] = i < int(s.size()) ? (unsigned char)s[i] : 0;
        int y = -1;
        if (i + 1 < int(s.size()) && i + 1 < len) y = (unsigned char)s[i + 1];
        tgt[std::size_t(b) * T + t] = y;
        if (y >= 0) ++n;
      }
    loss += m.run(tok.data(), tgt.data(), B, T, *st, false, nullptr);
  }
  return loss / double(n) / std::log(2.0);
}

static std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  std::string cur;
  for (char ch : s) {
    if (ch == ',') { out.push_back(cur); cur.clear(); }
    else cur.push_back(ch);
  }
  if (!cur.empty()) out.push_back(cur);
  return out;
}

int main(int argc, char** argv) {
  const auto t_proc = clk::now();
  Args a;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--model") a.model = v;
    else if (k == "--data") a.data = v;
    else if (k == "--out") a.out = v;
    else if (k == "--budget") a.budget = std::stoll(v);
    else if (k == "--B") a.B = std::stoi(v);
    else if (k == "--T") a.T = std::stoi(v);
    else if (k == "--evals") a.evals = std::stoi(v);
    else if (k == "--val_stories") a.val_stories = std::stoi(v);
    else if (k == "--final_val_stories") a.final_val_stories = std::stoi(v);
    else if (k == "--lr") a.lr = std::stod(v);
    else if (k == "--seed") a.seed = std::stoull(v);
    else if (k == "--threads") a.threads = std::stoi(v);
    else if (k == "--gru_F") a.gru_F = std::stoi(v);
    else if (k == "--practice_every") a.practice_every = std::stoi(v);
    else if (k == "--gate") a.gate = v;
    else if (k == "--K") a.K = std::stoi(v);
    else if (k == "--M") a.M = std::stoi(v);
    else if (k == "--write_cost") a.write_cost = std::stod(v);
    else if (k == "--novelty") a.novelty = std::stod(v);
    else if (k == "--mix") a.mix = v;
    else if (k == "--books_dir") a.books_dir = v;
    else if (k == "--book_eval_ids") a.book_eval_ids = v;
    else if (k == "--recall_dists") a.recall_dists = v;
    else if (k == "--recall_n") a.recall_n = std::stoi(v);
    else if (k == "--long_len") a.long_len = std::stoi(v);
    else if (k == "--ext_evals") a.ext_evals = std::stoi(v);
    else if (k == "--signal") a.signal = std::stoi(v);
    else if (k == "--horizon") a.horizon = std::stoi(v);
    else { std::fprintf(stderr, "unknown arg %s\n", k.c_str()); return 2; }
  }
#ifdef _OPENMP
  if (a.threads > 0) omp_set_num_threads(a.threads);
#endif
  Corpus c = load_tinystories(a.data, 1234, a.final_val_stories, a.control);
  std::vector<std::string> val_small(c.val.begin(), c.val.begin() + a.val_stories);
  const auto val_streams = make_eval_streams(val_small, 16);
  const auto val_final = make_eval_streams(c.val, 16);
  std::vector<std::string> probe(c.train.begin(), c.train.begin() + 2 * a.B);  // first 2 stories of each stream
  const int probe_len = 256;

  // ---- long-range data: mix, books, recall ----
  MixConfig mixc;
  mixc.share_stories = 0;
  for (auto& kv : split_csv(a.mix)) {
    const auto eq = kv.find('=');
    if (eq == std::string::npos) { std::fprintf(stderr, "bad --mix entry %s\n", kv.c_str()); return 2; }
    const std::string name = kv.substr(0, eq);
    const double w = std::stod(kv.substr(eq + 1));
    if (name == "stories") mixc.share_stories = w;
    else if (name == "recall") mixc.share_recall = w;
    else if (name == "books") mixc.share_books = w;
    else { std::fprintf(stderr, "unknown mix source %s\n", name.c_str()); return 2; }
  }
  RecallConfig rcfg;
  rcfg.distances.clear();
  for (auto& d : split_csv(a.recall_dists)) rcfg.distances.push_back(std::stoi(d));
  Books books = load_books(a.books_dir, split_csv(a.book_eval_ids));
  if ((mixc.share_books > 0 || a.ext_evals > 0) && books.train.empty())
    std::fprintf(stderr, "warning: no books in %s (run scripts/get_data.sh); book source / book eval skipped\n",
                 a.books_dir.c_str());
  std::string pool_train, pool_eval;
  for (std::size_t i = 0; i < std::min<std::size_t>(300, c.train.size()); ++i) pool_train += c.train[i] + " ";
  for (auto& st : c.control) pool_eval += st + " ";
  const auto long_streams = book_eval_streams(books, a.long_len, 4);
  const std::vector<int> pos_edges = {0, 64, 256, 1024, 4096, 16384};

  const bool is_core = a.model == "core" || a.model == "core_learner";
  const PlugMode mode = a.model == "core_learner" ? PlugMode::ClosedLoop : PlugMode::Off;
  std::unique_ptr<LMModel> model;
  CoreModel* core = nullptr;
  if (is_core) {
    CoreHyper ch;
    if (a.gate != "old") {  // the repairs (novelty check, age-decayed replacement) apply to every new gate variant
      ch.novelty_cos = a.novelty;
      ch.replace_policy = 1;
      const bool learned = a.gate == "learned" || a.gate == "hybrid";
      ch.gate_learned = learned;
      ch.write_cost = learned ? a.write_cost : 0.0;
      ch.gate_signal = learned ? a.signal : 0;
      ch.credit_horizon_chunks = a.horizon;
      if (a.gate == "budget") ch.budget_K = a.K;
      if (a.gate == "surprise") { ch.budget_K = 0; ch.surprise_M = a.M; }
      if (a.gate == "hybrid") { ch.budget_K = a.K; ch.surprise_M = a.M; }
      if (a.gate != "learned" && a.gate != "budget" && a.gate != "surprise" && a.gate != "hybrid") {
        std::fprintf(stderr, "unknown gate %s\n", a.gate.c_str());
        return 2;
      }
    }
    auto cm = std::make_unique<CoreModel>(ch, a.seed);
    core = cm.get();
    model = std::move(cm);
  } else if (a.model == "transformer") {
    model = std::make_unique<TransformerModel>(TransformerHyper{}, a.seed);
  } else if (a.model == "gru") {
    GruHyper gh;
    gh.F = a.gru_F;
    model = std::make_unique<GruModel>(gh, a.seed);
  } else {
    std::fprintf(stderr, "unknown model\n");
    return 2;
  }
  std::string tag = a.model;
  if (a.model == "core" || a.model == "core_learner") {
    if (a.gate != "old") tag += "_gate-" + a.gate;
    if (a.gate == "budget" || a.gate == "hybrid") tag += "_K" + std::to_string(a.K);
    if (a.gate == "surprise" || a.gate == "hybrid") tag += "_M" + std::to_string(a.M);
    if (a.gate == "learned" || a.gate == "hybrid") {
      char buf[32];
      std::snprintf(buf, sizeof buf, "_cost%g", a.write_cost);
      tag += buf;
      if (a.signal == 1) tag += "_sig1";
    }
  }
  std::string path = a.out + "/" + tag + ".jsonl";
  std::ofstream js(path);
  const long long nparams = model->params().count();
  std::fprintf(stderr, "[%s] params=%lld train_stories=%zu val_stories=%zu\n", a.model.c_str(), nparams, c.train.size(),
               c.val.size());

  std::unique_ptr<CorePlug> plug;
  std::unique_ptr<Learner> learner;
  nn::AdamW opt;
  if (is_core) {
    plug = std::make_unique<CorePlug>(*core, CorePlugParams{});
    CoreConfig cc{a.seed, std::uint32_t(core->hyper().L), std::uint32_t(a.T), std::uint32_t(mode), std::uint32_t(a.B)};
    plug->configure(cc);
    plug->set_mode(mode);
    LearnerParams lp;
    lp.streams = a.B;
    learner = std::make_unique<Learner>(lp);
    LearnerConfig lc{a.seed, std::uint32_t(core->hyper().L), std::uint32_t(mode), 512, 64, 512, 0};
    learner->configure(lc);
    learner->set_mode(mode);
  }
  auto train_state = model->new_state(a.B);
  StoryStreams story_streams(c.train, a.B);
  MixedStreams mixed_streams(c.train, books, rcfg, pool_train, mixc, a.B, a.seed);
  const bool use_mix = !mixc.stories_only();
  auto next_batch = [&](std::vector<int>& t, std::vector<int>& g) {
    if (use_mix) mixed_streams.next(a.T, t, g);
    else story_streams.next(a.T, t, g);
  };
  std::vector<int> tok, tgt;
  std::vector<std::int32_t> tok32, tgt32;
  std::vector<float> per(std::size_t(a.B) * a.T);
  const long long chunk_tok = (long long)a.B * a.T;
  const long long est_chunks = a.budget / chunk_tok;
  auto lr_at = [&](long long used, long long chunk) {
    if (chunk < a.warmup) return a.lr * double(chunk + 1) / a.warmup;
    const double p = std::min(1.0, double(used) / double(a.budget));
    return a.lr * (a.lr_floor + (1 - a.lr_floor) * 0.5 * (1 + std::cos(3.14159265358979 * p)));
  };

  long long used = 0, chunk = 0, train_tokens = 0, practice_tokens = 0, practice_batches = 0;
  double train_s = 0, ema = -1, ema_bpc = 0;
  int next_eval = 0;
  auto do_eval = [&](bool final_eval) {
    CoreRuntimeKnobs saved;
    if (core) { saved = core->knobs; core->knobs = CoreRuntimeKnobs(); }  // evaluation uses neutral knobs
    double tps = 0;
    const double vb = eval_streams(*model, final_eval ? val_final : val_streams, a.T, &tps);
    const double pb = eval_openings(*model, probe, a.T, probe_len);
    const double cb = eval_openings(*model, c.control, a.T, probe_len);
    if (core) core->knobs = saved;
    std::ostringstream o;
    o.precision(6);
    o << "{\"type\":\"" << (final_eval ? "final" : "eval") << "\",\"model\":\"" << tag << "\",\"chunk\":" << chunk
      << ",\"tokens_processed\":" << used << ",\"train_tokens\":" << train_tokens
      << ",\"practice_tokens\":" << practice_tokens << ",\"train_wall_s\":" << train_s
      << ",\"train_bpc_ema\":" << (ema < 0 ? 0 : ema_bpc) << ",\"val_bpc\":" << vb << ",\"probe_bpc\":" << pb
      << ",\"control_bpc\":" << cb << ",\"eval_tok_per_s\":" << tps;
    if (core) o << ",\"anchor_writes_per_1k_tok\":" << (train_tokens ? 1000.0 * plug->anchor_writes_total() / train_tokens : 0.0);
    o << "}";
    js << o.str() << "\n";
    js.flush();
    std::fprintf(stderr, "%s\n", o.str().c_str());
  };
  bool mid_done = false;
  auto do_ext = [&](const char* when) {
    if (core) { /* evaluation uses neutral knobs */ }
    CoreRuntimeKnobs saved;
    if (core) { saved = core->knobs; core->knobs = CoreRuntimeKnobs(); }
    const auto t0e = clk::now();
    const RecallEval re = eval_recall(*model, rcfg, pool_eval, a.recall_n, a.T, 424242);
    std::ostringstream o;
    o.precision(6);
    o << "{\"type\":\"recall\",\"model\":\"" << tag << "\",\"when\":\"" << when << "\",\"chunk\":" << chunk
      << ",\"tokens_processed\":" << used << ",\"chance_bpc\":" << re.chance_bpc << ",\"n_per_bucket\":" << a.recall_n
      << ",\"buckets\":[";
    for (std::size_t i = 0; i < re.buckets.size(); ++i) {
      const RecallBucket& b = re.buckets[i];
      o << (i ? "," : "") << "{\"distance\":" << b.distance << ",\"mean_distance\":" << b.mean_distance
        << ",\"bpc\":" << b.bpc << ",\"recall\":" << b.recall << ",\"mean_correct_p\":" << b.mean_digit_p << "}";
    }
    o << "]}";
    js << o.str() << "\n";
    std::fprintf(stderr, "%s\n", o.str().c_str());
    if (!long_streams.empty()) {
      const auto pb = eval_long_bpc(*model, long_streams, a.T, pos_edges);
      std::ostringstream q;
      q.precision(6);
      q << "{\"type\":\"longbpc\",\"model\":\"" << tag << "\",\"when\":\"" << when << "\",\"chunk\":" << chunk
        << ",\"tokens_processed\":" << used << ",\"n_streams\":" << long_streams.size() << ",\"stream_len\":" << a.long_len
        << ",\"buckets\":[";
      for (std::size_t i = 0; i < pb.size(); ++i)
        q << (i ? "," : "") << "{\"lo\":" << pb[i].lo << ",\"hi\":" << pb[i].hi << ",\"tokens\":" << pb[i].tokens
          << ",\"bpc\":" << pb[i].bpc << "}";
      q << "],\"eval_wall_s\":" << secs(t0e) << "}";
      js << q.str() << "\n";
      std::fprintf(stderr, "%s\n", q.str().c_str());
    }
    js.flush();
    if (core) core->knobs = saved;
  };
  do_eval(false);
  ++next_eval;
  std::ostringstream gate_log;
  while (used < a.budget) {
    next_batch(tok, tgt);
    const double lr = lr_at(used, chunk);
    const auto t0 = clk::now();
    double nll = 0;
    if (is_core) {
      tok32.assign(tok.begin(), tok.end());
      tgt32.assign(tgt.begin(), tgt.end());
      plug->set_lr(lr);
      TokenChunk ch{};
      ch.stamp = ClockStamp{std::uint64_t(train_tokens), std::uint32_t(chunk), 0, std::uint32_t(Phase::Online), 0};
      ch.tokens = tok32.data();
      ch.targets = tgt32.data();
      ch.n_tokens = std::uint32_t(chunk_tok);
      ReportFrame rep{};
      KnobFrame used_k{};
      const Status s = drive_chunk(*plug, *learner, mode, ch, candidate_ranges(), RangePolicy::Clamp,
                                   std::uint32_t(core->hyper().L), std::uint32_t(chunk + 1), &rep, &used_k);
      if (s != Status::Ok) { std::fprintf(stderr, "drive_chunk status %d\n", int(s)); return 1; }
      nll = rep.nll_mean;
      EpisodeRecordView ev{};
      while (plug->end_episode(&ev) == Status::Ok) learner->observe_episode(ev);
      if (mode == PlugMode::ClosedLoop && chunk > 0 && chunk % a.practice_every == 0) {
        std::vector<ScheduleItem> items(a.practice_max);
        PracticeBatchHeader hdr{};
        learner->next_practice_batch(ch.stamp, std::uint32_t(a.practice_max), items.data(), &hdr);
        if (hdr.n_items > 0) {
          PracticeBatchView bv{&hdr, items.data()};
          std::vector<PracticeResult> res(hdr.n_items);
          std::uint32_t nr = 0;
          plug->train_on(bv, *learner, res.data(), hdr.n_items, &nr);
          learner->observe_practice_results(res.data(), nr);
          practice_tokens += (long long)nr * a.T;
          used += (long long)nr * a.T;
          ++practice_batches;
        }
      }
      if (mode == PlugMode::ClosedLoop && chunk > 0 && chunk % a.consolidate_every == 0) learner->consolidate(ch.stamp);
    } else {
      model->params().zero_grad();
      const double L = model->run(tok.data(), tgt.data(), a.B, a.T, *train_state, true, per.data());
      nll = L / double(chunk_tok);
      const double gn = model->params().grad_norm();
      if (std::isfinite(gn)) {
        if (gn > 1.0) model->params().scale_grad(1.0 / gn);
        opt.step(model->params(), lr);
      }
    }
    train_s += secs(t0);
    used += chunk_tok;
    train_tokens += chunk_tok;
    ++chunk;
    const double bpc = nll / std::log(2.0);
    ema = ema < 0 ? bpc : 0.98 * ema + 0.02 * bpc;
    ema_bpc = ema;
    if (chunk % 100 == 0)
      std::fprintf(stderr, "[%s] chunk %lld used %lld train_bpc_ema %.4f lr %.2e %.1fs\n", a.model.c_str(), chunk, used,
                   ema, lr, train_s);
    if (used >= next_eval * a.budget / a.evals && used < a.budget) {
      do_eval(false);
      ++next_eval;
    }
    if (a.ext_evals >= 2 && !mid_done && used >= a.budget / 2) {
      do_ext("mid");
      mid_done = true;
    }
  }
  do_eval(true);
  if (a.ext_evals >= 1) do_ext("final");
  (void)est_chunks;
  // summary
  std::ostringstream o;
  o.precision(6);
  const double fwd = model->flops_per_token_fwd();
  auto st1 = model->new_state(1);
  o << "{\"type\":\"summary\",\"model\":\"" << tag << "\",\"gate\":\"" << a.gate << "\",\"threads\":" << a.threads << ",\"params\":" << nparams << ",\"B\":" << a.B
    << ",\"T\":" << a.T << ",\"budget\":" << a.budget << ",\"tokens_processed\":" << used
    << ",\"train_tokens\":" << train_tokens << ",\"practice_tokens\":" << practice_tokens
    << ",\"practice_batches\":" << practice_batches << ",\"train_wall_s\":" << train_s << ",\"total_wall_s\":" << secs(t_proc)
    << ",\"train_tok_per_s\":" << double(used) / train_s << ",\"fwd_flops_per_token\":" << fwd
    << ",\"train_flops_est\":" << 3.0 * fwd * double(used) << ",\"state_bytes_ctx64\":" << model->state_bytes_at(64)
    << ",\"state_bytes_ctx1k\":" << model->state_bytes_at(1024) << ",\"state_bytes_ctx64k\":" << model->state_bytes_at(65536)
    << ",\"mix\":\"" << a.mix << "\",\"mix_tokens_stories\":" << (use_mix ? mixed_streams.tokens_stories() : train_tokens)
    << ",\"mix_tokens_recall\":" << (use_mix ? mixed_streams.tokens_recall() : 0LL) << ",\"mix_tokens_books\":"
    << (use_mix ? mixed_streams.tokens_books() : 0LL) << ",\"seed\":" << a.seed << ",\"context_note\":\""
    << (a.model == "transformer"
            ? "windowed: each token sees its own 64-token chunk plus the previous 64 tokens K/V per layer (direct reach 64-127 bytes; 3 stacked layers pass information on at most about 3x that); not full attention"
            : (a.model == "gru" ? "recurrent state of 1536 bytes per stream, unbounded reach in principle"
                                : "bounded: 64-token window + 16 anchor slots per head + recurrent oscillator/latch state, 169,632 bytes per stream"))
    << "\",\"state_object_bytes_B1\":" << st1->bytes() << ",\"state_writes_per_token\":" << model->state_writes_per_token();
  if (a.model == "transformer")
    o << ",\"full_attention_kv_bytes_ctx64k\":" << static_cast<TransformerModel&>(*model).full_attention_kv_bytes_at(65536);
  if (is_core) {
    const LearnerStats& s = learner->stats();
    const CoreHyper& gh = core->hyper();
    o << ",\"gate_cfg\":{\"learned\":" << (gh.gate_learned ? 1 : 0) << ",\"write_cost\":" << gh.write_cost
      << ",\"budget_K\":" << gh.budget_K << ",\"surprise_M\":" << gh.surprise_M << ",\"novelty_cos\":" << gh.novelty_cos
      << ",\"replace_policy\":" << gh.replace_policy << ",\"signal\":" << gh.gate_signal << ",\"horizon_chunks\":"
      << gh.credit_horizon_chunks << "},\"later_use\":{\"oow_attention_mass\":" << plug->oow_mass_
      << ",\"oow_entries\":" << plug->oow_entries_ << ",\"oow_benefit_nats\":" << plug->oow_benefit_nats_
      << ",\"credit_applied\":" << plug->credit_applied_ << ",\"mass_per_write\":"
      << plug->oow_mass_ / std::max(1.0, double(plug->anchor_writes_total())) << ",\"benefit_nats_per_write\":"
      << plug->oow_benefit_nats_ / std::max(1.0, double(plug->anchor_writes_total()))
      << "},\"gate_counts\":{\"candidates\":" << plug->gate_candidates_
      << ",\"budget_dropped\":" << plug->gate_budget_dropped_ << ",\"novelty_rejected\":" << plug->gate_novelty_rejected_
      << ",\"replace_skipped\":" << plug->gate_replace_skipped_ << ",\"evictions\":" << plug->gate_evictions_
      << ",\"surprise_chunks\":" << plug->surprise_chunks_ << "},\"anchor_writes_per_token\":"
      << double(plug->anchor_writes_total()) / double(train_tokens);
    o << ",\"anchor_writes_total\":" << plug->anchor_writes_total() << ",\"learner\":{\"chunks\":" << s.chunks
      << ",\"gate_valid\":" << s.gate_valid << ",\"error_passed\":" << s.error_passed << ",\"gate_passed\":" << s.gate_passed
      << ",\"hyp_spawned\":" << s.spawned << ",\"n_hyp\":" << s.n_hyp << ",\"episodes_seen\":" << s.episodes_seen
      << ",\"practice_items\":" << s.practice_items << ",\"grades_fail_hard_good_easy\":[" << s.grades[1] << ","
      << s.grades[2] << "," << s.grades[3] << "," << s.grades[4] << "],\"grade0\":" << s.grades[0]
      << ",\"schemas\":" << s.schemas << ",\"schema_edges_before_probe\":" << s.schema_edges_before_probe
      << ",\"schema_edges_after_probe\":" << s.schema_edges_after_probe << ",\"mean_belief_shift\":"
      << (s.chunks ? s.belief_shift_sum / s.chunks : 0.0) << "}";
  }
  o << "}";
  js << o.str() << "\n";
  std::fprintf(stderr, "%s\n", o.str().c_str());
  return 0;
}
