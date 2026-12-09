// gradcheck.cpp -- compares hand-written backward passes with central finite differences.
// Built with -DELMD_REAL=double. For the core, the surrogate gradient is switched OFF here, so the analytic
// gradient is the exact almost-everywhere gradient that finite differences can see (the surrogate is a
// deliberate approximation used only in training).
#include <algorithm>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "elmd/core_model.hpp"
#include "elmd/baselines.hpp"

using namespace elmd;

struct Result {
  double max_rel = 0;
  int checked = 0, over = 0;
};

// state is cloned through `make_state` + a warm-up chunk so constant (pre-chunk) memory is exercised.
static Result check(LMModel& m, int B, int T, int V, std::uint64_t seed, double eps, double tol_report) {
  nn::Rng rng(seed);
  std::vector<int> warm(B * T), tok(B * T), tgt(B * T);
  for (auto& x : warm) x = int(rng.next() % V);
  for (auto& x : tok) x = int(rng.next() % V);
  for (auto& x : tgt) x = int(rng.next() % V);
  tgt[1] = -1;  // ignored target
  // Truncated BPTT: the state entering the chunk is treated as a constant, so it is computed ONCE with the
  // unperturbed parameters and cloned for every finite-difference evaluation.
  std::unique_ptr<ModelState> warm_state = m.new_state(B);
  m.run(warm.data(), warm.data(), B, T, *warm_state, false, nullptr);
  double nvalid = 0;
  for (int x : tgt) nvalid += x >= 0;
  auto loss_at = [&]() {
    auto st = warm_state->clone();
    return m.run(tok.data(), tgt.data(), B, T, *st, false, nullptr) / nvalid;
  };
  m.params().zero_grad();
  {
    auto st = warm_state->clone();
    m.run(tok.data(), tgt.data(), B, T, *st, true, nullptr);
  }
  Result res;
  for (auto& pp : m.params().list) {
    nn::Param& p = *pp;
    const int n = int(p.size());
    const int k = std::min(n, 5);
    double prm = 0;
    for (int s = 0; s < k; ++s) {
      const int i = (s == 0) ? 0 : int(rng.next() % n);
      const nn::real w0 = p.w[i];
      p.w[i] = w0 + eps;
      const double lp = loss_at();
      p.w[i] = w0 - eps;
      const double lm = loss_at();
      p.w[i] = w0;
      const double num = (lp - lm) / (2 * eps);
      const double ana = double(p.g[i]);
      const double rel = std::fabs(num - ana) / std::max(1e-6, std::fabs(num) + std::fabs(ana));
      res.max_rel = std::max(res.max_rel, rel);
      prm = std::max(prm, rel);
      res.checked++;
      if (rel > tol_report) res.over++;
    }
    std::printf("  %-14s n=%-6d max_rel_err=%.3e\n", p.name.c_str(), n, prm);
  }
  return res;
}

int main() {
  int bad = 0;
  {
    CoreHyper h;
    h.V = 16; h.D = 8; h.H = 2; h.Dh = 4; h.M = 3; h.W = 4; h.A = 2; h.L = 2; h.F = 12;
    h.use_surrogate = false;
    h.salience_thresh = 0.3;  // fire more often so anchors are exercised in the check
    CoreModel m(h, 7);
    std::printf("[gradcheck] elmd_core (surrogate off, exact a.e. gradient)\n");
    Result r = check(m, 2, 6, h.V, 11, 1e-6, 1e-4);
    std::printf("[gradcheck] elmd_core: checked=%d over_1e-4=%d max_rel_err=%.3e\n", r.checked, r.over, r.max_rel);
    bad += r.over;
  }
  {
    TransformerHyper h;
    h.V = 16; h.D = 8; h.H = 2; h.L = 2; h.F = 12; h.mem = 4;
    TransformerModel m(h, 3);
    std::printf("[gradcheck] transformer\n");
    Result r = check(m, 2, 6, h.V, 12, 1e-6, 1e-4);
    std::printf("[gradcheck] transformer: checked=%d over_1e-4=%d max_rel_err=%.3e\n", r.checked, r.over, r.max_rel);
    bad += r.over;
  }
  {
    GruHyper h;
    h.V = 16; h.D = 8; h.L = 2; h.F = 12;
    GruModel m(h, 5);
    std::printf("[gradcheck] gated_recurrence\n");
    Result r = check(m, 2, 6, h.V, 13, 1e-6, 1e-4);
    std::printf("[gradcheck] gated_recurrence: checked=%d over_1e-4=%d max_rel_err=%.3e\n", r.checked, r.over, r.max_rel);
    bad += r.over;
  }
  std::printf("[gradcheck] entries with relative error above 1e-4 (reported, not judged): %d\n", bad);
  return 0;
}
