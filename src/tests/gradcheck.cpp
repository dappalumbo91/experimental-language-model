// gradcheck.cpp -- compares hand-written backward passes with central finite differences.
// Built with -DELMD_REAL=double. For the core, the surrogate gradient is switched OFF here, so the analytic
// gradient is the exact almost-everywhere gradient that finite differences can see (the surrogate is a
// deliberate approximation used only in training).
#include <algorithm>
#include <cmath>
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
    // Anchor gate v1 (hybrid settings). With the surrogate off the learned-gate terms vanish, so this checks that the
    // new write path (budget, novelty, replacement, in-chunk anchor bookkeeping) leaves the exact gradient intact.
    CoreHyper h;
    h.V = 16; h.D = 8; h.H = 2; h.Dh = 4; h.M = 3; h.W = 4; h.A = 2; h.L = 2; h.F = 12;
    h.use_surrogate = false;
    h.salience_thresh = 0.3;
    h.gate_learned = true; h.write_cost = 0.01; h.budget_K = 2; h.surprise_M = 1; h.novelty_cos = 0.9;
    h.replace_policy = 1;
    CoreModel m(h, 7);
    std::printf("[gradcheck] elmd_core, gate v1 hybrid settings (surrogate off)\n");
    Result r = check(m, 2, 6, h.V, 11, 1e-6, 1e-4);
    std::printf("[gradcheck] elmd_core gate v1: checked=%d over_1e-4=%d max_rel_err=%.3e\n", r.checked, r.over, r.max_rel);
    bad += r.over;

    // Straight-through write gradient: every anchor written in the chunk enters attention as omega * v with
    // omega = 1. Scaling all of them by s and differentiating the loss at s = 1 must equal the sum of the
    // analytic d(loss)/d(omega) the learned gate uses. (The surrogate step from omega to the salience parameters
    // is a deliberate approximation and cannot be checked by finite differences.)
    nn::Rng rng(21);
    const int B = 2, T = 6;
    std::vector<int> warm(B * T), tok(B * T), tgt(B * T);
    for (auto& x : warm) x = int(rng.next() % h.V);
    for (auto& x : tok) x = int(rng.next() % h.V);
    for (auto& x : tgt) x = int(rng.next() % h.V);
    auto ws = m.new_state(B);
    m.run(warm.data(), warm.data(), B, T, *ws, false, nullptr);
    const double nv = B * T;
    m.params().zero_grad();
    long long nw = 0;
    {
      auto st = ws->clone();
      m.run(tok.data(), tgt.data(), B, T, *st, true, nullptr);
    }
    double ana = 0;
    for (int l = 0; l < h.L; ++l) {
      ana += m.last_stats[l].domega_sum;
      nw += m.last_stats[l].writes;
    }
    const double eps = 1e-6;
    auto loss_s = [&](double sc) {
      m.debug_write_scale = sc;
      auto st = ws->clone();
      const double L = m.run(tok.data(), tgt.data(), B, T, *st, false, nullptr) / nv;
      m.debug_write_scale = 1.0;
      return L;
    };
    const double num = (loss_s(1 + eps) - loss_s(1 - eps)) / (2 * eps);
    const double rel = std::fabs(num - ana) / std::max(1e-12, std::fabs(num) + std::fabs(ana));
    std::printf("[gradcheck] straight-through write gradient: anchor writes in chunk=%lld analytic=%.6e numeric=%.6e rel_err=%.3e\n",
                nw, ana, num, rel);
    if (rel > 1e-4) bad += 1;
  }
  {
    // Gate v2 delayed credit. (1) d(loss)/d(omega) of anchors used OUTSIDE the window: finite difference over a
    // common scale on those uses vs the analytic sum. (2) The stored write-time eligibility z reproduces the
    // salience the core computed when it wrote the anchor: sigmoid(z . w_s + b_s), so z is exactly
    // d(pre-activation)/d(w_s). The surrogate slope that joins them is a deliberate approximation (not checkable).
    CoreHyper h;
    h.V = 16; h.D = 8; h.H = 2; h.Dh = 4; h.M = 3; h.W = 4; h.A = 3; h.L = 2; h.F = 12;
    h.salience_thresh = 0.3;
    h.gate_learned = true; h.gate_signal = 1; h.write_cost = 0.01;
    h.use_surrogate = false;  // keep the downstream backward exact so the finite difference can see it
    CoreModel m(h, 17);
    const int B = 2, T = 6;
    nn::Rng rng(23);
    std::vector<int> warm(B * T), tok(B * T), tgt(B * T);
    for (auto& x : warm) x = int(rng.next() % h.V);
    for (auto& x : tok) x = int(rng.next() % h.V);
    for (auto& x : tgt) x = int(rng.next() % h.V);
    auto ws = m.new_state(B);
    m.run(warm.data(), warm.data(), B, T, *ws, false, nullptr);
    // (2) eligibility reconstruction, right after the warm chunk (the cache still holds its salience values)
    const CoreState& cs = dynamic_cast<const CoreState&>(*ws);
    double max_err = 0;
    int nchk = 0;
    for (int l = 0; l < h.L; ++l) {
      nn::Param* Win = nullptr;
      nn::Param* bin = nullptr;
      for (auto& pp : m.params().list) {
        if (pp->name == "L" + std::to_string(l) + ".Win") Win = pp.get();
        if (pp->name == "L" + std::to_string(l) + ".bin") bin = pp.get();
      }
      const CoreLayerState& L = cs.layers[l];
      for (int b = 0; b < B; ++b)
        for (int hh = 0; hh < h.H; ++hh)
          for (int a = 0; a < h.A; ++a) {
            const std::size_t ia = (std::size_t(b) * h.H + hh) * h.A + a;
            if (!L.anc_valid[ia]) continue;
            const int col = m.salience_col(hh);
            double pre = double(bin->w[col]);
            for (int d = 0; d < h.D; ++d) pre += double(L.anc_z[ia * h.D + d]) * double(Win->w[std::size_t(d) * m.fused_width() + col]);
            const double sal = 1.0 / (1.0 + std::exp(-pre));
            const int t = int(L.anc_time[ia]);  // warm chunk starts at position 0
            max_err = std::max(max_err, std::fabs(sal - m.debug_salience(l, std::size_t(b) * T + t, hh)));
            ++nchk;
          }
    }
    std::printf("[gradcheck] gate v2 eligibility: %d stored anchors, max |sigmoid(z.w_s+b_s) - salience at write| = %.3e\n",
                nchk, max_err);
    if (nchk == 0 || max_err > 1e-9) bad += 1;
    // (1) d(loss)/d(omega) for out-of-window anchor uses
    const double nv = B * T;
    m.params().zero_grad();
    {
      auto st = ws->clone();
      m.run(tok.data(), tgt.data(), B, T, *st, true, nullptr);
    }
    double ana = 0;
    long long uses = 0;
    for (int l = 0; l < h.L; ++l) {
      ana += m.last_stats[l].oow_domega_sum;
      uses += m.last_stats[l].oow_entries;
    }
    const double eps = 1e-6;
    auto loss_s = [&](double sc) {
      m.debug_bank_scale = sc;
      auto st = ws->clone();
      const double Lo = m.run(tok.data(), tgt.data(), B, T, *st, false, nullptr) / nv;
      m.debug_bank_scale = 1.0;
      return Lo;
    };
    const double num = (loss_s(1 + eps) - loss_s(1 - eps)) / (2 * eps);
    const double rel = std::fabs(num - ana) / std::max(1e-12, std::fabs(num) + std::fabs(ana));
    std::printf("[gradcheck] gate v2 out-of-window use gradient: uses=%lld analytic=%.6e numeric=%.6e rel_err=%.3e\n", uses,
                ana, num, rel);
    if (uses == 0 || rel > 1e-4) bad += 1;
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
