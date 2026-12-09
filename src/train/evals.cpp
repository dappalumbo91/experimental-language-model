#include "elmd/evals.hpp"

#include <algorithm>
#include <cmath>

namespace elmd {

RecallEval eval_recall(LMModel& m, const RecallConfig& cfg, const std::string& pool, int n_per, int T, std::uint64_t seed) {
  RecallEval out;
  out.chance_bpc = std::log2(10.0);
  for (std::size_t bi = 0; bi < cfg.distances.size(); ++bi) {
    const int d = cfg.distances[bi];
    std::vector<RecallEpisode> eps;
    std::vector<std::vector<int>> toks(n_per), tgts(n_per);
    std::size_t stop = 0;
    for (int i = 0; i < n_per; ++i) {
      eps.push_back(make_recall_episode(cfg, pool, d, seed * 1000003ull + bi * 7919ull + std::uint64_t(i)));
      recall_lm_view(eps.back(), &toks[i], &tgts[i]);
      stop = std::max(stop, std::size_t(eps.back().answer_start) + std::size_t(cfg.digits));
    }
    auto st = m.new_state(n_per);
    std::vector<int> tok(std::size_t(n_per) * T), tgt(std::size_t(n_per) * T);
    std::vector<float> pl(std::size_t(n_per) * T);
    std::vector<double> sum(n_per, 0.0), pmean(n_per, 0.0);
    std::vector<int> cnt(n_per, 0), ok(n_per, 1);
    for (std::size_t p = 0; p < stop; p += std::size_t(T)) {
      for (int i = 0; i < n_per; ++i)
        for (int t = 0; t < T; ++t) {
          const std::size_t pos = p + std::size_t(t);
          tok[std::size_t(i) * T + t] = pos < toks[i].size() ? toks[i][pos] : 0;
          tgt[std::size_t(i) * T + t] = pos < tgts[i].size() ? tgts[i][pos] : -1;
        }
      m.run(tok.data(), tgt.data(), n_per, T, *st, false, pl.data());
      for (int i = 0; i < n_per; ++i)
        for (int t = 0; t < T; ++t)
          if (tgt[std::size_t(i) * T + t] >= 0) {
            const double l = pl[std::size_t(i) * T + t];
            sum[i] += l;
            pmean[i] += std::exp(-l);
            ++cnt[i];
            if (!(l < std::log(2.0))) ok[i] = 0;
          }
    }
    RecallBucket rb;
    rb.distance = d;
    rb.n = n_per;
    double tot = 0, pm = 0, md = 0;
    long long ncnt = 0;
    int nok = 0;
    for (int i = 0; i < n_per; ++i) {
      tot += sum[i];
      pm += pmean[i];
      ncnt += cnt[i];
      nok += (ok[i] && cnt[i] == cfg.digits) ? 1 : 0;
      md += eps[i].distance_actual;
    }
    rb.bpc = ncnt ? tot / double(ncnt) / std::log(2.0) : 0.0;
    rb.mean_digit_p = ncnt ? pm / double(ncnt) : 0.0;
    rb.recall = double(nok) / double(n_per);
    rb.mean_distance = md / double(n_per);
    out.buckets.push_back(rb);
  }
  return out;
}

std::vector<PosBucket> eval_long_bpc(LMModel& m, const std::vector<std::vector<int>>& streams, int T,
                                     const std::vector<int>& edges) {
  std::vector<PosBucket> out;
  if (streams.empty() || edges.size() < 2) return out;
  const int B = int(streams.size());
  std::size_t L = streams[0].size();
  for (auto& s : streams) L = std::min(L, s.size());
  std::vector<double> sum(edges.size() - 1, 0.0);
  std::vector<long long> cnt(edges.size() - 1, 0);
  auto st = m.new_state(B);
  std::vector<int> tok(std::size_t(B) * T), tgt(std::size_t(B) * T);
  std::vector<float> pl(std::size_t(B) * T);
  for (std::size_t p = 0; p + 1 < L; p += std::size_t(T)) {
    for (int b = 0; b < B; ++b)
      for (int t = 0; t < T; ++t) {
        const std::size_t i = p + std::size_t(t);
        tok[std::size_t(b) * T + t] = i < L ? streams[b][i] : 0;
        tgt[std::size_t(b) * T + t] = i + 1 < L ? streams[b][i + 1] : -1;
      }
    m.run(tok.data(), tgt.data(), B, T, *st, false, pl.data());
    for (int b = 0; b < B; ++b)
      for (int t = 0; t < T; ++t) {
        if (tgt[std::size_t(b) * T + t] < 0) continue;
        const int pos = int(p) + t;
        for (std::size_t k = 0; k + 1 < edges.size(); ++k)
          if (pos >= edges[k] && pos < edges[k + 1]) {
            sum[k] += pl[std::size_t(b) * T + t];
            ++cnt[k];
            break;
          }
      }
  }
  for (std::size_t k = 0; k + 1 < edges.size(); ++k) {
    PosBucket pb;
    pb.lo = edges[k];
    pb.hi = edges[k + 1];
    pb.tokens = cnt[k];
    pb.bpc = cnt[k] ? sum[k] / double(cnt[k]) / std::log(2.0) : 0.0;
    out.push_back(pb);
  }
  return out;
}

}  // namespace elmd
