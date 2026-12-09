#include "elmd/learner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>

namespace elmd {

Learner::Learner(const LearnerParams& p) : p_(p) { reset(); }

Status Learner::reset() {
  const int V = p_.vocab;
  global_ = Hyp{};
  global_.cnt.assign(std::size_t(V) * V, 0.f);
  global_.row.assign(V, 0.f);
  hyps_.clear();
  post_.assign(p_.streams, std::vector<double>(1, 1.0));
  last_tok_.assign(p_.streams, -1);
  store_.clear();
  schemas_.clear();
  competence_.clear();
  st_ = LearnerStats{};
  pending_valid_ = false;
  last_eval_ = SurpriseEval{};
  return Status::Ok;
}

Status Learner::configure(const LearnerConfig& cfg) {
  if (cfg.mode <= 2) mode_ = PlugMode(cfg.mode);
  return Status::Ok;
}
Status Learner::set_mode(PlugMode m) {
  mode_ = m;
  return Status::Ok;
}

double Learner::logp(const Hyp* h, int a, int b) const {
  const int V = p_.vocab;
  // global (fallback) bigram with add-one smoothing toward uniform
  const double pg = a < 0 ? 1.0 / V
                          : (double(global_.cnt[std::size_t(a) * V + b]) + 1.0 / V) / (double(global_.row[a]) + 1.0);
  if (!h || a < 0) return std::log(pg);
  const double k = p_.smoothing;
  return std::log((double(h->cnt[std::size_t(a) * V + b]) + k * pg) / (double(h->row[a]) + k));
}

Status Learner::observe_chunk(const TokenChunk& chunk) {
  const int B = p_.streams;
  if (B <= 0 || chunk.n_tokens % std::uint32_t(B) != 0) return Status::BadSize;
  const int T = int(chunk.n_tokens) / B;
  const int V = p_.vocab;
  double shift_sum = 0;
  for (int b = 0; b < B; ++b) {
    const std::int32_t* x = chunk.tokens + std::size_t(b) * T;
    const int H = int(hyps_.size());
    // log-likelihood of this stream's chunk under each hypothesis and the fallback
    std::vector<double> ll(H + 1, 0.0);
    int prev = last_tok_[b];
    for (int t = 0; t < T; ++t) {
      const int c = x[t];
      for (int h = 0; h < H; ++h) ll[h] += logp(&hyps_[h], prev, c);
      ll[H] += logp(nullptr, prev, c);
      prev = c;
    }
    // prior: posterior carried from the last chunk, mixed toward uniform (sizes can change as hyps spawn)
    std::vector<double> prior(H + 1, 0.0);
    std::vector<double>& pp = post_[b];
    double s = 0;
    for (int h = 0; h <= H; ++h) {
      const double carried = (h < int(pp.size()) - 1) ? pp[h] : (h == H ? pp.back() : 0.0);
      prior[h] = (1.0 - p_.prior_mix) * carried + p_.prior_mix / double(H + 1);
      s += prior[h];
    }
    for (auto& v : prior) v /= s;
    double mx = -1e300;
    std::vector<double> lw(H + 1);
    for (int h = 0; h <= H; ++h) {
      lw[h] = std::log(std::max(prior[h], 1e-12)) + p_.lik_temper * ll[h];
      mx = std::max(mx, lw[h]);
    }
    double z = 0;
    std::vector<double> post(H + 1);
    for (int h = 0; h <= H; ++h) {
      post[h] = std::exp(lw[h] - mx);
      z += post[h];
    }
    double kl = 0;
    for (int h = 0; h <= H; ++h) {
      post[h] /= z;
      const double a = std::max(post[h], 1e-12), q = std::max(prior[h], 1e-12);
      kl += a * std::log(a / q);
    }
    kl = std::max(0.0, kl);
    shift_sum += kl;
    // which hypothesis absorbs the evidence, or spawn a new one (PDF spawn rule)
    int map = 0;
    for (int h = 1; h <= H; ++h)
      if (post[h] > post[map]) map = h;
    double max_ll = -1e300;
    for (int h = 0; h < H; ++h) max_ll = std::max(max_ll, ll[h]);
    const bool poor_fit = H == 0 || std::exp(max_ll / T) < p_.fit_floor;
    const bool spawn = H == 0 || post[H] > p_.novelty_threshold || poor_fit;
    prev = last_tok_[b];
    if (spawn) {
      Hyp nh;
      nh.cnt.assign(std::size_t(V) * V, 0.f);
      nh.row.assign(V, 0.f);
      nh.id = next_hyp_id_++;
      {  // a new hypothesis starts with the average mass so it is not evicted on the very next spawn (guess)
        double ms = 0;
        for (auto& hh : hyps_) ms += hh.mass;
        nh.mass = hyps_.empty() ? 0.0 : ms / double(hyps_.size());
      }
      if (int(hyps_.size()) >= p_.max_hyp) {  // replace the hypothesis with the least posterior mass
        int worst = 0;
        for (int h = 1; h < int(hyps_.size()); ++h)
          if (hyps_[h].mass < hyps_[worst].mass) worst = h;
        hyps_[worst] = nh;
        map = worst;
        for (auto& v : post_) v[std::size_t(worst)] = 0.0;  // other streams forget the evicted hypothesis
      } else {
        hyps_.push_back(nh);
        map = int(hyps_.size()) - 1;
        for (auto& v : post_) v.insert(v.end() - 1, 0.0);  // keep fallback last for every stream
        post.insert(post.end() - 1, 0.0);
      }
      st_.spawned++;
      // DEVIATION (documented): the spawned hypothesis takes over the novelty (fallback) mass of this stream.
      // Without this the fallback keeps its mass, the novelty test fires again on the next chunk, and the tracker
      // spawns on every chunk of every stream (observed: 640 spawns in 40 chunks x 16 streams).
      post[std::size_t(map)] += post.back();
      post.back() = 0.0;
    }
    if (map < int(hyps_.size())) {
      Hyp& h = hyps_[map];
      int pr = prev;
      for (int t = 0; t < T; ++t) {
        if (pr >= 0) {
          h.cnt[std::size_t(pr) * V + x[t]] += 1.f;
          h.row[pr] += 1.f;
        }
        pr = x[t];
      }
    }
    int pr = prev;
    for (int t = 0; t < T; ++t) {
      if (pr >= 0) {
        global_.cnt[std::size_t(pr) * V + x[t]] += 1.f;
        global_.row[pr] += 1.f;
      }
      pr = x[t];
    }
    last_tok_[b] = x[T - 1];
    post_[b] = post;
    if (post_[b].size() != hyps_.size() + 1) post_[b].assign(hyps_.size() + 1, 1.0 / double(hyps_.size() + 1));
    for (int h = 0; h < int(hyps_.size()) && h < int(post_[b].size()) - 1; ++h)
      hyps_[h].mass = 0.99 * hyps_[h].mass + 0.01 * post_[b][h];
  }
  pending_shift_ = shift_sum / B;
  pending_valid_ = true;
  st_.belief_shift_sum += pending_shift_;
  st_.n_hyp = int(hyps_.size());
  return Status::Ok;
}

Status Learner::observe_report(const ReportFrame& r) {
  st_.chunks++;
  const bool err_valid = r.error_check_valid != 0 && is_finite(r.error_excess_z);
  const bool err_passed = err_valid && double(r.error_excess_z) > p_.error_z_threshold;
  last_eval_ = evaluate_surprise(float(pending_shift_), pending_valid_, err_valid, err_passed);
  if (err_valid) st_.gate_valid++;
  if (err_passed) st_.error_passed++;
  if (last_eval_.flags & kSurpriseGatePassed) st_.gate_passed++;
  st_.gated_sum += last_eval_.gated;
  pending_valid_ = false;
  return Status::Ok;
}

Status Learner::compute_knobs(const ClockStamp& now, KnobFrame* out) {
  *out = neutral_knobs(now, std::uint32_t(++knob_seq_));
  set_surprise(*out, last_eval_);
  const double s = std::min(double(last_eval_.gated), p_.surprise_cap);
  if (s > 0) {
    out->lr_gain = float(1.0 + p_.lr_gain_per_surprise * s);
    out->layer[0].latch_write_thr_offset = float(-p_.thr_offset_per_surprise * s);
    out->layer[0].anchor_salience_boost = float(p_.sal_boost_per_surprise * s);
  }
  out->layer_mode = static_cast<std::uint32_t>(LayerMode::GlobalOnly);
  return Status::Ok;
}

Status Learner::collect_anchor_writes(AnchorWriteItem*, std::uint32_t, std::uint32_t* n_out) {
  *n_out = 0;  // the core cannot yet encode learner-supplied payloads (open decision D-S7)
  return Status::Ok;
}

int Learner::categorize(const std::vector<std::int32_t>& toks) const {
  if (hyps_.empty()) return -1;
  int best = -1;
  double bl = -1e300;
  for (int h = 0; h < int(hyps_.size()); ++h) {
    double l = 0;
    int prev = -1;
    for (auto c : toks) {
      l += logp(&hyps_[h], prev, c);
      prev = c;
    }
    if (l > bl) {
      bl = l;
      best = hyps_[h].id;
    }
  }
  return best;
}

Status Learner::observe_episode(const EpisodeRecordView& rec) {
  if (!rec.header) return Status::BadSize;
  st_.episodes_seen++;
  Item it;
  it.hdr = *rec.header;
  const std::uint32_t n = std::min<std::uint32_t>(rec.header->n_tokens, std::uint32_t(p_.max_episode_tokens));
  it.tokens.assign(rec.tokens, rec.tokens + n);
  it.hdr.n_tokens = n;
  it.category = categorize(it.tokens);
  it.S = p_.S_init;
  it.D = p_.D0;
  it.last_tick = now_tick_;
  if (int(store_.size()) >= p_.max_episodes) {  // evict the best-retained item (least in need of practice)
    auto victim = store_.begin();
    double best = -1;
    for (auto itr = store_.begin(); itr != store_.end(); ++itr) {
      const double R = retrievability(double(now_tick_ - itr->second.last_tick), itr->second.S);
      if (R > best) {
        best = R;
        victim = itr;
      }
    }
    store_.erase(victim);
  }
  store_[it.hdr.episode_id] = std::move(it);
  st_.n_episodes = int(store_.size());
  return Status::Ok;
}

Status Learner::get_episode(std::uint64_t id, EpisodeRecordView* out) {
  auto itr = store_.find(id);
  if (itr == store_.end()) return Status::NotFound;
  out->header = &itr->second.hdr;
  out->tokens = itr->second.tokens.data();
  out->state_summary = nullptr;
  return Status::Ok;
}

double Learner::retrievability(double dt, double S) const {
  // R(dt, S) = (1 + F dt / S)^(-C),  F = R_target^(-1/C) - 1  so that R(S, S) = R_target
  const double F = std::pow(p_.R_target, -1.0 / p_.C) - 1.0;
  return std::pow(1.0 + F * std::max(0.0, dt) / std::max(S, 1e-9), -p_.C);
}

int Learner::grade(double loss, double last_loss, double ref_loss) const {
  if (ref_loss <= 0) return 3;  // first test of an item: no reference yet (convention)
  if (last_loss > 0 && loss > last_loss * (1.0 + p_.fail_margin)) return 1;
  const double rho = std::clamp(loss / ref_loss, 0.0, 1.0);  // recall strain: fraction of the first-test loss left
  if (rho > p_.strain_hi) return 2;
  if (rho > p_.strain_lo) return 3;
  return 4;
}

void Learner::update_memory(double& D, double& S, int g, double R) const {
  const double Dn = std::clamp(D - p_.alpha_d * (g - 3) + p_.gamma_d * (p_.D0 - D), 1.0, 10.0);
  if (g >= 2) {
    const double m = g == 2 ? p_.m_hard : (g == 3 ? p_.m_good : p_.m_easy);
    S = S * (1.0 + p_.alpha_s * (11.0 - Dn) * std::pow(S, -p_.beta_s) * (std::exp(p_.kappa_s * (1.0 - R)) - 1.0) * m);
  } else {
    S = std::max(p_.S_min, p_.lambda_f * std::pow(Dn, -p_.beta_f) * std::pow(S, p_.zeta) * std::exp(p_.kappa_f * (1.0 - R)));
  }
  D = Dn;
}

Status Learner::next_practice_batch(const ClockStamp& now, std::uint32_t max_items, ScheduleItem* items,
                                    PracticeBatchHeader* hdr) {
  now_tick_ = now.chunk_tick;
  *hdr = PracticeBatchHeader{};
  hdr->batch_id = next_batch_id_++;
  hdr->created_tick = now.token_tick;
  hdr->phase = static_cast<std::uint32_t>(Phase::Consolidation);
  if (mode_ != PlugMode::ClosedLoop && mode_ != PlugMode::OpenLoop) return Status::Ok;
  struct Cand {
    std::uint64_t id;
    int cat;
    double base;
    double R;
  };
  std::vector<Cand> due;
  double mean_err = 0, mean_comp = 0;
  int ne = 0;
  for (auto& kv : store_) {
    const double e = kv.second.last_loss > 0 ? kv.second.last_loss : double(kv.second.hdr.nll_mean);
    mean_err += e;
    ++ne;
  }
  mean_err = ne ? mean_err / ne : 1.0;
  for (auto& kv : competence_) mean_comp += kv.second;
  mean_comp = competence_.empty() ? 1.0 : mean_comp / double(competence_.size());
  for (auto& kv : store_) {
    const Item& it = kv.second;
    const double R = retrievability(double(now_tick_ - it.last_tick), it.S);
    if (R > p_.R_target) continue;  // not due yet
    const double e = (it.last_loss > 0 ? it.last_loss : double(it.hdr.nll_mean)) / std::max(mean_err, 1e-9);
    auto cit = competence_.find(it.category);
    const double comp = cit == competence_.end() ? 1.0 : cit->second / std::max(mean_comp, 1e-9);
    due.push_back({kv.first, it.category, (1.0 - R) + p_.lambda_err * e + p_.lambda_comp * comp, R});
  }
  std::vector<int> cats;
  std::vector<bool> used(due.size(), false);
  std::uint32_t n = 0;
  while (n < max_items) {
    int best = -1;
    double bs = -1e300;
    for (std::size_t i = 0; i < due.size(); ++i) {
      if (used[i]) continue;
      int same = 0;
      for (int c : cats) same += (c == due[i].cat);
      const double I = due[i].base - (cats.empty() ? 0.0 : p_.lambda_int * double(same) / double(cats.size()));
      if (I > bs) {
        bs = I;
        best = int(i);
      }
    }
    if (best < 0) break;
    used[best] = true;
    cats.push_back(due[best].cat);
    ScheduleItem& si = items[n++];
    si = ScheduleItem{};
    si.item_id = next_item_id_++;
    si.episode_id = due[best].id;
    si.schema_id = due[best].cat >= 0 ? std::uint64_t(due[best].cat) + 1 : 0;
    si.due_tick = now.token_tick;
    si.kind = static_cast<std::uint32_t>(ScheduleKind::Practice);
    si.category_id = std::uint32_t(due[best].cat + 1);
    si.priority = float(bs);
    item_to_episode_[si.item_id] = si.episode_id;
  }
  hdr->n_items = n;
  return Status::Ok;
}

Status Learner::observe_practice_results(const PracticeResult* res, std::uint32_t n) {
  for (std::uint32_t i = 0; i < n; ++i) {
    auto m = item_to_episode_.find(res[i].item_id);
    if (m == item_to_episode_.end()) continue;
    auto itr = store_.find(m->second);
    item_to_episode_.erase(m);
    if (itr == store_.end()) continue;
    Item& it = itr->second;
    const double loss = res[i].loss;
    const double R = retrievability(double(now_tick_ - it.last_tick), it.S);
    const int g = grade(loss, it.last_loss, it.ref_loss);
    if (it.ref_loss <= 0) it.ref_loss = loss;
    update_memory(it.D, it.S, g, R);
    it.last_loss = loss;
    it.last_tick = now_tick_;
    it.reviews++;
    if (g == 1) it.lapses++;
    st_.grades[g]++;
    st_.practice_items++;
    auto c = competence_.find(it.category);
    if (c == competence_.end())
      competence_[it.category] = loss;
    else
      c->second = 0.9 * c->second + 0.1 * loss;
  }
  return Status::Ok;
}

double Learner::schema_loglik(const std::vector<std::vector<int>>& succ, const std::vector<int>& toks) {
  // schema as a predictor: 0.9 of the mass on listed successors, 0.1 spread over the rest; uniform if none listed
  double l = 0;
  for (std::size_t i = 1; i < toks.size(); ++i) {
    const auto& s = succ[toks[i - 1]];
    if (s.empty()) {
      l += std::log(1.0 / 256);
      continue;
    }
    const bool in = std::find(s.begin(), s.end(), toks[i]) != s.end();
    l += in ? std::log(0.9 / double(s.size())) : std::log(0.1 / double(256 - s.size()));
  }
  return l;
}

Status Learner::consolidate(const ClockStamp& now) {
  const int V = p_.vocab;
  std::map<int, std::vector<const Item*>> by_cat;
  for (auto& kv : store_)
    if (kv.second.category >= 0) by_cat[kv.second.category].push_back(&kv.second);
  for (auto& kv : by_cat) {
    auto& items = kv.second;
    if (int(items.size()) < p_.schema_support) continue;
    std::sort(items.begin(), items.end(),
              [](const Item* a, const Item* b) { return a->hdr.episode_id > b->hdr.episode_id; });
    items.resize(p_.schema_support);
    // anti-unification: keep only the edges present in EVERY supporting episode (min_support_ratio = 1.0)
    std::set<std::pair<int, int>> common;
    for (std::size_t k = 0; k < items.size(); ++k) {
      std::map<int, std::map<int, int>> cnt;
      for (std::size_t i = 1; i < items[k]->tokens.size(); ++i) cnt[items[k]->tokens[i - 1]][items[k]->tokens[i]]++;
      std::set<std::pair<int, int>> edges;
      for (auto& a : cnt) {
        std::vector<std::pair<int, int>> v;
        for (auto& b : a.second)
          if (b.second >= p_.schema_min_count) v.push_back({b.second, b.first});
        std::sort(v.rbegin(), v.rend());
        for (int j = 0; j < int(v.size()) && j < p_.schema_topk; ++j) edges.insert({a.first, v[j].second});
      }
      if (k == 0)
        common = edges;
      else {
        std::set<std::pair<int, int>> keep;
        for (auto& e : common)
          if (edges.count(e)) keep.insert(e);
        common.swap(keep);
      }
    }
    st_.schema_edges_before_probe += long(common.size());
    // counterfactual do-probes: do(remove edge) and keep the edge only if the schema explains the most recent
    // episode worse without it (load-bearing), as in score_counterfactual_probes of the PDF
    std::vector<std::vector<int>> succ(V);
    for (auto& e : common) succ[e.first].push_back(e.second);
    std::vector<int> probe(items[0]->tokens.begin(), items[0]->tokens.end());
    const double full = schema_loglik(succ, probe);
    std::vector<std::pair<int, int>> kept;
    for (auto& e : common) {
      auto& s = succ[e.first];
      auto pos = std::find(s.begin(), s.end(), e.second);
      s.erase(pos);
      const double without = schema_loglik(succ, probe);
      s.push_back(e.second);
      if (full - without > p_.probe_eps) kept.push_back(e);
    }
    st_.schema_edges_after_probe += long(kept.size());
    RelGraph g;
    g.rel_name = {"next"};
    std::map<int, int> node_of;
    for (auto& e : kept)
      for (int x : {e.first, e.second})
        if (!node_of.count(x)) {
          node_of[x] = int(g.node_id.size());
          char buf[8];
          std::snprintf(buf, sizeof(buf), "b%02x", x);
          g.node_id.push_back(buf);
          g.node_kind.push_back("byte");
        }
    for (auto& e : kept) g.edges.push_back({node_of[e.first], 0, node_of[e.second]});
    Schema sc;
    sc.blob = csr_export(g);
    sc.hdr.schema_id = std::uint64_t(kv.first) + 1;
    auto old = schemas_.find(sc.hdr.schema_id);
    sc.hdr.created_tick = old == schemas_.end() ? now.token_tick : old->second.hdr.created_tick;
    sc.hdr.last_review_tick = now.token_tick;
    sc.hdr.n_vars = std::uint32_t(g.node_id.size());
    sc.hdr.csr_blob_bytes = std::uint32_t(sc.blob.size());
    sc.hdr.support = std::uint32_t(items.size());
    double S = 0, D = 0;
    std::uint32_t fails = 0;
    for (auto* it : items) {
      S += it->S;
      D += it->D;
      fails += std::uint32_t(it->lapses);
    }
    sc.hdr.failures = fails;
    sc.hdr.stability_S = float(S / items.size());
    sc.hdr.difficulty_D = float(D / items.size());
    sc.hdr.domain_mask = 1;
    schemas_[sc.hdr.schema_id] = std::move(sc);
  }
  st_.schemas = long(schemas_.size());
  return Status::Ok;
}

Status Learner::get_schema(std::uint64_t id, SchemaRecordView* out) {
  auto itr = schemas_.find(id);
  if (itr == schemas_.end()) return Status::NotFound;
  out->header = &itr->second.hdr;
  out->csr_blob = itr->second.blob.data();
  out->preconds = nullptr;
  out->ops = nullptr;
  return Status::Ok;
}

}  // namespace elmd
