#include "elmd/core_plug.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace elmd {

CorePlug::CorePlug(CoreModel& m, const CorePlugParams& p) : m_(m), p_(p) {}

Status CorePlug::configure(const CoreConfig& cfg) {
  cfg_ = cfg;
  if (cfg_.n_layers != std::uint32_t(m_.hyper().L)) return Status::BadSize;
  const int B = cfg_.batch_streams == 0 ? 1 : int(cfg_.batch_streams);
  chunk_tokens_ = effective_chunk_tokens(cfg_.chunk_tokens);
  if (cfg_.mode <= 2) mode_ = PlugMode(cfg_.mode);
  main_ = m_.new_state(B);
  ep_tok_.assign(B, {});
  ep_loss_.assign(B, 0.0);
  ep_max_.assign(B, 0.0);
  return Status::Ok;
}

Status CorePlug::set_mode(PlugMode mode) {
  mode_ = mode;
  return Status::Ok;
}
Status CorePlug::set_chunk_tokens(std::uint32_t n) {
  chunk_tokens_ = effective_chunk_tokens(n);
  return Status::Ok;
}
Status CorePlug::begin_episode(std::uint64_t, const ClockStamp&) { return Status::Ok; }

Status CorePlug::apply_knobs(const KnobFrame& k) {
  CoreRuntimeKnobs rk;  // neutral
  lr_gain_ = 1.0;
  learn_enable_ = true;
  if (mode_ != PlugMode::Off && k.mode != static_cast<std::uint32_t>(PlugMode::Off)) {
    const bool global = k.layer_mode == static_cast<std::uint32_t>(LayerMode::GlobalOnly);
    for (int l = 0; l < m_.hyper().L; ++l) {
      const LayerKnobs& lk = k.layer[global ? 0 : l];
      rk.thr_offset[l] = lk.latch_write_thr_offset;
      rk.sal_boost[l] = lk.anchor_salience_boost;
      rk.refr_scale[l] = lk.refractory_scale;
      rk.decay_scale[l] = lk.decay_timescale_scale;
    }
    rk.write_enable = k.write_enable != 0;
    rk.surprise = (k.surprise_flags & kSurpriseGatePassed) != 0;  // gate v1: allows surprise_M extra anchor writes
    learn_enable_ = k.learn_enable != 0;
    lr_gain_ = k.lr_gain;
    // third_factor and exploration_temp: not used by this core yet (no eligibility traces / no sampling in training)
  }
  m_.knobs = rk;
  return Status::Ok;
}

Status CorePlug::process_chunk(const TokenChunk& chunk, ReportFrame* r) {
  if (!main_) return Status::InternalError;
  const int B = static_cast<CoreState&>(*main_).B;
  if (chunk.n_tokens % std::uint32_t(B)) return Status::BadSize;
  const int T = int(chunk.n_tokens) / B;
  const auto t0 = std::chrono::steady_clock::now();
  const bool train = chunk.targets && learn_enable_ && chunk.stamp.phase != static_cast<std::uint32_t>(Phase::Eval);
  per_tok_.assign(chunk.n_tokens, 0.f);
  std::vector<int> tgt(chunk.n_tokens, -1);
  if (chunk.targets) std::copy(chunk.targets, chunk.targets + chunk.n_tokens, tgt.begin());
  if (train) m_.params().zero_grad();
  const double loss = m_.run(chunk.tokens, tgt.data(), B, T, *main_, train, per_tok_.data());
  double gn = 0;
  std::uint32_t nan_inf = 0;
  if (train) {
    gn = m_.params().grad_norm();
    if (!std::isfinite(gn)) {
      ++nan_inf;
    } else {
      if (gn > p_.clip) m_.params().scale_grad(p_.clip / gn);
      opt_.step(m_.params(), lr_ * lr_gain_);
    }
  }
  int nvalid = 0;
  double mx = 0;
  for (std::uint32_t i = 0; i < chunk.n_tokens; ++i)
    if (tgt[i] >= 0) {
      ++nvalid;
      mx = std::max(mx, double(per_tok_[i]));
    }
  const double nll = nvalid ? loss / nvalid : 0.0;
  if (!std::isfinite(nll)) ++nan_inf;
  tokens_seen_ += chunk.n_tokens;
  // episodes: stream b's story ends when its input token is the separator
  for (int b = 0; b < B; ++b)
    for (int t = 0; t < T; ++t) {
      const std::size_t i = std::size_t(b) * T + t;
      const int x = chunk.tokens[i];
      if (x == p_.sep_token) {
        if (!ep_tok_[b].empty()) {
          Episode e;
          e.tokens = std::move(ep_tok_[b]);
          e.hdr.episode_id = next_episode_id_++;
          e.hdr.start_token_tick = std::uint64_t(chunk.stamp.token_tick);
          e.hdr.n_tokens = std::uint32_t(e.tokens.size());
          e.hdr.nll_mean = float(ep_loss_[b] / double(e.tokens.size()));
          e.hdr.nll_max = float(ep_max_[b]);
          const double sd = std::sqrt(std::max(var_, 1e-12));
          e.hdr.error_excess_z = nchunks_ > p_.baseline_warmup ? float((e.hdr.nll_mean - ema_) / sd) : 0.f;
          finished_.push_back(std::move(e));
        }
        ep_tok_[b].clear();
        ep_loss_[b] = 0;
        ep_max_[b] = 0;
        continue;
      }
      if (int(ep_tok_[b].size()) < p_.max_episode_tokens) ep_tok_[b].push_back(x);
      ep_loss_[b] += per_tok_[i];
      ep_max_[b] = std::max(ep_max_[b], double(per_tok_[i]));
    }
  // report, error check against the running baseline (computed BEFORE folding this chunk in)
  *r = ReportFrame{};
  r->header = make_header(MsgType::Report, std::uint32_t(sizeof(ReportFrame) - sizeof(ElmdHeader)), report_seq_++, chunk.stamp);
  r->n_layers = std::uint32_t(m_.hyper().L);
  r->n_tokens = chunk.n_tokens;
  r->nll_mean = float(nll);
  r->nll_max = float(mx);
  r->nll_baseline_ema = float(ema_);
  const bool valid = nchunks_ >= p_.baseline_warmup;
  r->error_check_valid = valid ? 1u : 0u;
  r->error_excess_z = valid ? float((nll - ema_) / std::sqrt(std::max(var_, 1e-12))) : 0.f;
  if (nchunks_ == 0) {
    ema_ = nll;
    var_ = 0;
  } else {
    const double d = nll - ema_;
    ema_ += p_.baseline_alpha * d;
    var_ = (1 - p_.baseline_alpha) * (var_ + p_.baseline_alpha * d * d);
  }
  ++nchunks_;
  r->nan_inf_count = nan_inf;
  r->anchor_requests_rejected = rejected_;
  rejected_ = 0;
  if (m_.knobs.surprise) ++surprise_chunks_;
  r->status_flags = mode_ == PlugMode::Off ? kStatusBaselineMode : 0u;
  if (nan_inf) r->status_flags |= kStatusNonFinite;
  r->peak_state_bytes = std::uint64_t(main_->bytes());
  for (int l = 0; l < m_.hyper().L; ++l) {
    const CoreLayerStats& s = m_.last_stats[l];
    LayerReport& lr = r->layer[l];
    lr.latch_sat_frac = float(s.latch_sat);
    lr.latch_flip_rate = float(s.flips);
    lr.refrac_mean = float(s.refrac_mean);
    lr.gate_fire_frac = float(s.fire_frac);
    lr.anchor_fill_frac = float(s.anchor_fill);
    lr.clamp_frac = float(s.clamp_frac);
    lr.grad_norm = float(gn);
    lr.anchor_writes = std::uint32_t(s.writes);
    lr.anchor_evictions = std::uint32_t(s.evictions);
    anchor_writes_total_ += s.writes;
    gate_candidates_ += s.candidates;
    gate_budget_dropped_ += s.budget_dropped;
    gate_novelty_rejected_ += s.novelty_rejected;
    gate_replace_skipped_ += s.replace_skipped;
    gate_evictions_ += s.evictions;
    oow_mass_ += s.oow_mass;
    oow_entries_ += s.oow_entries;
    oow_benefit_nats_ += -s.oow_domega_sum * double(nvalid);  // first-order loss reduction, summed over tokens
    credit_applied_ += s.credit_applied;
  }
  r->step_time_us = std::uint32_t(
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
  return Status::Ok;
}

Status CorePlug::end_episode(EpisodeRecordView* rec) {
  if (finished_.empty()) return Status::NotFound;
  held_ = std::move(finished_.front());
  finished_.pop_front();
  rec->header = &held_.hdr;
  rec->tokens = held_.tokens.data();
  rec->state_summary = nullptr;
  return Status::Ok;
}

Status CorePlug::snapshot_anchors(std::uint32_t layer, AnchorSnapshotView* out) {
  if (!main_ || layer >= std::uint32_t(m_.hyper().L)) return Status::OutOfRange;
  const CoreLayerState& s = static_cast<CoreState&>(*main_).layers[layer];
  const CoreHyper& h = m_.hyper();
  const std::size_t n = std::size_t(h.H) * h.A * h.Dh;  // stream 0
  snap_k_.assign(s.anc_k.begin(), s.anc_k.begin() + n);
  snap_v_.assign(s.anc_v.begin(), s.anc_v.begin() + n);
  snap_sal_.assign(std::size_t(h.A), 0.f);
  snap_age_.assign(std::size_t(h.A), 0u);
  std::uint32_t nv = 0;
  const long long now = static_cast<CoreState&>(*main_).tglob[0];
  for (int a = 0; a < h.A; ++a) {  // per-slot summary over heads: max salience, min age
    float sal = 0;
    long long age = -1;
    for (int hh = 0; hh < h.H; ++hh) {
      const std::size_t i = std::size_t(hh) * h.A + a;
      if (!s.anc_valid[i]) continue;
      ++nv;
      sal = std::max(sal, float(s.anc_sal[i]));
      const long long ag = (now - s.anc_time[i]) / std::max(1, int(chunk_tokens_));
      age = age < 0 ? ag : std::min(age, ag);
    }
    snap_sal_[a] = sal;
    snap_age_[a] = std::uint32_t(std::max(0LL, age));
  }
  snap_hdr_ = AnchorSnapshotHeader{};
  snap_hdr_.layer = layer;
  snap_hdr_.n_heads = std::uint32_t(h.H);
  snap_hdr_.n_slots = std::uint32_t(h.A);
  snap_hdr_.head_dim = std::uint32_t(h.Dh);
  snap_hdr_.dtype = static_cast<std::uint32_t>(DType::F32);
  snap_hdr_.n_valid = nv;
  out->header = &snap_hdr_;
  out->k = snap_k_.data();
  out->v = snap_v_.data();
  out->salience = snap_sal_.data();
  out->age_chunks = snap_age_.data();
  return Status::Ok;
}

Status CorePlug::submit_anchor_write(const AnchorWriteItem&) {
  ++rejected_;
  return Status::Unsupported;
}

Status CorePlug::train_on(const PracticeBatchView& batch, IEpisodeStore& store, PracticeResult* out,
                          std::uint32_t cap, std::uint32_t* n_out) {
  *n_out = 0;
  if (!batch.header || batch.header->n_items == 0) return Status::Ok;
  const int T = int(chunk_tokens_);
  const int Bi = int(std::min(batch.header->n_items, cap));
  std::vector<int> tok(std::size_t(Bi) * T, 0), tgt(std::size_t(Bi) * T, -1);
  for (int i = 0; i < Bi; ++i) {
    EpisodeRecordView ev{};
    if (store.get_episode(batch.items[i].episode_id, &ev) != Status::Ok) continue;
    const int n = int(ev.header->n_tokens);
    for (int t = 0; t < T && t < n; ++t) {  // practice = recall the opening of the story from a fresh state
      tok[std::size_t(i) * T + t] = ev.tokens[t];
      tgt[std::size_t(i) * T + t] = (t + 1 < n) ? ev.tokens[t + 1] : p_.sep_token;
    }
  }
  auto scratch = m_.new_state(Bi);
  std::vector<float> pl(std::size_t(Bi) * T, 0.f);
  const bool train = learn_enable_;
  if (train) m_.params().zero_grad();
  m_.run(tok.data(), tgt.data(), Bi, T, *scratch, train, pl.data());  // loss measured before the update (test first)
  if (train) {
    const double gn = m_.params().grad_norm();
    if (std::isfinite(gn)) {
      if (gn > p_.clip) m_.params().scale_grad(p_.clip / gn);
      opt_.step(m_.params(), lr_ * lr_gain_);
    }
  }
  for (int i = 0; i < Bi; ++i) {
    double s = 0;
    int n = 0, ok = 0;
    for (int t = 0; t < T; ++t)
      if (tgt[std::size_t(i) * T + t] >= 0) {
        const double l = pl[std::size_t(i) * T + t];
        s += l;
        ++n;
        ok += l < std::log(2.0) ? 1 : 0;  // "recalled" = target given probability above 1/2 (a labelled choice)
      }
    PracticeResult& pr = out[i];
    pr = PracticeResult{};
    pr.item_id = batch.items[i].item_id;
    pr.loss = float(n ? s / n : 0.0);
    pr.error = pr.loss;
    pr.recall_fraction = float(n ? double(ok) / n : 0.0);
    pr.n_tokens = std::uint32_t(n);
  }
  replay_tokens_ += std::int64_t(Bi) * T;
  *n_out = std::uint32_t(Bi);
  return Status::Ok;
}

Status CorePlug::reset() {
  if (main_) main_ = m_.new_state(static_cast<CoreState&>(*main_).B);
  finished_.clear();
  return Status::Ok;
}

}  // namespace elmd
