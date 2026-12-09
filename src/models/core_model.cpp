#include "elmd/core_model.hpp"

#include <algorithm>
#include <climits>
#include <cstring>
#include <stdexcept>

#include "elmd/scan_math.hpp"

namespace elmd {
using nn::real;

namespace {
constexpr int kEmpty = INT_MIN;
}

struct CoreModel::Cache {
  int B = 0, T = 0;
  std::vector<real> X, N1, inv1, P, gam, zr, zi, zr0, zi0, wave, WP, LW, mraw, mpost, m0, Sm, sal, eff, fired, rt, r0,
      attn, probs, bank_k, bank_v, gate, hmid, N2, inv2, Hpre, Hact, MO, Y, Ws;
  std::vector<int> codes, nent;
  std::vector<unsigned char> eanc;  // per attention entry: 1 = anchor written in this chunk
  std::vector<real> wrote;          // [BT][H] 1 if this (token, head) was written as an anchor
  std::vector<long long> bank_time; // [B][H][A] pre-chunk write time of each bank anchor
  std::vector<real> bank_z, bank_g; // pre-chunk eligibility copies (gate_signal 1)
  std::vector<long long> tg0_;      // global position of each stream's first token in this chunk
  real inv_tau = 1, thr = 0, gain = 0;
  // top-level (used only in caches_[L])
  std::vector<real> Nf, invf, logits, dlogits;
  std::vector<int> tok;
};

double CoreState::bytes() const {
  double b = 0;
  for (auto& L : layers) {
    b += sizeof(real) * double(L.zr.size() + L.zi.size() + L.m.size() + L.r.size() + L.win_k.size() + L.win_v.size() +
                               L.anc_k.size() + L.anc_v.size() + L.anc_sal.size());
    b += sizeof(long long) * double(L.win_pos.size() + L.anc_time.size()) + double(L.anc_valid.size());
  }
  return b + sizeof(long long) * double(tglob.size());
}

CoreModel::CoreModel(const CoreHyper& h, std::uint64_t seed) : h_(h) {
  if (h_.H * h_.Dh != h_.D) throw std::runtime_error("CoreHyper: H*Dh must equal D");
  if (h_.L > int(kMaxLayers)) throw std::runtime_error("CoreHyper: too many layers");
  const int D = h_.D, H = h_.H;
  HM_ = h_.H * h_.M;
  E_ = h_.W + h_.A;
  oU_ = 0;
  oG_ = HM_;
  oP_ = 2 * HM_;
  oPsi_ = 3 * HM_;
  oLd_ = 4 * HM_;
  oS_ = oLd_ + D;
  oQ_ = oS_ + H;
  oK_ = oQ_ + D;
  oV_ = oK_ + D;
  Nin_ = oV_ + D;
  nn::Rng rng(seed);
  emb_ = &ps_.add("emb", h_.V, D, false);
  nn::init_normal(*emb_, rng, 1.0);
  const double sD = 1.0 / std::sqrt(double(D));
  const double outscale = 1.0 / std::sqrt(2.0 * h_.L);
  for (int l = 0; l < h_.L; ++l) {
    const std::string pre = "L" + std::to_string(l) + ".";
    LayerP p{};
    p.g1 = &ps_.add(pre + "g1", 1, D, false);
    nn::init_const(*p.g1, 1.0);
    p.Win = &ps_.add(pre + "Win", D, Nin_, true);
    nn::init_normal(*p.Win, rng, sD);
    // gamma / phase columns start small so the recurrence begins near its (LRU-style) bias values
    for (int d = 0; d < D; ++d)
      for (int j = 0; j < 2 * HM_; ++j) p.Win->w[std::size_t(d) * Nin_ + oG_ + j] *= real(0.1);
    p.bin = &ps_.add(pre + "bin", 1, Nin_, false);
    for (int j = 0; j < HM_; ++j) {
      const double r = h_.gamma_rmin + (h_.gamma_rmax - h_.gamma_rmin) * rng.uniform();
      p.bin->w[oG_ + j] = real(std::log(r / (1.0 - r)));
      p.bin->w[oP_ + j] = real(h_.phase_max * rng.uniform());
    }
    p.Wwo = &ps_.add(pre + "Wwo", HM_, D, true);
    nn::init_normal(*p.Wwo, rng, 1.0 / std::sqrt(double(HM_)));
    p.Wlw = &ps_.add(pre + "Wlw", D, D, true);
    nn::init_normal(*p.Wlw, rng, sD);
    p.Wo = &ps_.add(pre + "Wo", D, D, true);
    nn::init_normal(*p.Wo, rng, sD * outscale);
    p.Wlo = &ps_.add(pre + "Wlo", D, D, true);
    nn::init_normal(*p.Wlo, rng, sD * outscale);
    p.g2 = &ps_.add(pre + "g2", 1, D, false);
    nn::init_const(*p.g2, 1.0);
    p.W1 = &ps_.add(pre + "W1", D, h_.F, true);
    nn::init_normal(*p.W1, rng, sD);
    p.b1 = &ps_.add(pre + "b1", 1, h_.F, false);
    p.W2 = &ps_.add(pre + "W2", h_.F, D, true);
    nn::init_normal(*p.W2, rng, outscale / std::sqrt(double(h_.F)));
    p.b2 = &ps_.add(pre + "b2", 1, D, false);
    lp_.push_back(p);
  }
  gf_ = &ps_.add("gf", 1, D, false);
  nn::init_const(*gf_, 1.0);
  Wout_ = &ps_.add("Wout", D, h_.V, true);
  nn::init_normal(*Wout_, rng, sD);
  bout_ = &ps_.add("bout", 1, h_.V, false);
  // ALiBi head slopes (Press et al. 2022, arXiv:2108.12409): 2^(-8(h+1)/H)
  for (int hh = 0; hh < H; ++hh) slope_.push_back(std::pow(2.0, -8.0 * (hh + 1) / H));
  for (int l = 0; l <= h_.L; ++l) caches_.push_back(std::make_unique<Cache>());
  last_stats.resize(h_.L);
}

CoreModel::~CoreModel() = default;

double CoreModel::debug_salience(int l, std::size_t row, int h) const {
  return double(caches_[std::size_t(l)]->sal[row * std::size_t(h_.H) + std::size_t(h)]);
}

std::unique_ptr<ModelState> CoreModel::new_state(int B) const {
  auto st = std::make_unique<CoreState>();
  st->B = B;
  st->tglob.assign(B, 0);
  const int D = h_.D, H = h_.H, Dh = h_.Dh, W = h_.W, A = h_.A;
  for (int l = 0; l < h_.L; ++l) {
    CoreLayerState s;
    s.zr.assign(std::size_t(B) * HM_, 0);
    s.zi.assign(std::size_t(B) * HM_, 0);
    s.m.assign(std::size_t(B) * D, 0);
    s.r.assign(std::size_t(B) * H, 0);
    s.win_k.assign(std::size_t(B) * H * W * Dh, 0);
    s.win_v.assign(std::size_t(B) * H * W * Dh, 0);
    s.win_pos.assign(std::size_t(B) * W, -1);
    s.anc_k.assign(std::size_t(B) * H * A * Dh, 0);
    s.anc_v.assign(std::size_t(B) * H * A * Dh, 0);
    s.anc_sal.assign(std::size_t(B) * H * A, 0);
    s.anc_time.assign(std::size_t(B) * H * A, -1);
    s.anc_valid.assign(std::size_t(B) * H * A, 0);
    if (h_.gate_learned && h_.gate_signal == 1) {
      s.anc_z.assign(std::size_t(B) * H * A * D, 0);
      s.anc_g.assign(std::size_t(B) * H * A, 0);
    }
    st->layers.push_back(std::move(s));
  }
  return st;
}

static void rs(std::vector<real>& v, std::size_t n) {
  if (v.size() != n) v.assign(n, real(0));
}

void CoreModel::layer_fwd(int l, Cache& c, CoreLayerState& s, const std::vector<long long>& tg0, int B, int T) {
  const int D = h_.D, H = h_.H, Dh = h_.Dh, W = h_.W, A = h_.A, HM = HM_, E = E_, Nin = Nin_, F = h_.F;
  const int BT = B * T;
  LayerP& p = lp_[l];
  rs(c.N1, std::size_t(BT) * D);
  rs(c.inv1, BT);
  rs(c.P, std::size_t(BT) * Nin);
  rs(c.gam, std::size_t(BT) * HM);
  rs(c.zr, std::size_t(BT) * HM);
  rs(c.zi, std::size_t(BT) * HM);
  rs(c.wave, std::size_t(BT) * HM);
  rs(c.WP, std::size_t(BT) * D);
  rs(c.LW, std::size_t(BT) * D);
  rs(c.mraw, std::size_t(BT) * D);
  rs(c.mpost, std::size_t(BT) * D);
  rs(c.Sm, std::size_t(BT) * H);
  rs(c.sal, std::size_t(BT) * H);
  rs(c.eff, std::size_t(BT) * H);
  rs(c.fired, std::size_t(BT) * H);
  rs(c.rt, std::size_t(BT) * H);
  rs(c.attn, std::size_t(BT) * D);
  rs(c.probs, std::size_t(BT) * H * E);
  if (c.codes.size() != std::size_t(BT) * H * E) c.codes.assign(std::size_t(BT) * H * E, 0);
  if (c.nent.size() != std::size_t(BT) * H) c.nent.assign(std::size_t(BT) * H, 0);
  c.eanc.assign(std::size_t(BT) * H * E, 0);
  c.wrote.assign(std::size_t(BT) * H, real(0));
  rs(c.bank_k, std::size_t(B) * H * E * Dh);
  rs(c.bank_v, std::size_t(B) * H * E * Dh);
  rs(c.gate, BT);
  rs(c.hmid, std::size_t(BT) * D);
  rs(c.N2, std::size_t(BT) * D);
  rs(c.inv2, BT);
  rs(c.Hpre, std::size_t(BT) * F);
  rs(c.Hact, std::size_t(BT) * F);
  rs(c.MO, std::size_t(BT) * D);
  rs(c.Y, std::size_t(BT) * D);
  rs(c.Ws, std::size_t(D) * H);

  nn::rmsnorm_fwd(BT, D, c.X.data(), *p.g1, c.N1.data(), c.inv1.data());
  nn::linear_fwd(BT, D, Nin, c.N1.data(), *p.Win, p.bin, c.P.data());

  // 1. oscillatory scan
  const real inv_tau = real(1.0 / knobs.decay_scale[l]);
  c.inv_tau = inv_tau;
  c.zr0 = s.zr;
  c.zi0 = s.zi;
#pragma omp parallel for schedule(static)
  for (int idx = 0; idx < B * HM; ++idx) {
    const int b = idx / HM, j = idx % HM;
    real zr = s.zr[idx], zi = s.zi[idx];
    for (int t = 0; t < T; ++t) {
      const std::size_t row = std::size_t(b) * T + t;
      const real* pr = &c.P[row * Nin];
      real g, w, nzr, nzi;
      scan::osc_step(pr[oG_ + j], pr[oP_ + j], pr[oU_ + j], pr[oPsi_ + j], inv_tau, zr, zi, &nzr, &nzi, &g, &w);
      zr = nzr;
      zi = nzi;
      c.zr[row * HM + j] = zr;
      c.zi[row * HM + j] = zi;
      c.gam[row * HM + j] = g;
      c.wave[row * HM + j] = w;
    }
    s.zr[idx] = zr;
    s.zi[idx] = zi;
  }
  nn::linear_fwd(BT, HM, D, c.wave.data(), *p.Wwo, nullptr, c.WP.data());
  nn::linear_fwd(BT, D, D, c.WP.data(), *p.Wlw, nullptr, c.LW.data());

  // 2. latch scan
  c.m0 = s.m;
  const real dt = real(h_.dt_latch), wa = real(h_.well_a), leak = real(h_.leak_m);
  double sat = 0, flips = 0, clampc = 0;
#pragma omp parallel for schedule(static) reduction(+ : sat, flips, clampc)
  for (int idx = 0; idx < B * D; ++idx) {
    const int b = idx / D, d = idx % D;
    real m = s.m[idx];
    for (int t = 0; t < T; ++t) {
      const std::size_t row = std::size_t(b) * T + t;
      const real drive = c.P[row * Nin + oLd_ + d] + c.LW[row * D + d];
      const real raw = scan::latch_raw(m, drive, dt, wa, leak);
      const real mn = scan::clamp11(raw);
      c.mraw[row * D + d] = raw;
      c.mpost[row * D + d] = mn;
      if (raw < real(-1) || raw > real(1)) clampc += 1;
      if ((mn > 0) != (m > 0)) flips += 1;
      if (std::fabs(double(mn)) > 0.9) sat += 1;
      m = mn;
    }
    s.m[idx] = m;
  }

  // 3. salience / refractory / window + anchors / attention scan
  for (int d = 0; d < D; ++d)
    for (int hh = 0; hh < H; ++hh) c.Ws[std::size_t(d) * H + hh] = p.Win->w[std::size_t(d) * Nin + oS_ + hh];
  nn::gemm_nn(BT, H, D, c.mpost.data(), c.Ws.data(), c.Sm.data(), false);
  const real thr = real(h_.salience_thresh + knobs.thr_offset[l]);
  const real gain = real(h_.refrac_gain * knobs.refr_scale[l]);
  const real decay = real(h_.refrac_decay), rmax = real(h_.refrac_max), ming = real(h_.min_mlp_gate);
  const real boost = real(knobs.sal_boost[l]);
  const bool wen = knobs.write_enable;
  c.thr = thr;
  c.gain = gain;
  c.r0 = s.r;
  for (int b = 0; b < B; ++b)
    for (int hh = 0; hh < H; ++hh) {
      for (int si = 0; si < W; ++si) {
        const std::size_t src = ((std::size_t(b) * H + hh) * W + si) * Dh, dst = ((std::size_t(b) * H + hh) * E + si) * Dh;
        std::memcpy(&c.bank_k[dst], &s.win_k[src], sizeof(real) * Dh);
        std::memcpy(&c.bank_v[dst], &s.win_v[src], sizeof(real) * Dh);
      }
      for (int a = 0; a < A; ++a) {
        const std::size_t src = ((std::size_t(b) * H + hh) * A + a) * Dh, dst = ((std::size_t(b) * H + hh) * E + W + a) * Dh;
        std::memcpy(&c.bank_k[dst], &s.anc_k[src], sizeof(real) * Dh);
        std::memcpy(&c.bank_v[dst], &s.anc_v[src], sizeof(real) * Dh);
      }
    }
  const bool credit = h_.gate_learned && h_.gate_signal == 1;
  c.bank_time = s.anc_time;
  c.tg0_ = tg0;
  if (credit) {
    c.bank_z = s.anc_z;
    c.bank_g = s.anc_g;
  }
  const real bscale = real(debug_bank_scale);
  const real sbeta = real(h_.surrogate_beta);
  const real scale = real(1.0 / std::sqrt(double(Dh)));
  const real wscale = real(debug_write_scale);
  const int capK = h_.budget_K < 0 ? -1 : h_.budget_K + (knobs.surprise ? h_.surprise_M : 0);
  const double ncos = h_.novelty_cos;
  long long writes = 0, evs = 0, cands = 0, bdrop = 0, nrej = 0, rskip = 0;
  double fire = 0, rsum = 0, oow_mass = 0;
  long long oow_n = 0;
#pragma omp parallel for schedule(dynamic) reduction(+ : writes, evs, fire, rsum, cands, bdrop, nrej, rskip, oow_mass, oow_n)
  for (int b = 0; b < B; ++b) {
    std::vector<int> wsrc(W), asrc(std::size_t(H) * A);
    std::vector<real> sc(E);
    std::vector<unsigned char> isanc(E);
    for (int si = 0; si < W; ++si) wsrc[si] = s.win_pos[std::size_t(b) * W + si] >= 0 ? -(1 + si) : kEmpty;
    for (int hh = 0; hh < H; ++hh)
      for (int a = 0; a < A; ++a)
        asrc[std::size_t(hh) * A + a] = s.anc_valid[(std::size_t(b) * H + hh) * A + a] ? -(1 + W + a) : kEmpty;
    // pass 1: salience, refractory, fired (does not depend on the writes)
    for (int t = 0; t < T; ++t) {
      const std::size_t row = std::size_t(b) * T + t;
      const real* pr = &c.P[row * Nin];
      real effsum = 0;
      for (int hh = 0; hh < H; ++hh) {
        const real pre = pr[oS_ + hh] + real(0.5) * c.Sm[row * H + hh];
        const real sal = scan::sigm(pre);
        const real rprev = (t == 0) ? s.r[std::size_t(b) * H + hh] : c.rt[(row - 1) * H + hh];
        real e, f, rn;
        scan::refrac_step(sal, rprev, thr, decay, gain, rmax, &e, &f, &rn);
        c.sal[row * H + hh] = sal;
        c.eff[row * H + hh] = e;
        c.fired[row * H + hh] = f;
        c.rt[row * H + hh] = rn;
        effsum += e;
        fire += double(f);
        rsum += double(rn);
      }
      c.gate[row] = ming + (real(1) - ming) * effsum / real(H);
    }
    // write selection: every fired (token, head) is a candidate; with a budget, keep the top-K by salience per head
    std::vector<unsigned char> allow(std::size_t(T) * H, 0);
    for (int hh = 0; hh < H; ++hh) {
      std::vector<std::pair<real, int>> cand;
      for (int t = 0; t < T; ++t)
        if (c.fired[(std::size_t(b) * T + t) * H + hh] > 0) cand.push_back({c.eff[(std::size_t(b) * T + t) * H + hh], t});
      cands += (long long)cand.size();
      if (capK >= 0 && int(cand.size()) > capK) {
        std::stable_sort(cand.begin(), cand.end(), [](const std::pair<real, int>& x, const std::pair<real, int>& y) {
          return x.first > y.first;  // higher salience first; earlier token wins ties (stable)
        });
        bdrop += (long long)cand.size() - capK;
        cand.resize(std::size_t(capK));
      }
      for (auto& pc : cand) allow[std::size_t(pc.second) * H + hh] = 1;
    }
    // pass 2: window write, anchor writes, attention
    for (int t = 0; t < T; ++t) {
      const std::size_t row = std::size_t(b) * T + t;
      const long long tg = tg0[b] + t;
      const real* pr = &c.P[row * Nin];
      // write current token into its circular window slot
      const int slot = int(tg % W);
      for (int hh = 0; hh < H; ++hh) {
        const std::size_t dst = ((std::size_t(b) * H + hh) * W + slot) * Dh;
        std::memcpy(&s.win_k[dst], pr + oK_ + hh * Dh, sizeof(real) * Dh);
        std::memcpy(&s.win_v[dst], pr + oV_ + hh * Dh, sizeof(real) * Dh);
      }
      s.win_pos[std::size_t(b) * W + slot] = tg;
      wsrc[slot] = t;
      // promote allowed fired heads into the anchor bank
      if (wen) {
        for (int hh = 0; hh < H; ++hh) {
          if (!allow[std::size_t(t) * H + hh]) continue;
          const std::size_t base = (std::size_t(b) * H + hh) * A;
          const real* kn = pr + oK_ + hh * Dh;
          const real cand_sal = c.eff[row * H + hh] + boost;
          if (ncos <= 1.0) {  // novelty check against the stored anchors of this head
            double nk = 0;
            for (int i = 0; i < Dh; ++i) nk += double(kn[i]) * kn[i];
            bool dup = false;
            for (int a = 0; a < A && !dup; ++a) {
              if (!s.anc_valid[base + a]) continue;
              const real* ka = &s.anc_k[(base + a) * Dh];
              double dot = 0, na = 0;
              for (int i = 0; i < Dh; ++i) {
                dot += double(kn[i]) * ka[i];
                na += double(ka[i]) * ka[i];
              }
              if (dot / std::sqrt(std::max(nk * na, 1e-30)) > ncos) dup = true;
            }
            if (dup) {
              ++nrej;
              continue;
            }
          }
          int pick = -1;
          for (int a = 0; a < A; ++a)
            if (!s.anc_valid[base + a]) {
              pick = a;
              break;
            }
          if (pick < 0) {
            if (h_.replace_policy == 1) {  // age-decayed salience; replace only a weaker anchor
              double best = 1e300;
              for (int a = 0; a < A; ++a) {
                const double age = double(tg - s.anc_time[base + a]);
                const double sc2 = double(s.anc_sal[base + a]) * std::pow(0.5, age / h_.replace_halflife);
                if (sc2 < best) {
                  best = sc2;
                  pick = a;
                }
              }
              if (double(cand_sal) <= best) {
                ++rskip;
                continue;
              }
            } else {
              pick = 0;
              for (int a = 1; a < A; ++a) {
                if (s.anc_sal[base + a] < s.anc_sal[base + pick] ||
                    (s.anc_sal[base + a] == s.anc_sal[base + pick] && s.anc_time[base + a] < s.anc_time[base + pick]))
                  pick = a;
              }
            }
            ++evs;
          }
          std::memcpy(&s.anc_k[(base + pick) * Dh], kn, sizeof(real) * Dh);
          std::memcpy(&s.anc_v[(base + pick) * Dh], pr + oV_ + hh * Dh, sizeof(real) * Dh);
          s.anc_sal[base + pick] = cand_sal;
          s.anc_time[base + pick] = tg;
          s.anc_valid[base + pick] = 1;
          asrc[std::size_t(hh) * A + pick] = t;
          c.wrote[row * H + hh] = real(1);
          if (credit) {  // write-time eligibility: pre = z . w_s + b_s, d(write)/d(pre) = surrogate * clamp' * sigmoid'
            const std::size_t ia = base + pick;
            real* z = &s.anc_z[ia * D];
            for (int d = 0; d < D; ++d) z[d] = c.N1[row * D + d] + real(0.5) * c.mpost[row * D + d];
            const real sal = c.sal[row * H + hh];
            const real rprev = (t == 0) ? c.r0[std::size_t(b) * H + hh] : c.rt[(row - 1) * H + hh];
            const real x = sal - rprev;
            const real inside = (x > real(0) && x < real(1)) ? real(1) : real(0);
            s.anc_g[ia] = h_.use_surrogate ? scan::surrogate(c.eff[row * H + hh] - thr, sbeta) * inside * sal * (real(1) - sal)
                                           : real(0);
          }
          ++writes;
        }
      }
      // attention over the bounded memory: W window slots + A anchor slots (ALiBi distance bias)
      for (int hh = 0; hh < H; ++hh) {
        const real* q = pr + oQ_ + hh * Dh;
        const std::size_t eb = (row * H + hh) * E;
        const real sl = real(slope_[hh]);
        int n = 0;
        real mx = -1e30f;
        auto keyp = [&](int code, int bankidx) -> const real* {
          return code >= 0 ? &c.P[(std::size_t(b) * T + code) * Nin + oK_ + hh * Dh]
                           : &c.bank_k[((std::size_t(b) * H + hh) * E + bankidx) * Dh];
        };
        for (int si = 0; si < W; ++si) {
          const int code = wsrc[si];
          if (code == kEmpty) continue;
          const real* k = keyp(code, -code - 1);
          real dot = 0;
          for (int i = 0; i < Dh; ++i) dot += q[i] * k[i];
          const real sv = dot * scale - sl * real(tg - s.win_pos[std::size_t(b) * W + si]);
          c.codes[eb + n] = code;
          isanc[n] = 0;
          sc[n] = sv;
          mx = std::max(mx, sv);
          ++n;
        }
        for (int a = 0; a < A; ++a) {
          const int code = asrc[std::size_t(hh) * A + a];
          if (code == kEmpty) continue;
          const real* k = keyp(code, -code - 1);
          real dot = 0;
          for (int i = 0; i < Dh; ++i) dot += q[i] * k[i];
          const real sv = dot * scale - sl * real(W);
          c.codes[eb + n] = code;
          // 1 = written in this chunk (inside the window); 2 = bank anchor outside the window; 3 = bank anchor still
          // inside the window (a duplicate of a window entry)
          if (code >= 0) isanc[n] = 1;
          else isanc[n] = (tg - c.bank_time[(std::size_t(b) * H + hh) * A + a] >= W) ? 2 : 3;
          sc[n] = sv;
          mx = std::max(mx, sv);
          ++n;
        }
        real z = 0;
        for (int i = 0; i < n; ++i) {
          sc[i] = std::exp(sc[i] - mx);
          z += sc[i];
        }
        real* out = &c.attn[row * D + hh * Dh];
        for (int i = 0; i < Dh; ++i) out[i] = 0;
        for (int i = 0; i < n; ++i) {
          const real pp = sc[i] / z;
          c.probs[eb + i] = pp;
          c.eanc[eb + i] = isanc[i];
          const int code = c.codes[eb + i];
          const real* v = code >= 0 ? &c.P[(std::size_t(b) * T + code) * Nin + oV_ + hh * Dh]
                                    : &c.bank_v[((std::size_t(b) * H + hh) * E + (-code - 1)) * Dh];
          const real pw = isanc[i] == 1 ? pp * wscale : (isanc[i] == 2 ? pp * bscale : pp);
          if (isanc[i] == 2) {
            oow_mass += double(pp);
            ++oow_n;
          }
          for (int k = 0; k < Dh; ++k) out[k] += pw * v[k];
        }
        c.nent[row * H + hh] = n;
      }
    }
    for (int hh = 0; hh < H; ++hh) s.r[std::size_t(b) * H + hh] = c.rt[(std::size_t(b) * T + T - 1) * H + hh];
  }
  long long valid = 0;
  for (unsigned char v : s.anc_valid) valid += v;
  CoreLayerStats& stt = last_stats[l];
  stt.latch_sat = sat / double(std::size_t(BT) * D);
  stt.flips = flips / double(std::size_t(B) * D);
  stt.clamp_frac = clampc / double(std::size_t(BT) * D);
  stt.fire_frac = fire / double(std::size_t(BT) * H);
  stt.refrac_mean = rsum / double(std::size_t(BT) * H);
  stt.anchor_fill = double(valid) / double(s.anc_valid.size());
  stt.writes = writes;
  stt.evictions = evs;
  stt.candidates = cands;
  stt.budget_dropped = bdrop;
  stt.novelty_rejected = nrej;
  stt.replace_skipped = rskip;
  stt.oow_mass = oow_mass;
  stt.oow_entries = oow_n;
  stt.oow_domega_sum = 0;
  stt.credit_applied = 0;

  // 4. residual mix + gated MLP
  std::vector<real> AO(std::size_t(BT) * D), LO(std::size_t(BT) * D);
  nn::linear_fwd(BT, D, D, c.attn.data(), *p.Wo, nullptr, AO.data());
  nn::linear_fwd(BT, D, D, c.mpost.data(), *p.Wlo, nullptr, LO.data());
  const real ws = real(h_.wave_scale), ls = real(h_.latch_scale);
  for (std::size_t i = 0; i < std::size_t(BT) * D; ++i) c.hmid[i] = c.X[i] + AO[i] + ws * c.WP[i] + ls * LO[i];
  nn::rmsnorm_fwd(BT, D, c.hmid.data(), *p.g2, c.N2.data(), c.inv2.data());
  nn::linear_fwd(BT, D, F, c.N2.data(), *p.W1, p.b1, c.Hpre.data());
  nn::gelu_fwd(std::size_t(BT) * F, c.Hpre.data(), c.Hact.data());
  nn::linear_fwd(BT, F, D, c.Hact.data(), *p.W2, p.b2, c.MO.data());
  for (int r = 0; r < BT; ++r)
    for (int d = 0; d < D; ++d) {
      const std::size_t i = std::size_t(r) * D + d;
      c.Y[i] = c.hmid[i] + c.gate[r] * c.MO[i];
    }
}

void CoreModel::layer_bwd(int l, Cache& c, const CoreLayerState&, int B, int T, real* dY, real* dX) {
  const int D = h_.D, H = h_.H, Dh = h_.Dh, HM = HM_, E = E_, Nin = Nin_, F = h_.F;
  const int BT = B * T;
  const std::size_t BTD = std::size_t(BT) * D;
  LayerP& p = lp_[l];
  std::vector<real> dh(dY, dY + BTD), dgate(BT), dMO(BTD), dHact(std::size_t(BT) * F), dHpre(std::size_t(BT) * F),
      dN2(BTD);
  for (int r = 0; r < BT; ++r) {
    real s = 0;
    for (int d = 0; d < D; ++d) {
      const std::size_t i = std::size_t(r) * D + d;
      s += dY[i] * c.MO[i];
      dMO[i] = c.gate[r] * dY[i];
    }
    dgate[r] = s;
  }
  nn::linear_bwd(BT, F, D, c.Hact.data(), dMO.data(), *p.W2, p.b2, dHact.data(), false);
  nn::gelu_bwd(std::size_t(BT) * F, c.Hpre.data(), dHact.data(), dHpre.data());
  nn::linear_bwd(BT, D, F, c.N2.data(), dHpre.data(), *p.W1, p.b1, dN2.data(), false);
  nn::rmsnorm_bwd(BT, D, c.hmid.data(), c.inv2.data(), dN2.data(), *p.g2, dh.data(), true);
  // dh is now d(hmid)
  std::memcpy(dX, dh.data(), sizeof(real) * BTD);  // residual path
  const real ws = real(h_.wave_scale), ls = real(h_.latch_scale);
  std::vector<real> dattn(BTD), dm_ext(BTD), dWP(BTD), dLO(BTD), dLW(BTD), dwave(std::size_t(BT) * HM),
      dP(std::size_t(BT) * Nin, real(0)), dpre_s(std::size_t(BT) * H, real(0));
  for (std::size_t i = 0; i < BTD; ++i) {
    dWP[i] = ws * dh[i];
    dLO[i] = ls * dh[i];
  }
  nn::linear_bwd(BT, D, D, c.attn.data(), dh.data(), *p.Wo, nullptr, dattn.data(), false);
  nn::linear_bwd(BT, D, D, c.mpost.data(), dLO.data(), *p.Wlo, nullptr, dm_ext.data(), false);

  // attention backward, parallel over (b, head): rows of this b, columns of this head -> no races
  const real scale = real(1.0 / std::sqrt(double(Dh)));
  const real wscale = real(debug_write_scale);
  std::vector<real> domega(std::size_t(BT) * H, real(0));  // straight-through gradient of each anchor write
  const int A = h_.A, W = h_.W;
  const real bscale = real(debug_bank_scale);
  const bool credit = h_.gate_learned && h_.gate_signal == 1;
  const long long horizon = (long long)h_.credit_horizon_chunks * T;
  std::vector<real> dbank(std::size_t(B) * H * A, real(0));    // delayed credit per bank anchor (within horizon)
  std::vector<double> oow_ds(std::size_t(B) * H, 0.0);         // diagnostic: all out-of-window uses
#pragma omp parallel for schedule(dynamic)
  for (int bh = 0; bh < B * H; ++bh) {
    const int b = bh / H, hh = bh % H;
    std::vector<real> dp(E), dq(Dh);
    for (int t = 0; t < T; ++t) {
      const std::size_t row = std::size_t(b) * T + t;
      const std::size_t eb = (row * H + hh) * E;
      const int n = c.nent[row * H + hh];
      const real* dO = &dattn[row * D + hh * Dh];
      const real* q = &c.P[row * Nin + oQ_ + hh * Dh];
      real sum = 0;
      for (int i = 0; i < n; ++i) {
        const int code = c.codes[eb + i];
        const real* v = code >= 0 ? &c.P[(std::size_t(b) * T + code) * Nin + oV_ + hh * Dh]
                                  : &c.bank_v[((std::size_t(b) * H + hh) * E + (-code - 1)) * Dh];
        real s = 0;
        for (int k = 0; k < Dh; ++k) s += dO[k] * v[k];
        if (c.eanc[eb + i] == 1) {  // value enters as omega * wscale * v with omega = 1 (straight-through)
          domega[(std::size_t(b) * T + code) * H + hh] += c.probs[eb + i] * wscale * s;
          s *= wscale;
        } else if (c.eanc[eb + i] == 2) {  // bank anchor used outside the window: omega * bscale * v
          const int a = -code - 1 - W;
          const real dw = c.probs[eb + i] * bscale * s;
          oow_ds[bh] += double(dw);
          const std::size_t ia = (std::size_t(b) * H + hh) * A + a;
          if (c.tg0_[b] + t - c.bank_time[ia] < horizon) dbank[ia] += dw;
          s *= bscale;
        }
        dp[i] = s;
        sum += c.probs[eb + i] * s;
      }
      for (int k = 0; k < Dh; ++k) dq[k] = 0;
      for (int i = 0; i < n; ++i) {
        const int code = c.codes[eb + i];
        const real pp = c.probs[eb + i];
        const real ds = pp * (dp[i] - sum) * scale;
        const real* kk = code >= 0 ? &c.P[(std::size_t(b) * T + code) * Nin + oK_ + hh * Dh]
                                   : &c.bank_k[((std::size_t(b) * H + hh) * E + (-code - 1)) * Dh];
        for (int k = 0; k < Dh; ++k) dq[k] += ds * kk[k];
        if (code >= 0) {
          real* dk = &dP[(std::size_t(b) * T + code) * Nin + oK_ + hh * Dh];
          real* dv = &dP[(std::size_t(b) * T + code) * Nin + oV_ + hh * Dh];
          const real pw = c.eanc[eb + i] == 1 ? pp * wscale : pp;
          for (int k = 0; k < Dh; ++k) {
            dk[k] += ds * q[k];
            dv[k] += pw * dO[k];
          }
        }
      }
      real* dqd = &dP[row * Nin + oQ_ + hh * Dh];
      for (int k = 0; k < Dh; ++k) dqd[k] += dq[k];
    }
  }

  // salience / refractory backward (reverse time), parallel over (b, head)
  const real decay = real(h_.refrac_decay), rmax = real(h_.refrac_max), ming = real(h_.min_mlp_gate);
  const real beta = real(h_.surrogate_beta);
  const bool sur = h_.use_surrogate;
  const bool learned = h_.gate_learned;
  const real wcost = real(h_.write_cost / double(BT));  // d(cost)/d(write) for cost = write_cost * writes / tokens
  {
    double ds = 0;
    for (real v : domega) ds += double(v);
    last_stats[l].domega_sum = ds;
    double os = 0;
    for (double v : oow_ds) os += v;
    last_stats[l].oow_domega_sum = os;
  }
  if (credit) {  // delayed credit through the stored write-time eligibility into the salience weights and bias
    double applied = 0;
    for (int b = 0; b < B; ++b)
      for (int hh = 0; hh < H; ++hh)
        for (int a = 0; a < A; ++a) {
          const std::size_t ia = (std::size_t(b) * H + hh) * A + a;
          const real cg = dbank[ia] * c.bank_g[ia];
          if (cg == real(0)) continue;
          applied += std::fabs(double(cg));
          const real* z = &c.bank_z[ia * D];
          for (int d = 0; d < D; ++d) p.Win->g[std::size_t(d) * Nin + oS_ + hh] += cg * z[d];
          p.bin->g[oS_ + hh] += cg;
        }
    last_stats[l].credit_applied = applied;
  }
#pragma omp parallel for schedule(static)
  for (int bh = 0; bh < B * H; ++bh) {
    const int b = bh / H, hh = bh % H;
    real dr = 0;
    for (int t = T - 1; t >= 0; --t) {
      const std::size_t row = std::size_t(b) * T + t;
      const std::size_t ih = row * H + hh;
      const real rprev = (t == 0) ? c.r0[std::size_t(b) * H + hh] : c.rt[(row - 1) * H + hh];
      real deff = dgate[row] * (real(1) - ming) / real(H);
      const real rho = (real(1) - decay) * rprev + c.gain * c.fired[ih];
      const real drho = (rho > real(0) && rho < rmax) ? dr : real(0);
      const real dfired = c.gain * drho;
      real dwrite = dfired;
      if (learned) dwrite += (h_.gate_signal == 0 ? c.wrote[ih] * domega[ih] : real(0)) + wcost;  // learned gate: STE write gradient + write cost
      if (sur) deff += dwrite * scan::surrogate(c.eff[ih] - c.thr, beta);
      real drprev = (real(1) - decay) * drho;
      const real x = c.sal[ih] - rprev;
      real dsal = 0;
      if (x > real(0) && x < real(1)) {
        dsal = deff;
        drprev -= deff;
      }
      const real sal = c.sal[ih];
      const real dpre = dsal * sal * (real(1) - sal);
      dP[row * Nin + oS_ + hh] += dpre;
      dpre_s[ih] = dpre;
      dr = drprev;
    }
  }
  {
    std::vector<real> tmp(BTD), dWs(std::size_t(D) * H);
    nn::gemm_nt(BT, D, H, dpre_s.data(), c.Ws.data(), tmp.data(), false);
    for (std::size_t i = 0; i < BTD; ++i) dm_ext[i] += real(0.5) * tmp[i];
    nn::gemm_tn(D, H, BT, c.mpost.data(), dpre_s.data(), dWs.data(), false);
    for (int d = 0; d < D; ++d)
      for (int hh = 0; hh < H; ++hh) p.Win->g[std::size_t(d) * Nin + oS_ + hh] += real(0.5) * dWs[std::size_t(d) * H + hh];
  }

  // latch backward
  const real dt = real(h_.dt_latch), wa = real(h_.well_a), leak = real(h_.leak_m);
#pragma omp parallel for schedule(static)
  for (int idx = 0; idx < B * D; ++idx) {
    const int b = idx / D, d = idx % D;
    real dm = 0;
    for (int t = T - 1; t >= 0; --t) {
      const std::size_t row = std::size_t(b) * T + t;
      const real dmt = dm_ext[row * D + d] + dm;
      const real raw = c.mraw[row * D + d];
      const real draw = (raw > real(-1) && raw < real(1)) ? dmt : real(0);
      const real mp = (t == 0) ? c.m0[idx] : c.mpost[(row - 1) * D + d];
      dm = draw * (real(1) + dt * (wa * (real(1) - real(3) * mp * mp) - leak));
      const real ddrive = draw * dt;
      dP[row * Nin + oLd_ + d] += ddrive;
      dLW[row * D + d] = ddrive;
    }
  }
  nn::linear_bwd(BT, D, D, c.WP.data(), dLW.data(), *p.Wlw, nullptr, dWP.data(), true);
  nn::linear_bwd(BT, HM, D, c.wave.data(), dWP.data(), *p.Wwo, nullptr, dwave.data(), false);

  // oscillator backward
  const real inv_tau = c.inv_tau;
#pragma omp parallel for schedule(static)
  for (int idx = 0; idx < B * HM; ++idx) {
    const int b = idx / HM, j = idx % HM;
    real dzr = 0, dzi = 0;
    for (int t = T - 1; t >= 0; --t) {
      const std::size_t row = std::size_t(b) * T + t;
      const real* pr = &c.P[row * Nin];
      real* dpr = &dP[row * Nin];
      const real zr = c.zr[row * HM + j], zi = c.zi[row * HM + j];
      const real zpr = (t == 0) ? c.zr0[idx] : c.zr[(row - 1) * HM + j];
      const real zpi = (t == 0) ? c.zi0[idx] : c.zi[(row - 1) * HM + j];
      const real psi = pr[oPsi_ + j], phi = pr[oP_ + j], u = pr[oU_ + j];
      const real dw = dwave[row * HM + j];
      const real cp = std::cos(psi), sp = std::sin(psi);
      dzr += dw * cp;
      dzi += dw * sp;
      dpr[oPsi_ + j] += dw * (-zr * sp + zi * cp);
      const real g = c.gam[row * HM + j];
      const real cc = std::cos(phi), ss = std::sin(phi);
      const real dg = dzr * (cc * zpr - ss * zpi - u) + dzi * (ss * zpr + cc * zpi);
      dpr[oU_ + j] += (real(1) - g) * dzr;
      const real dcc = g * (dzr * zpr + dzi * zpi);
      const real dss = g * (-dzr * zpi + dzi * zpr);
      dpr[oP_ + j] += -ss * dcc + cc * dss;
      const real sg = scan::sigm(pr[oG_ + j]);
      dpr[oG_ + j] += dg * inv_tau * g * (real(1) - sg);
      const real nzr = g * (cc * dzr + ss * dzi);
      const real nzi = g * (-ss * dzr + cc * dzi);
      dzr = nzr;
      dzi = nzi;
    }
  }
  std::vector<real> dN1(BTD);
  nn::linear_bwd(BT, D, Nin, c.N1.data(), dP.data(), *p.Win, p.bin, dN1.data(), false);
  nn::rmsnorm_bwd(BT, D, c.X.data(), c.inv1.data(), dN1.data(), *p.g1, dX, true);
}

double CoreModel::run(const int* tokens, const int* targets, int B, int T, ModelState& st_, bool backward,
                      float* per_tok_loss) {
  CoreState& st = dynamic_cast<CoreState&>(st_);
  if (st.B != B) throw std::runtime_error("CoreModel::run: state batch mismatch");
  const int D = h_.D, V = h_.V, L = h_.L, BT = B * T;
  const std::size_t BTD = std::size_t(BT) * D;
  Cache& top = *caches_[L];
  top.tok.assign(tokens, tokens + BT);
  rs(caches_[0]->X, BTD);
  for (int r = 0; r < BT; ++r)
    std::memcpy(&caches_[0]->X[std::size_t(r) * D], &emb_->w[std::size_t(tokens[r]) * D], sizeof(real) * D);
  const std::vector<long long> tg0 = st.tglob;
  for (int l = 0; l < L; ++l) {
    if (l > 0) caches_[l]->X = caches_[l - 1]->Y;
    layer_fwd(l, *caches_[l], st.layers[l], tg0, B, T);
  }
  const std::vector<real>& Xf = caches_[L - 1]->Y;
  rs(top.Nf, BTD);
  rs(top.invf, BT);
  rs(top.logits, std::size_t(BT) * V);
  nn::rmsnorm_fwd(BT, D, Xf.data(), *gf_, top.Nf.data(), top.invf.data());
  nn::linear_fwd(BT, D, V, top.Nf.data(), *Wout_, bout_, top.logits.data());
  int nvalid = 0;
  for (int r = 0; r < BT; ++r) nvalid += targets[r] >= 0 ? 1 : 0;
  if (backward) rs(top.dlogits, std::size_t(BT) * V);
  const double loss = nn::softmax_ce(BT, V, top.logits.data(), targets, backward ? top.dlogits.data() : nullptr,
                                     nvalid > 0 ? 1.0 / nvalid : 0.0, per_tok_loss);
  for (int b = 0; b < B; ++b) st.tglob[b] += T;
  if (!backward) return loss;
  std::vector<real> dNf(BTD), dY(BTD, real(0)), dXl(BTD);
  nn::linear_bwd(BT, D, V, top.Nf.data(), top.dlogits.data(), *Wout_, bout_, dNf.data(), false);
  nn::rmsnorm_bwd(BT, D, Xf.data(), top.invf.data(), dNf.data(), *gf_, dY.data(), false);
  for (int l = L - 1; l >= 0; --l) {
    layer_bwd(l, *caches_[l], st.layers[l], B, T, dY.data(), dXl.data());
    dY.swap(dXl);
  }
  for (int r = 0; r < BT; ++r) {
    real* g = &emb_->g[std::size_t(tokens[r]) * D];
    const real* d = &dY[std::size_t(r) * D];
    for (int k = 0; k < D; ++k) g[k] += d[k];
  }
  return loss;
}

double CoreModel::flops_per_token_fwd() const {
  const double D = h_.D, H = h_.H, HM = HM_, E = E_, F = h_.F, V = h_.V;
  const double gemm = 2.0 * (D * Nin_ + HM * D + D * D + D * H + D * D + D * D + 2.0 * D * F);
  const double attn = 4.0 * E * D;
  const double scans = 30.0 * HM + 10.0 * D + 20.0 * H + 12.0 * D;
  return h_.L * (gemm + attn + scans) + 2.0 * D * V;
}

double CoreModel::state_bytes_at(long long) const {
  // fixed by construction: does not depend on context length
  const double H = h_.H, Dh = h_.Dh, W = h_.W, A = h_.A, D = h_.D;
  const double per_layer = 4.0 * (2 * HM_ + D + H + 2 * H * W * Dh + 2 * H * A * Dh + H * A) + 8.0 * (W + H * A) + H * A;
  return h_.L * per_layer;
}

double CoreModel::state_writes_per_token() const {
  // oscillator (2*H*M) + latch (D) + refractory (H) + window k,v (2*D) per layer; anchor writes are measured separately
  return h_.L * (2.0 * HM_ + h_.D + h_.H + 2.0 * h_.D);
}

}  // namespace elmd
