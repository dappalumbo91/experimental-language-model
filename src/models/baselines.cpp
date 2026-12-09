#include "elmd/baselines.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace elmd {
using nn::real;

static void rs(std::vector<real>& v, std::size_t n) {
  if (v.size() != n) v.assign(n, real(0));
}

// shared pre-norm MLP sub-block: Y = hmid + MLP(rms(hmid))
struct MlpRefs {
  nn::Param *g2, *W1, *b1, *W2, *b2;
};
static void mlp_fwd(int BT, int D, int F, const MlpRefs& p, const real* hmid, real* N2, real* inv2, real* Hpre,
                    real* Hact, real* MO, real* Y) {
  nn::rmsnorm_fwd(BT, D, hmid, *p.g2, N2, inv2);
  nn::linear_fwd(BT, D, F, N2, *p.W1, p.b1, Hpre);
  nn::gelu_fwd(std::size_t(BT) * F, Hpre, Hact);
  nn::linear_fwd(BT, F, D, Hact, *p.W2, p.b2, MO);
  for (std::size_t i = 0; i < std::size_t(BT) * D; ++i) Y[i] = hmid[i] + MO[i];
}
// dY -> d(hmid) (written to dh)
static void mlp_bwd(int BT, int D, int F, const MlpRefs& p, const real* hmid, const real* N2, const real* inv2,
                    const real* Hpre, const real* Hact, const real* dY, real* dh) {
  std::vector<real> dHact(std::size_t(BT) * F), dHpre(std::size_t(BT) * F), dN2(std::size_t(BT) * D);
  nn::linear_bwd(BT, F, D, Hact, dY, *p.W2, p.b2, dHact.data(), false);
  nn::gelu_bwd(std::size_t(BT) * F, Hpre, dHact.data(), dHpre.data());
  nn::linear_bwd(BT, D, F, N2, dHpre.data(), *p.W1, p.b1, dN2.data(), false);
  std::memcpy(dh, dY, sizeof(real) * std::size_t(BT) * D);
  nn::rmsnorm_bwd(BT, D, hmid, inv2, dN2.data(), *p.g2, dh, true);
}

static void add_mlp_params(nn::ParamSet& ps, nn::Rng& rng, const std::string& pre, int D, int F, double outscale,
                           nn::Param*& g2, nn::Param*& W1, nn::Param*& b1, nn::Param*& W2, nn::Param*& b2) {
  g2 = &ps.add(pre + "g2", 1, D, false);
  nn::init_const(*g2, 1.0);
  W1 = &ps.add(pre + "W1", D, F, true);
  nn::init_normal(*W1, rng, 1.0 / std::sqrt(double(D)));
  b1 = &ps.add(pre + "b1", 1, F, false);
  W2 = &ps.add(pre + "W2", F, D, true);
  nn::init_normal(*W2, rng, outscale / std::sqrt(double(F)));
  b2 = &ps.add(pre + "b2", 1, D, false);
}

// ------------------------------------------------------------------------------------------------ Transformer
double TransformerState::bytes() const {
  double b = 0;
  for (auto& v : memK) b += sizeof(real) * double(v.size());
  for (auto& v : memV) b += sizeof(real) * double(v.size());
  return b + sizeof(int) * double(nmem.size()) + sizeof(long long) * double(tglob.size());
}

TransformerModel::TransformerModel(const TransformerHyper& h, std::uint64_t seed) : h_(h) {
  if (h_.D % h_.H) throw std::runtime_error("TransformerHyper: D % H != 0");
  nn::Rng rng(seed);
  const int D = h_.D;
  const double sD = 1.0 / std::sqrt(double(D)), outscale = 1.0 / std::sqrt(2.0 * h_.L);
  emb_ = &ps_.add("emb", h_.V, D, false);
  nn::init_normal(*emb_, rng, 1.0);
  for (int l = 0; l < h_.L; ++l) {
    const std::string pre = "L" + std::to_string(l) + ".";
    LayerP p{};
    p.g1 = &ps_.add(pre + "g1", 1, D, false);
    nn::init_const(*p.g1, 1.0);
    p.Wqkv = &ps_.add(pre + "Wqkv", D, 3 * D, true);
    nn::init_normal(*p.Wqkv, rng, sD);
    p.Wo = &ps_.add(pre + "Wo", D, D, true);
    nn::init_normal(*p.Wo, rng, sD * outscale);
    add_mlp_params(ps_, rng, pre, D, h_.F, outscale, p.g2, p.W1, p.b1, p.W2, p.b2);
    lp_.push_back(p);
  }
  gf_ = &ps_.add("gf", 1, D, false);
  nn::init_const(*gf_, 1.0);
  Wout_ = &ps_.add("Wout", D, h_.V, true);
  nn::init_normal(*Wout_, rng, sD);
  bout_ = &ps_.add("bout", 1, h_.V, false);
  for (int hh = 0; hh < h_.H; ++hh) slope_.push_back(std::pow(2.0, -8.0 * (hh + 1) / h_.H));
  c_.resize(h_.L);
}

std::unique_ptr<ModelState> TransformerModel::new_state(int B) const {
  auto st = std::make_unique<TransformerState>();
  st->B = B;
  const std::size_t n = std::size_t(B) * h_.D * h_.mem;  // H*Dh = D
  st->memK.assign(h_.L, std::vector<real>(n, real(0)));
  st->memV.assign(h_.L, std::vector<real>(n, real(0)));
  st->nmem.assign(B, 0);
  st->tglob.assign(B, 0);
  return st;
}

double TransformerModel::run(const int* tokens, const int* targets, int B, int T, ModelState& st_, bool backward,
                             float* per_tok_loss) {
  TransformerState& st = dynamic_cast<TransformerState&>(st_);
  const int D = h_.D, H = h_.H, Dh = D / H, L = h_.L, F = h_.F, V = h_.V, MEM = h_.mem, E = MEM + T;
  const int BT = B * T;
  const std::size_t BTD = std::size_t(BT) * D;
  const real scale = real(1.0 / std::sqrt(double(Dh)));
  rs(c_[0].X, BTD);
  for (int r = 0; r < BT; ++r) std::memcpy(&c_[0].X[std::size_t(r) * D], &emb_->w[std::size_t(tokens[r]) * D], sizeof(real) * D);
  const std::vector<int> nm0 = st.nmem;
  for (int l = 0; l < L; ++l) {
    Cache& c = c_[l];
    LayerP& p = lp_[l];
    if (l > 0) c.X = c_[l - 1].Y;
    rs(c.N1, BTD);
    rs(c.inv1, BT);
    rs(c.QKV, BTD * 3);
    rs(c.attn, BTD);
    rs(c.probs, std::size_t(BT) * H * E);
    rs(c.hmid, BTD);
    rs(c.N2, BTD);
    rs(c.inv2, BT);
    rs(c.Hpre, std::size_t(BT) * F);
    rs(c.Hact, std::size_t(BT) * F);
    rs(c.MO, BTD);
    rs(c.Y, BTD);
    c.mK = st.memK[l];
    c.mV = st.memV[l];
    c.nm = nm0;
    nn::rmsnorm_fwd(BT, D, c.X.data(), *p.g1, c.N1.data(), c.inv1.data());
    nn::linear_fwd(BT, D, 3 * D, c.N1.data(), *p.Wqkv, nullptr, c.QKV.data());
#pragma omp parallel for schedule(dynamic)
    for (int bh = 0; bh < B * H; ++bh) {
      const int b = bh / H, hh = bh % H;
      const int nm = c.nm[b];
      std::vector<real> sc(E);
      for (int t = 0; t < T; ++t) {
        const std::size_t row = std::size_t(b) * T + t;
        const real* q = &c.QKV[row * 3 * D + hh * Dh];
        real mx = -1e30f;
        int n = 0;
        for (int j = 0; j < nm; ++j) {  // memory entry j is at distance (nm - j) + t
          const real* k = &c.mK[((std::size_t(b) * H + hh) * MEM + j) * Dh];
          real d = 0;
          for (int i = 0; i < Dh; ++i) d += q[i] * k[i];
          sc[n] = d * scale - real(slope_[hh] * double(nm - j + t));
          mx = std::max(mx, sc[n]);
          ++n;
        }
        for (int t2 = 0; t2 <= t; ++t2) {
          const real* k = &c.QKV[(std::size_t(b) * T + t2) * 3 * D + D + hh * Dh];
          real d = 0;
          for (int i = 0; i < Dh; ++i) d += q[i] * k[i];
          sc[n] = d * scale - real(slope_[hh] * double(t - t2));
          mx = std::max(mx, sc[n]);
          ++n;
        }
        real z = 0;
        for (int i = 0; i < n; ++i) {
          sc[i] = std::exp(sc[i] - mx);
          z += sc[i];
        }
        real* out = &c.attn[row * D + hh * Dh];
        for (int i = 0; i < Dh; ++i) out[i] = 0;
        real* pr = &c.probs[(row * H + hh) * E];
        for (int i = 0; i < n; ++i) {
          const real pp = sc[i] / z;
          pr[i] = pp;
          const real* v = (i < nm) ? &c.mV[((std::size_t(b) * H + hh) * MEM + i) * Dh]
                                   : &c.QKV[(std::size_t(b) * T + (i - nm)) * 3 * D + 2 * D + hh * Dh];
          for (int k = 0; k < Dh; ++k) out[k] += pp * v[k];
        }
      }
    }
    std::vector<real> AO(BTD);
    nn::linear_fwd(BT, D, D, c.attn.data(), *p.Wo, nullptr, AO.data());
    for (std::size_t i = 0; i < BTD; ++i) c.hmid[i] = c.X[i] + AO[i];
    MlpRefs mr{p.g2, p.W1, p.b1, p.W2, p.b2};
    mlp_fwd(BT, D, F, mr, c.hmid.data(), c.N2.data(), c.inv2.data(), c.Hpre.data(), c.Hact.data(), c.MO.data(), c.Y.data());
    // update detached memory: keep the last MEM (key, value) pairs of [old memory ++ this chunk]
    for (int b = 0; b < B; ++b) {
      const int nm = c.nm[b], tot = nm + T, keep = std::min(MEM, tot), start = tot - keep;
      for (int hh = 0; hh < H; ++hh) {
        std::vector<real> nk(std::size_t(MEM) * Dh, real(0)), nv(std::size_t(MEM) * Dh, real(0));
        for (int j = 0; j < keep; ++j) {
          const int src = start + j;
          const real* ks = src < nm ? &c.mK[((std::size_t(b) * H + hh) * MEM + src) * Dh]
                                    : &c.QKV[(std::size_t(b) * T + (src - nm)) * 3 * D + D + hh * Dh];
          const real* vs = src < nm ? &c.mV[((std::size_t(b) * H + hh) * MEM + src) * Dh]
                                    : &c.QKV[(std::size_t(b) * T + (src - nm)) * 3 * D + 2 * D + hh * Dh];
          std::memcpy(&nk[std::size_t(j) * Dh], ks, sizeof(real) * Dh);
          std::memcpy(&nv[std::size_t(j) * Dh], vs, sizeof(real) * Dh);
        }
        std::memcpy(&st.memK[l][(std::size_t(b) * H + hh) * MEM * Dh], nk.data(), sizeof(real) * nk.size());
        std::memcpy(&st.memV[l][(std::size_t(b) * H + hh) * MEM * Dh], nv.data(), sizeof(real) * nv.size());
      }
    }
  }
  for (int b = 0; b < B; ++b) {
    st.nmem[b] = std::min(MEM, nm0[b] + T);
    st.tglob[b] += T;
  }
  const std::vector<real>& Xf = c_[L - 1].Y;
  rs(Nf_, BTD);
  rs(invf_, BT);
  rs(logits_, std::size_t(BT) * V);
  nn::rmsnorm_fwd(BT, D, Xf.data(), *gf_, Nf_.data(), invf_.data());
  nn::linear_fwd(BT, D, V, Nf_.data(), *Wout_, bout_, logits_.data());
  int nvalid = 0;
  for (int r = 0; r < BT; ++r) nvalid += targets[r] >= 0;
  if (backward) rs(dlogits_, std::size_t(BT) * V);
  const double loss = nn::softmax_ce(BT, V, logits_.data(), targets, backward ? dlogits_.data() : nullptr,
                                     nvalid ? 1.0 / nvalid : 0.0, per_tok_loss);
  if (!backward) return loss;
  std::vector<real> dNf(BTD), dY(BTD), dX(BTD);
  nn::linear_bwd(BT, D, V, Nf_.data(), dlogits_.data(), *Wout_, bout_, dNf.data(), false);
  nn::rmsnorm_bwd(BT, D, Xf.data(), invf_.data(), dNf.data(), *gf_, dY.data(), false);
  for (int l = L - 1; l >= 0; --l) {
    Cache& c = c_[l];
    LayerP& p = lp_[l];
    std::vector<real> dh(BTD), dattn(BTD), dQKV(BTD * 3, real(0)), dN1(BTD);
    MlpRefs mr{p.g2, p.W1, p.b1, p.W2, p.b2};
    mlp_bwd(BT, D, F, mr, c.hmid.data(), c.N2.data(), c.inv2.data(), c.Hpre.data(), c.Hact.data(), dY.data(), dh.data());
    std::memcpy(dX.data(), dh.data(), sizeof(real) * BTD);
    nn::linear_bwd(BT, D, D, c.attn.data(), dh.data(), *p.Wo, nullptr, dattn.data(), false);
#pragma omp parallel for schedule(dynamic)
    for (int bh = 0; bh < B * H; ++bh) {
      const int b = bh / H, hh = bh % H;
      const int nm = c.nm[b];
      std::vector<real> dp(E);
      for (int t = 0; t < T; ++t) {
        const std::size_t row = std::size_t(b) * T + t;
        const real* q = &c.QKV[row * 3 * D + hh * Dh];
        const real* dO = &dattn[row * D + hh * Dh];
        const real* pr = &c.probs[(row * H + hh) * E];
        const int n = nm + t + 1;
        real sum = 0;
        for (int i = 0; i < n; ++i) {
          const real* v = (i < nm) ? &c.mV[((std::size_t(b) * H + hh) * MEM + i) * Dh]
                                   : &c.QKV[(std::size_t(b) * T + (i - nm)) * 3 * D + 2 * D + hh * Dh];
          real s = 0;
          for (int k = 0; k < Dh; ++k) s += dO[k] * v[k];
          dp[i] = s;
          sum += pr[i] * s;
        }
        real* dq = &dQKV[row * 3 * D + hh * Dh];
        for (int i = 0; i < n; ++i) {
          const real ds = pr[i] * (dp[i] - sum) * scale;
          const real* k = (i < nm) ? &c.mK[((std::size_t(b) * H + hh) * MEM + i) * Dh]
                                   : &c.QKV[(std::size_t(b) * T + (i - nm)) * 3 * D + D + hh * Dh];
          for (int kk = 0; kk < Dh; ++kk) dq[kk] += ds * k[kk];
          if (i >= nm) {
            const std::size_t r2 = std::size_t(b) * T + (i - nm);
            real* dk = &dQKV[r2 * 3 * D + D + hh * Dh];
            real* dv = &dQKV[r2 * 3 * D + 2 * D + hh * Dh];
            for (int kk = 0; kk < Dh; ++kk) {
              dk[kk] += ds * q[kk];
              dv[kk] += pr[i] * dO[kk];
            }
          }
        }
      }
    }
    nn::linear_bwd(BT, D, 3 * D, c.N1.data(), dQKV.data(), *p.Wqkv, nullptr, dN1.data(), false);
    nn::rmsnorm_bwd(BT, D, c.X.data(), c.inv1.data(), dN1.data(), *p.g1, dX.data(), true);
    dY.swap(dX);
  }
  for (int r = 0; r < BT; ++r) {
    real* g = &emb_->g[std::size_t(tokens[r]) * D];
    for (int k = 0; k < D; ++k) g[k] += dY[std::size_t(r) * D + k];
  }
  return loss;
}

double TransformerModel::flops_per_token_fwd() const {
  const double D = h_.D, F = h_.F, V = h_.V;
  const double ctx = h_.mem + 32.5;  // average attended entries per token with T = 64 chunks
  return h_.L * (2.0 * (4 * D * D + 2 * D * F) + 4.0 * ctx * D + 20.0 * D) + 2.0 * D * V;
}
double TransformerModel::state_bytes_at(long long ctx) const {
  return h_.L * 2.0 * h_.D * double(std::min<long long>(ctx, h_.mem)) * 4.0;
}
double TransformerModel::full_attention_kv_bytes_at(long long ctx) const { return h_.L * 2.0 * h_.D * double(ctx) * 4.0; }
double TransformerModel::state_writes_per_token() const { return h_.L * 2.0 * h_.D; }

// ------------------------------------------------------------------------------------------------ minGRU
double GruState::bytes() const {
  double b = 0;
  for (auto& v : h) b += sizeof(real) * double(v.size());
  return b;
}

GruModel::GruModel(const GruHyper& h, std::uint64_t seed) : h_(h) {
  nn::Rng rng(seed);
  const int D = h_.D;
  const double sD = 1.0 / std::sqrt(double(D)), outscale = 1.0 / std::sqrt(2.0 * h_.L);
  emb_ = &ps_.add("emb", h_.V, D, false);
  nn::init_normal(*emb_, rng, 1.0);
  for (int l = 0; l < h_.L; ++l) {
    const std::string pre = "L" + std::to_string(l) + ".";
    LayerP p{};
    p.g1 = &ps_.add(pre + "g1", 1, D, false);
    nn::init_const(*p.g1, 1.0);
    p.Wg = &ps_.add(pre + "Wg", D, 2 * D, true);
    nn::init_normal(*p.Wg, rng, sD);
    p.bg = &ps_.add(pre + "bg", 1, 2 * D, false);
    p.Wo = &ps_.add(pre + "Wo", D, D, true);
    nn::init_normal(*p.Wo, rng, sD * outscale);
    add_mlp_params(ps_, rng, pre, D, h_.F, outscale, p.g2, p.W1, p.b1, p.W2, p.b2);
    lp_.push_back(p);
  }
  gf_ = &ps_.add("gf", 1, D, false);
  nn::init_const(*gf_, 1.0);
  Wout_ = &ps_.add("Wout", D, h_.V, true);
  nn::init_normal(*Wout_, rng, sD);
  bout_ = &ps_.add("bout", 1, h_.V, false);
  c_.resize(h_.L);
}

std::unique_ptr<ModelState> GruModel::new_state(int B) const {
  auto st = std::make_unique<GruState>();
  st->B = B;
  st->h.assign(h_.L, std::vector<real>(std::size_t(B) * h_.D, real(0)));
  return st;
}

double GruModel::run(const int* tokens, const int* targets, int B, int T, ModelState& st_, bool backward,
                     float* per_tok_loss) {
  GruState& st = dynamic_cast<GruState&>(st_);
  const int D = h_.D, L = h_.L, F = h_.F, V = h_.V, BT = B * T;
  const std::size_t BTD = std::size_t(BT) * D;
  rs(c_[0].X, BTD);
  for (int r = 0; r < BT; ++r) std::memcpy(&c_[0].X[std::size_t(r) * D], &emb_->w[std::size_t(tokens[r]) * D], sizeof(real) * D);
  for (int l = 0; l < L; ++l) {
    Cache& c = c_[l];
    LayerP& p = lp_[l];
    if (l > 0) c.X = c_[l - 1].Y;
    rs(c.N1, BTD);
    rs(c.inv1, BT);
    rs(c.G, BTD * 2);
    rs(c.z, BTD);
    rs(c.hs, BTD);
    rs(c.hmid, BTD);
    rs(c.N2, BTD);
    rs(c.inv2, BT);
    rs(c.Hpre, std::size_t(BT) * F);
    rs(c.Hact, std::size_t(BT) * F);
    rs(c.MO, BTD);
    rs(c.Y, BTD);
    c.h0 = st.h[l];
    nn::rmsnorm_fwd(BT, D, c.X.data(), *p.g1, c.N1.data(), c.inv1.data());
    nn::linear_fwd(BT, D, 2 * D, c.N1.data(), *p.Wg, p.bg, c.G.data());
#pragma omp parallel for schedule(static)
    for (int idx = 0; idx < B * D; ++idx) {
      const int b = idx / D, d = idx % D;
      real hcur = st.h[l][idx];
      for (int t = 0; t < T; ++t) {
        const std::size_t row = std::size_t(b) * T + t;
        const real z = nn::sigmoid(c.G[row * 2 * D + d]);
        const real ht = c.G[row * 2 * D + D + d];
        hcur = (real(1) - z) * hcur + z * ht;
        c.z[row * D + d] = z;
        c.hs[row * D + d] = hcur;
      }
      st.h[l][idx] = hcur;
    }
    std::vector<real> O(BTD);
    nn::linear_fwd(BT, D, D, c.hs.data(), *p.Wo, nullptr, O.data());
    for (std::size_t i = 0; i < BTD; ++i) c.hmid[i] = c.X[i] + O[i];
    MlpRefs mr{p.g2, p.W1, p.b1, p.W2, p.b2};
    mlp_fwd(BT, D, F, mr, c.hmid.data(), c.N2.data(), c.inv2.data(), c.Hpre.data(), c.Hact.data(), c.MO.data(), c.Y.data());
  }
  const std::vector<real>& Xf = c_[L - 1].Y;
  rs(Nf_, BTD);
  rs(invf_, BT);
  rs(logits_, std::size_t(BT) * V);
  nn::rmsnorm_fwd(BT, D, Xf.data(), *gf_, Nf_.data(), invf_.data());
  nn::linear_fwd(BT, D, V, Nf_.data(), *Wout_, bout_, logits_.data());
  int nvalid = 0;
  for (int r = 0; r < BT; ++r) nvalid += targets[r] >= 0;
  if (backward) rs(dlogits_, std::size_t(BT) * V);
  const double loss = nn::softmax_ce(BT, V, logits_.data(), targets, backward ? dlogits_.data() : nullptr,
                                     nvalid ? 1.0 / nvalid : 0.0, per_tok_loss);
  if (!backward) return loss;
  std::vector<real> dNf(BTD), dY(BTD), dX(BTD);
  nn::linear_bwd(BT, D, V, Nf_.data(), dlogits_.data(), *Wout_, bout_, dNf.data(), false);
  nn::rmsnorm_bwd(BT, D, Xf.data(), invf_.data(), dNf.data(), *gf_, dY.data(), false);
  for (int l = L - 1; l >= 0; --l) {
    Cache& c = c_[l];
    LayerP& p = lp_[l];
    std::vector<real> dh(BTD), dhs(BTD), dG(BTD * 2), dN1(BTD);
    MlpRefs mr{p.g2, p.W1, p.b1, p.W2, p.b2};
    mlp_bwd(BT, D, F, mr, c.hmid.data(), c.N2.data(), c.inv2.data(), c.Hpre.data(), c.Hact.data(), dY.data(), dh.data());
    std::memcpy(dX.data(), dh.data(), sizeof(real) * BTD);
    nn::linear_bwd(BT, D, D, c.hs.data(), dh.data(), *p.Wo, nullptr, dhs.data(), false);
#pragma omp parallel for schedule(static)
    for (int idx = 0; idx < B * D; ++idx) {
      const int b = idx / D, d = idx % D;
      real carry = 0;
      for (int t = T - 1; t >= 0; --t) {
        const std::size_t row = std::size_t(b) * T + t;
        const real dht = dhs[row * D + d] + carry;
        const real z = c.z[row * D + d];
        const real hp = (t == 0) ? c.h0[idx] : c.hs[(row - 1) * D + d];
        const real ht = c.G[row * 2 * D + D + d];
        const real dz = dht * (ht - hp);
        dG[row * 2 * D + d] = dz * z * (real(1) - z);
        dG[row * 2 * D + D + d] = dht * z;
        carry = dht * (real(1) - z);
      }
    }
    nn::linear_bwd(BT, D, 2 * D, c.N1.data(), dG.data(), *p.Wg, p.bg, dN1.data(), false);
    nn::rmsnorm_bwd(BT, D, c.X.data(), c.inv1.data(), dN1.data(), *p.g1, dX.data(), true);
    dY.swap(dX);
  }
  for (int r = 0; r < BT; ++r) {
    real* g = &emb_->g[std::size_t(tokens[r]) * D];
    for (int k = 0; k < D; ++k) g[k] += dY[std::size_t(r) * D + k];
  }
  return loss;
}

double GruModel::flops_per_token_fwd() const {
  const double D = h_.D, F = h_.F, V = h_.V;
  return h_.L * (2.0 * (3 * D * D + 2 * D * F) + 10.0 * D + 20.0 * D) + 2.0 * D * V;
}
double GruModel::state_bytes_at(long long) const { return h_.L * h_.D * 4.0; }
double GruModel::state_writes_per_token() const { return h_.L * double(h_.D); }

}  // namespace elmd
