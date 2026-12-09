#include "elmd/nn.hpp"

#include <algorithm>
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace elmd {
namespace nn {

int num_threads() {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

Param& ParamSet::add(const std::string& name, int rows, int cols, bool decay) {
  auto p = std::make_unique<Param>();
  p->name = name;
  p->rows = rows;
  p->cols = cols;
  p->decay = decay;
  const std::size_t n = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  p->w.assign(n, real(0));
  p->g.assign(n, real(0));
  p->m.assign(n, 0.0f);
  p->v.assign(n, 0.0f);
  list.push_back(std::move(p));
  return *list.back();
}

void ParamSet::zero_grad() {
  for (auto& p : list) std::fill(p->g.begin(), p->g.end(), real(0));
}

std::size_t ParamSet::count() const {
  std::size_t n = 0;
  for (auto& p : list) n += p->size();
  return n;
}

double ParamSet::grad_norm() const {
  double s = 0;
  for (auto& p : list)
    for (real x : p->g) s += double(x) * double(x);
  return std::sqrt(s);
}

void ParamSet::scale_grad(double s) {
  for (auto& p : list)
    for (real& x : p->g) x = real(double(x) * s);
}

bool ParamSet::grads_finite() const {
  for (auto& p : list)
    for (real x : p->g)
      if (!std::isfinite(double(x))) return false;
  return true;
}

void AdamW::step(ParamSet& ps, double lr) {
  ++step_count;
  const double bc1 = 1.0 - std::pow(b1, double(step_count));
  const double bc2 = 1.0 - std::pow(b2, double(step_count));
  for (auto& pp : ps.list) {
    Param& p = *pp;
    const double wdl = p.decay ? wd * lr : 0.0;
    const int n = static_cast<int>(p.size());
#pragma omp parallel for schedule(static) if (n > 65536)
    for (int i = 0; i < n; ++i) {
      const double g = double(p.g[i]);
      const double m = b1 * p.m[i] + (1 - b1) * g;
      const double v = b2 * p.v[i] + (1 - b2) * g * g;
      p.m[i] = float(m);
      p.v[i] = float(v);
      double w = double(p.w[i]);
      w -= wdl * w;  // decoupled weight decay (Loshchilov & Hutter, arXiv:1711.05101)
      w -= lr * (m / bc1) / (std::sqrt(v / bc2) + eps);
      p.w[i] = real(w);
    }
  }
}

void init_normal(Param& p, Rng& rng, double stdev) {
  for (auto& x : p.w) x = real(rng.normal() * stdev);
}
void init_const(Param& p, double v) {
  for (auto& x : p.w) x = real(v);
}

void gemm_nn(int M, int N, int K, const real* A, const real* B, real* C, bool acc) {
#pragma omp parallel for schedule(static) if (static_cast<long long>(M) * N * K > 32768)
  for (int i = 0; i < M; ++i) {
    real* c = C + static_cast<std::size_t>(i) * N;
    if (!acc) std::memset(c, 0, sizeof(real) * static_cast<std::size_t>(N));
    const real* a = A + static_cast<std::size_t>(i) * K;
    for (int k = 0; k < K; ++k) {
      const real av = a[k];
      if (av == real(0)) continue;
      const real* b = B + static_cast<std::size_t>(k) * N;
      for (int j = 0; j < N; ++j) c[j] += av * b[j];
    }
  }
}

void gemm_nt(int M, int N, int K, const real* A, const real* B, real* C, bool acc) {
#pragma omp parallel for schedule(static) if (static_cast<long long>(M) * N * K > 32768)
  for (int i = 0; i < M; ++i) {
    const real* a = A + static_cast<std::size_t>(i) * K;
    real* c = C + static_cast<std::size_t>(i) * N;
    for (int j = 0; j < N; ++j) {
      const real* b = B + static_cast<std::size_t>(j) * K;
      real s = 0;
      for (int k = 0; k < K; ++k) s += a[k] * b[k];
      c[j] = acc ? c[j] + s : s;
    }
  }
}

void gemm_tn(int M, int N, int K, const real* A, const real* B, real* C, bool acc) {
  // C[M,N] = sum_k A[k,i] * B[k,j]; parallel over output rows i (no write races).
#pragma omp parallel for schedule(static) if (static_cast<long long>(M) * N * K > 32768)
  for (int i = 0; i < M; ++i) {
    real* c = C + static_cast<std::size_t>(i) * N;
    if (!acc) std::memset(c, 0, sizeof(real) * static_cast<std::size_t>(N));
    for (int k = 0; k < K; ++k) {
      const real av = A[static_cast<std::size_t>(k) * M + i];
      if (av == real(0)) continue;
      const real* b = B + static_cast<std::size_t>(k) * N;
      for (int j = 0; j < N; ++j) c[j] += av * b[j];
    }
  }
}

void linear_fwd(int M, int K, int N, const real* X, const Param& W, const Param* b, real* Y) {
  gemm_nn(M, N, K, X, W.w.data(), Y, false);
  if (b) {
    const real* bb = b->w.data();
#pragma omp parallel for schedule(static) if (static_cast<long long>(M) * N > 65536)
    for (int i = 0; i < M; ++i)
      for (int j = 0; j < N; ++j) Y[static_cast<std::size_t>(i) * N + j] += bb[j];
  }
}

void linear_bwd(int M, int K, int N, const real* X, const real* dY, Param& W, Param* b, real* dX, bool acc_dx) {
  gemm_tn(K, N, M, X, dY, W.g.data(), true);
  if (b) {
    real* gb = b->g.data();
    for (int i = 0; i < M; ++i)
      for (int j = 0; j < N; ++j) gb[j] += dY[static_cast<std::size_t>(i) * N + j];
  }
  if (dX) gemm_nt(M, K, N, dY, W.w.data(), dX, acc_dx);
}

void rmsnorm_fwd(int M, int D, const real* X, const Param& g, real* Y, real* inv_rms) {
  const real eps = real(1e-6);
#pragma omp parallel for schedule(static) if (M > 256)
  for (int i = 0; i < M; ++i) {
    const real* x = X + static_cast<std::size_t>(i) * D;
    real s = 0;
    for (int d = 0; d < D; ++d) s += x[d] * x[d];
    const real ir = real(1) / std::sqrt(s / real(D) + eps);
    inv_rms[i] = ir;
    real* y = Y + static_cast<std::size_t>(i) * D;
    for (int d = 0; d < D; ++d) y[d] = x[d] * ir * g.w[d];
  }
}

void rmsnorm_bwd(int M, int D, const real* X, const real* inv_rms, const real* dY, Param& g, real* dX, bool acc_dx) {
  // dg (serial over rows to avoid races; D is small)
  for (int i = 0; i < M; ++i) {
    const real* x = X + static_cast<std::size_t>(i) * D;
    const real* dy = dY + static_cast<std::size_t>(i) * D;
    const real ir = inv_rms[i];
    for (int d = 0; d < D; ++d) g.g[d] += dy[d] * x[d] * ir;
  }
#pragma omp parallel for schedule(static) if (M > 256)
  for (int i = 0; i < M; ++i) {
    const real* x = X + static_cast<std::size_t>(i) * D;
    const real* dy = dY + static_cast<std::size_t>(i) * D;
    const real ir = inv_rms[i];
    real dot = 0;
    for (int d = 0; d < D; ++d) dot += g.w[d] * dy[d] * x[d];
    real* dx = dX + static_cast<std::size_t>(i) * D;
    const real c = dot * ir * ir * ir / real(D);
    for (int d = 0; d < D; ++d) {
      const real v = g.w[d] * dy[d] * ir - x[d] * c;
      dx[d] = acc_dx ? dx[d] + v : v;
    }
  }
}

// tanh-approximation GELU (Hendrycks & Gimpel 2016)
void gelu_fwd(std::size_t n, const real* x, real* y) {
  const real k0 = real(0.7978845608028654), k1 = real(0.044715);
  const long long nn = static_cast<long long>(n);
#pragma omp parallel for schedule(static) if (nn > 65536)
  for (long long i = 0; i < nn; ++i) {
    const real v = x[i];
    y[i] = real(0.5) * v * (real(1) + std::tanh(k0 * (v + k1 * v * v * v)));
  }
}
void gelu_bwd(std::size_t n, const real* x, const real* dy, real* dx) {
  const real k0 = real(0.7978845608028654), k1 = real(0.044715);
  const long long nn = static_cast<long long>(n);
#pragma omp parallel for schedule(static) if (nn > 65536)
  for (long long i = 0; i < nn; ++i) {
    const real v = x[i];
    const real u = k0 * (v + k1 * v * v * v);
    const real t = std::tanh(u);
    const real du = k0 * (real(1) + real(3) * k1 * v * v);
    const real d = real(0.5) * (real(1) + t) + real(0.5) * v * (real(1) - t * t) * du;
    dx[i] = dy[i] * d;
  }
}

double softmax_ce(int M, int V, const real* logits, const int* targets, real* dlogits, double scale, float* row_loss) {
  double total = 0;
#pragma omp parallel for schedule(static) reduction(+ : total) if (M > 64)
  for (int i = 0; i < M; ++i) {
    const real* l = logits + static_cast<std::size_t>(i) * V;
    real mx = l[0];
    for (int j = 1; j < V; ++j) mx = std::max(mx, l[j]);
    double s = 0;
    for (int j = 0; j < V; ++j) s += std::exp(double(l[j] - mx));
    const double lse = double(mx) + std::log(s);
    const int t = targets[i];
    double li = 0;
    if (t >= 0) li = lse - double(l[t]);
    if (row_loss) row_loss[i] = float(li);
    total += li;
    if (dlogits) {
      real* dl = dlogits + static_cast<std::size_t>(i) * V;
      for (int j = 0; j < V; ++j) {
        double p = (t >= 0) ? std::exp(double(l[j]) - lse) : 0.0;
        if (j == t) p -= 1.0;
        dl[j] = real(p * scale);
      }
    }
  }
  return total;
}

}  // namespace nn
}  // namespace elmd
