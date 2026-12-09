// elmd/nn.hpp -- minimal tensor/parameter/optimizer toolkit with hand-written forward/backward ops.
// Plain C++17/20, OpenMP optional. Precision is set at compile time: ELMD_REAL=float (default) or double
// (used by the gradient-check build so finite differences are meaningful).
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#ifndef ELMD_REAL
#define ELMD_REAL float
#endif

namespace elmd {
namespace nn {

using real = ELMD_REAL;
constexpr double kPi = 3.14159265358979323846;

struct Param {
  std::string name;
  int rows = 0, cols = 0;
  bool decay = true;  // weight decay applies (matrices only)
  std::vector<real> w, g;
  std::vector<float> m, v;  // AdamW moments
  std::size_t size() const { return w.size(); }
};

class ParamSet {
 public:
  Param& add(const std::string& name, int rows, int cols, bool decay);
  void zero_grad();
  std::size_t count() const;
  double grad_norm() const;
  void scale_grad(double s);
  bool grads_finite() const;
  std::vector<std::unique_ptr<Param>> list;
};

struct AdamW {
  double b1 = 0.9, b2 = 0.95, eps = 1e-8, wd = 0.1;
  long step_count = 0;
  void step(ParamSet& ps, double lr);
};

struct Rng {
  std::mt19937_64 gen;
  explicit Rng(std::uint64_t seed) : gen(seed) {}
  double normal() { return std::normal_distribution<double>(0.0, 1.0)(gen); }
  double uniform() { return std::uniform_real_distribution<double>(0.0, 1.0)(gen); }
  std::uint64_t next() { return gen(); }
};

void init_normal(Param& p, Rng& rng, double stdev);
void init_const(Param& p, double v);

// Row-major GEMMs. acc=false overwrites C, acc=true adds into C.
void gemm_nn(int M, int N, int K, const real* A, const real* B, real* C, bool acc);  // C[M,N] = A[M,K] B[K,N]
void gemm_nt(int M, int N, int K, const real* A, const real* B, real* C, bool acc);  // C[M,N] = A[M,K] B[N,K]^T
void gemm_tn(int M, int N, int K, const real* A, const real* B, real* C, bool acc);  // C[M,N] = A[K,M]^T B[K,N]

// Y[M,N] = X[M,K] W[K,N] (+ b)
void linear_fwd(int M, int K, int N, const real* X, const Param& W, const Param* b, real* Y);
// dW += X^T dY, db += colsum(dY), dX (+)= dY W^T (dX may be null)
void linear_bwd(int M, int K, int N, const real* X, const real* dY, Param& W, Param* b, real* dX, bool acc_dx);

// RMSNorm (Zhang & Sennrich 2019): y = x * g / sqrt(mean(x^2) + eps)
void rmsnorm_fwd(int M, int D, const real* X, const Param& g, real* Y, real* inv_rms);
void rmsnorm_bwd(int M, int D, const real* X, const real* inv_rms, const real* dY, Param& g, real* dX, bool acc_dx);

void gelu_fwd(std::size_t n, const real* x, real* y);
void gelu_bwd(std::size_t n, const real* x, const real* dy, real* dx);  // dx = dy * gelu'(x) (overwrite)

// Softmax cross-entropy over rows. Returns summed loss (nats). dlogits (optional) = scale*(softmax - onehot).
// row_loss (optional) receives per-row loss. Targets < 0 are ignored.
double softmax_ce(int M, int V, const real* logits, const int* targets, real* dlogits, double scale, float* row_loss);

inline real sigmoid(real x) { return real(1) / (real(1) + std::exp(-x)); }

int num_threads();

}  // namespace nn
}  // namespace elmd
