// cuda_scan_test.cpp -- runs the CUDA scans and a plain CPU loop over the same step functions on random inputs and
// PRINTS the largest absolute differences. No pass/fail tolerance is set (that is Damian's call). UNTESTED: never
// built or run (no GPU on the build box). Built by CMake only when CUDA is available.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "elmd/core_scan_cuda.hpp"
#include "elmd/scan_math.hpp"

using namespace elmd;

static float* up(const std::vector<float>& h) {
  float* d = nullptr;
  cudaMalloc(&d, h.size() * sizeof(float));
  cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
  return d;
}
static std::vector<float> down(const float* d, size_t n) {
  std::vector<float> h(n);
  cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);
  return h;
}
static double maxdiff(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0;
  for (size_t i = 0; i < a.size(); ++i) m = std::fmax(m, std::fabs(double(a[i]) - double(b[i])));
  return m;
}

int main() {
  const int B = 16, T = 64, H = 4, M = 32, HM = H * M, D = 128;
  const int oU = 0, oG = HM, oP = 2 * HM, oPsi = 3 * HM, oLd = 4 * HM, Nin = 4 * HM + D;
  std::mt19937 g(7);
  std::normal_distribution<float> n01(0.f, 1.f);
  std::vector<float> P(size_t(B) * T * Nin), LW(size_t(B) * T * D), sal(size_t(B) * T * H);
  for (auto& x : P) x = n01(g);
  for (auto& x : LW) x = 0.3f * n01(g);
  for (auto& x : sal) x = scan::sigm(n01(g));
  // CPU reference
  std::vector<float> zr(size_t(B) * T * HM), zi(zr.size()), gm(zr.size()), wv(zr.size());
  std::vector<float> mr(size_t(B) * T * D), mp(mr.size()), ef(size_t(B) * T * H), fi(ef.size()), rt(ef.size());
  for (int idx = 0; idx < B * HM; ++idx) {
    const int b = idx / HM, j = idx % HM;
    float a = 0, c = 0;
    for (int t = 0; t < T; ++t) {
      const size_t row = size_t(b) * T + t;
      const float* pr = &P[row * Nin];
      float gg, w, na, nc;
      scan::osc_step(pr[oG + j], pr[oP + j], pr[oU + j], pr[oPsi + j], 1.0f, a, c, &na, &nc, &gg, &w);
      a = na; c = nc;
      zr[row * HM + j] = a; zi[row * HM + j] = c; gm[row * HM + j] = gg; wv[row * HM + j] = w;
    }
  }
  for (int idx = 0; idx < B * D; ++idx) {
    const int b = idx / D, d = idx % D;
    float m = 0;
    for (int t = 0; t < T; ++t) {
      const size_t row = size_t(b) * T + t;
      const float raw = scan::latch_raw(m, P[row * Nin + oLd + d] + LW[row * D + d], 0.08f, 0.8f, 0.03f);
      m = scan::clamp11(raw);
      mr[row * D + d] = raw; mp[row * D + d] = m;
    }
  }
  for (int idx = 0; idx < B * H; ++idx) {
    const int b = idx / H, h = idx % H;
    float r = 0;
    for (int t = 0; t < T; ++t) {
      const size_t row = size_t(b) * T + t;
      float e, f, rn;
      scan::refrac_step(sal[row * H + h], r, 0.45f, 0.12f, 0.35f, 1.0f, &e, &f, &rn);
      ef[row * H + h] = e; fi[row * H + h] = f; rt[row * H + h] = rn; r = rn;
    }
  }
  // GPU
  float *dP = up(P), *dLW = up(LW), *dS = up(sal);
  std::vector<float> z0(size_t(B) * HM, 0.f), m0(size_t(B) * D, 0.f), r0(size_t(B) * H, 0.f);
  float *dzr0 = up(z0), *dzi0 = up(z0), *dm0 = up(m0), *dr0 = up(r0);
  float *dzr = up(zr), *dzi = up(zi), *dg = up(gm), *dw = up(wv), *dmr = up(mr), *dmp = up(mp), *de = up(ef),
        *df = up(fi), *drt = up(rt);
  int e1 = cuda::osc_scan(B, T, HM, Nin, oG, oP, oU, oPsi, 1.0f, dP, dzr0, dzi0, dzr, dzi, dg, dw);
  int e2 = cuda::latch_scan(B, T, D, Nin, oLd, 0.08f, 0.8f, 0.03f, dP, dLW, dm0, dmr, dmp);
  int e3 = cuda::refrac_scan(B, T, H, 0.45f, 0.12f, 0.35f, 1.0f, dS, dr0, de, df, drt);
  std::printf("cuda status osc=%d latch=%d refrac=%d\n", e1, e2, e3);
  std::printf("max |gpu-cpu|: wave %.3g  z_re %.3g  latch %.3g  eff %.3g  fired %.3g  refractory %.3g\n",
              maxdiff(down(dw, wv.size()), wv), maxdiff(down(dzr, zr.size()), zr), maxdiff(down(dmp, mp.size()), mp),
              maxdiff(down(de, ef.size()), ef), maxdiff(down(df, fi.size()), fi), maxdiff(down(drt, rt.size()), rt));
  std::printf("(fast-math or FMA differences can flip a 'fired' decision that sits exactly at the threshold)\n");
  return 0;
}
