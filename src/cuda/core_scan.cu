// core_scan.cu -- CUDA kernels for the core's recurrent scans. UNTESTED (no GPU / no nvcc on the build box).
// Each thread owns one independent recurrence (one oscillator mode, one latch unit or one head of one stream)
// and walks it over T steps, using exactly the same step functions as the CPU path (elmd/scan_math.hpp).
// Target: RTX 5070 (Blackwell, sm_120) needs CUDA 12.8 or newer.
#include <cuda_runtime.h>

#include "elmd/core_scan_cuda.hpp"
#include "elmd/scan_math.hpp"

namespace elmd {
namespace cuda {

__global__ void k_osc(int B, int T, int HM, int Nin, int oG, int oP, int oU, int oPsi, float inv_tau, const float* P,
                      float* zrs, float* zis, float* zr_o, float* zi_o, float* gam_o, float* wave_o) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= B * HM) return;
  const int b = idx / HM, j = idx % HM;
  float zr = zrs[idx], zi = zis[idx];
  for (int t = 0; t < T; ++t) {
    const size_t row = size_t(b) * T + t;
    const float* pr = P + row * Nin;
    float g, w, nzr, nzi;
    scan::osc_step(pr[oG + j], pr[oP + j], pr[oU + j], pr[oPsi + j], inv_tau, zr, zi, &nzr, &nzi, &g, &w);
    zr = nzr;
    zi = nzi;
    zr_o[row * HM + j] = zr;
    zi_o[row * HM + j] = zi;
    gam_o[row * HM + j] = g;
    wave_o[row * HM + j] = w;
  }
  zrs[idx] = zr;
  zis[idx] = zi;
}

__global__ void k_latch(int B, int T, int D, int Nin, int oLd, float dt, float a, float leak, const float* P,
                        const float* LW, float* ms, float* mraw, float* mpost) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= B * D) return;
  const int b = idx / D, d = idx % D;
  float m = ms[idx];
  for (int t = 0; t < T; ++t) {
    const size_t row = size_t(b) * T + t;
    const float drive = P[row * Nin + oLd + d] + LW[row * D + d];
    const float raw = scan::latch_raw(m, drive, dt, a, leak);
    const float mn = scan::clamp11(raw);
    mraw[row * D + d] = raw;
    mpost[row * D + d] = mn;
    m = mn;
  }
  ms[idx] = m;
}

__global__ void k_refrac(int B, int T, int H, float thr, float decay, float gain, float rmax, const float* sal,
                         float* rs, float* eff, float* fired, float* rt) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= B * H) return;
  const int b = idx / H, h = idx % H;
  float r = rs[idx];
  for (int t = 0; t < T; ++t) {
    const size_t row = size_t(b) * T + t;
    float e, f, rn;
    scan::refrac_step(sal[row * H + h], r, thr, decay, gain, rmax, &e, &f, &rn);
    eff[row * H + h] = e;
    fired[row * H + h] = f;
    rt[row * H + h] = rn;
    r = rn;
  }
  rs[idx] = r;
}

static int finish() {
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return int(e);
  return int(cudaDeviceSynchronize());
}

int osc_scan(int B, int T, int HM, int Nin, int oG, int oP, int oU, int oPsi, float inv_tau, const float* P,
             float* zr_state, float* zi_state, float* zr, float* zi, float* gam, float* wave) {
  const int n = B * HM, bs = 128;
  k_osc<<<(n + bs - 1) / bs, bs>>>(B, T, HM, Nin, oG, oP, oU, oPsi, inv_tau, P, zr_state, zi_state, zr, zi, gam, wave);
  return finish();
}
int latch_scan(int B, int T, int D, int Nin, int oLd, float dt, float a, float leak, const float* P, const float* LW,
               float* m_state, float* mraw, float* mpost) {
  const int n = B * D, bs = 128;
  k_latch<<<(n + bs - 1) / bs, bs>>>(B, T, D, Nin, oLd, dt, a, leak, P, LW, m_state, mraw, mpost);
  return finish();
}
int refrac_scan(int B, int T, int H, float thr, float decay, float gain, float rmax, const float* sal,
                float* r_state, float* eff, float* fired, float* rt) {
  const int n = B * H, bs = 64;
  k_refrac<<<(n + bs - 1) / bs, bs>>>(B, T, H, thr, decay, gain, rmax, sal, r_state, eff, fired, rt);
  return finish();
}

}  // namespace cuda
}  // namespace elmd
