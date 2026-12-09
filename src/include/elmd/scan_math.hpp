// elmd/scan_math.hpp -- per-element step math of the core's recurrent scans, shared by the CPU model
// (src/models/core_model.cpp) and the CUDA kernels (src/cuda/core_scan.cu) so both compute the same thing.
#pragma once
#include <cmath>

#if defined(__CUDACC__)
#define ELMD_HD __host__ __device__
#else
#define ELMD_HD
#endif

namespace elmd {
namespace scan {

ELMD_HD inline float f_exp(float x) { return expf(x); }
ELMD_HD inline double f_exp(double x) { return exp(x); }
ELMD_HD inline float f_cos(float x) { return cosf(x); }
ELMD_HD inline double f_cos(double x) { return cos(x); }
ELMD_HD inline float f_sin(float x) { return sinf(x); }
ELMD_HD inline double f_sin(double x) { return sin(x); }
ELMD_HD inline float f_pow(float x, float y) { return powf(x, y); }
ELMD_HD inline double f_pow(double x, double y) { return pow(x, y); }

template <class R>
ELMD_HD inline R sigm(R x) { return R(1) / (R(1) + f_exp(-x)); }

// Oscillatory track, one mode, one step (compute_bloat.pdf section "DUAL-TIMESCALE STATE UPDATE").
//   gamma = sigmoid(p_gamma)^(1/tau)     tau = decay_timescale_scale knob (1 = neutral)
//   z_t   = gamma * e^{i dphi} * z_{t-1} + (1 - gamma) * u        (paper: + u; see DEVIATIONS.md D2)
//   wave  = Re(z_t) cos(psi) + Im(z_t) sin(psi)
template <class R>
ELMD_HD inline void osc_step(R p_gamma, R dphi, R u, R psi, R inv_tau, R zr_prev, R zi_prev, R* zr, R* zi,
                             R* gamma_out, R* wave) {
  const R s = sigm(p_gamma);
  const R g = (inv_tau == R(1)) ? s : f_pow(s, inv_tau);
  const R c = f_cos(dphi), sn = f_sin(dphi);
  const R a = g * (c * zr_prev - sn * zi_prev) + (R(1) - g) * u;
  const R b = g * (sn * zr_prev + c * zi_prev);
  *zr = a;
  *zi = b;
  *gamma_out = g;
  *wave = a * f_cos(psi) + b * f_sin(psi);
}

// Bistable latch, one unit, one step (paper's clamped double-well):
//   m_raw = m + dt * (a m (1 - m^2) - leak m + drive);   m' = clamp(m_raw, -1, 1)
template <class R>
ELMD_HD inline R latch_raw(R m, R drive, R dt, R a, R leak) {
  return m + dt * (a * m * (R(1) - m * m) - leak * m + drive);
}
template <class R>
ELMD_HD inline R clamp11(R x) { return x < R(-1) ? R(-1) : (x > R(1) ? R(1) : x); }

// Refractory-gated salience, one head, one step (paper section 2):
//   eff = clamp(sal - r_prev, 0, 1); fired = eff > thr; r = clamp((1-decay) r_prev + gain*fired, 0, rmax)
template <class R>
ELMD_HD inline void refrac_step(R sal, R r_prev, R thr, R decay, R gain, R rmax, R* eff, R* fired, R* r) {
  R e = sal - r_prev;
  e = e < R(0) ? R(0) : (e > R(1) ? R(1) : e);
  const R f = e > thr ? R(1) : R(0);
  R rn = (R(1) - decay) * r_prev + gain * f;
  rn = rn < R(0) ? R(0) : (rn > rmax ? rmax : rn);
  *eff = e;
  *fired = f;
  *r = rn;
}

// Surrogate derivative for the Heaviside "fired" step: fast-sigmoid derivative 1/(1+beta|x|)^2
// (SuperSpike, Zenke & Ganguli 2018, doi:10.1162/neco_a_01086; review: Neftci, Mostafa & Zenke 2019, arXiv:1901.09948)
template <class R>
ELMD_HD inline R surrogate(R x, R beta) {
  const R ax = x < R(0) ? -x : x;
  const R d = R(1) + beta * ax;
  return R(1) / (d * d);
}

}  // namespace scan
}  // namespace elmd
