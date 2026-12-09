// elmd/core_scan_cuda.hpp -- CUDA versions of the core's three recurrent scans (oscillator, latch, refractory).
// UNTESTED: written on a box with no GPU and no CUDA toolkit. Compiled only when CMake finds nvcc.
// All pointers are DEVICE pointers, fp32, same layouts as the CPU code in src/models/core_model.cpp:
//   P     [B*T][Nin]  fused input projection (row = b*T + t)
//   osc   : z state [B][HM] (in/out), outputs zr, zi, gam, wave [B*T][HM]
//   latch : m state [B][D]  (in/out), drive = P[row][oLd+d] + LW[row][d], outputs mraw, mpost [B*T][D]
//   refrac: r state [B][H]  (in/out), salience input sal [B*T][H], outputs eff, fired, rt [B*T][H]
#pragma once

namespace elmd {
namespace cuda {

int osc_scan(int B, int T, int HM, int Nin, int oG, int oP, int oU, int oPsi, float inv_tau, const float* P,
             float* zr_state, float* zi_state, float* zr, float* zi, float* gam, float* wave);
int latch_scan(int B, int T, int D, int Nin, int oLd, float dt, float a, float leak, const float* P, const float* LW,
               float* m_state, float* mraw, float* mpost);
int refrac_scan(int B, int T, int H, float thr, float decay, float gain, float rmax, const float* sal,
                float* r_state, float* eff, float* fired, float* rt);

}  // namespace cuda
}  // namespace elmd
