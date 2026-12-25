// SPDX-License-Identifier: Apache-2.0
// The router of a target layer's experts for the six rows of a round, in little program: the 384
// scores of a row (v41retry's folded<1, 4>, KERN-1220) and the choice of its six experts
// (deepseek_v41_router.py's _astra_pick6 and _live_pick6). Same order of every sum, same instruction
// for every root, exponential and division: the same bytes.
//
// Why: a compute unit keeps 128 KB of program, and what a layer has beyond it is fetched again in
// every layer. Served, the two have 9.5 and 11.3 KB, because each row and each of the six picks is
// written out. Here they are loops.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int Rows = 6, Hidden = 5120, Experts = 384, Top = 6;

// One block an expert. Twenty groups of eight threads: a group folds 256 products, eight in a chain, and
// thread i has the chains i, i + 8, i + 16 and i + 24 of the 32. Chain 0 meets 16, then 8, 4, 2, 1. Then
// four groups at a time, (0 + 2) + (1 + 3), and the five of those in order.
constexpr int Groups = 20, Parts = 4, Wide = 8;
__global__ void __launch_bounds__(Groups* Wide) slim_gate(const half* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ out) {
  const int group = threadIdx.x / Wide, lane = threadIdx.x % Wide, start = (group * 32 + lane) * 8;
  __shared__ __align__(16) float part[Rows][Groups];
  const uint4* weight = reinterpret_cast<const uint4*>(w + blockIdx.x * Hidden + start);
  const uint4* from = reinterpret_cast<const uint4*>(x + start);
  uint4 b[Parts], a[Parts];
#pragma unroll
  for (int p = 0; p < Parts; ++p) b[p] = __ldcs(weight + p * Wide);
#pragma unroll
  for (int p = 0; p < Parts; ++p) a[p] = __ldg(from + p * Wide);
#pragma unroll 1
  for (int r = 0; r < Rows; ++r) {
    uint4 next[Parts];
    from += Hidden / 8;
    if (r < Rows - 1)  // the next row's inputs come while this row is multiplied
#pragma unroll
      for (int p = 0; p < Parts; ++p) next[p] = __ldg(from + p * Wide);
    float dot[Parts] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
      for (int p = 0; p < Parts; ++p) {
        const float value = __half2float(reinterpret_cast<const half*>(&a[p])[i]);
        dot[p] = fmaf(value, __uint_as_float(unsigned(reinterpret_cast<const uint16_t*>(&b[p])[i]) << 16), dot[p]);
      }
    float sum = __fadd_rn(__fadd_rn(dot[0], dot[2]), __fadd_rn(dot[1], dot[3]));
#pragma unroll
    for (int k = Wide / 2; k; k /= 2) sum = __fadd_rn(sum, __shfl_xor_sync(~0u, sum, k, Wide));
    if (!lane) part[r][group] = sum;
#pragma unroll
    for (int p = 0; p < Parts; ++p) a[p] = next[p];
  }
  __syncthreads();
  const int r = threadIdx.x;
  if (r < Rows) {
    float total = 0.f;
#pragma unroll 1
    for (int g = 0; g < Groups / 4; ++g) {
      const float4 v = reinterpret_cast<const float4*>(part[r])[g];
      total = __fadd_rn(total, __fadd_rn(__fadd_rn(v.x, v.z), __fadd_rn(v.y, v.w)));
    }
    out[r * Experts + blockIdx.x] = total;
  }
}

__device__ __forceinline__ long long top(long long v, int from) {
#pragma unroll 1
  for (int s = from; s; s >>= 1) v = max(v, __shfl_xor_sync(~0u, v, s));
  return v;
}
// One block a row, one thread an expert. Six times: the largest score + bias, the lowest id on a tie.
constexpr int Warps = Experts / 32;
struct Pick {
  const float *logits, *bias;
  const int *tokens, *drafts;  // null: every row is live
  int dead;                    // a draft with this id takes row 0's route (live_rows.py)
  float* probs;
  int* ids;
};
__global__ void __launch_bounds__(Experts) slim_pick(const __grid_constant__ Pick a) {
  const int row = blockIdx.x, e = threadIdx.x, lane = e & 31;
  __shared__ long long best[Warps];
  __shared__ float value[8];
  __shared__ int chosen[Top];
  const bool dead = a.tokens && row && a.tokens[row] == a.dead && *a.drafts;
  const float g = a.logits[(dead ? 0 : row) * Experts + e];
  float score = g;
  if (!(g > 20.f)) {
    float ex;
    asm("ex2.approx.f32 %0,%1;" : "=f"(ex) : "f"(__fmul_rn(fminf(g, 20.f), __uint_as_float(0x3fb8aa3b))));
    score = logf(__fadd_rn(1.f, ex));
  }
  asm("sqrt.approx.ftz.f32 %0,%1;" : "=f"(score) : "f"(score));
  const int bits = __float_as_int(__fadd_rn(score, __ldg(a.bias + e))), order = bits >= 0 ? bits : bits ^ 0x7fffffff;
  long long key = (static_cast<long long>(order) << 32) | (511 - e);
  if (e < 8) value[e] = 0.f;
#pragma unroll 1
  for (int j = 0; j < Top; ++j) {
    const long long mine = top(key, 16);
    if (!lane) best[e / 32] = mine;
    __syncthreads();
    const int id = 511 - int(top(lane < Warps ? best[lane] : INT64_MIN, 16) & 0xffffffffll);
    if (e == id) key = INT64_MIN, value[j] = score, chosen[j] = id;
    __syncthreads();
  }
  if (e < Top) {
    const float total = __fadd_rn(__fadd_rn(__fadd_rn(value[0], value[4]), __fadd_rn(value[2], value[6])),
                                  __fadd_rn(__fadd_rn(value[1], value[5]), __fadd_rn(value[3], value[7])));
    float part;
    asm("div.full.f32 %0,%1,%2;" : "=f"(part) : "f"(value[e]), "f"(__fadd_rn(total, 1e-20f)));
    a.probs[row * Top + e] = __fmul_rn(part, 1.5f);
    a.ids[row * Top + e] = chosen[e];
  }
}
}  // namespace

// Both return the runtime's error.
extern "C" int slim_gate6(const void* x, const void* weight, void* out, cudaStream_t stream) {
  slim_gate<<<Experts, Groups * Wide, 0, stream>>>(static_cast<const half*>(x), static_cast<const uint16_t*>(weight), static_cast<float*>(out));
  return cudaGetLastError();
}
extern "C" int slim_pick6(const void* logits, const void* bias, const void* tokens, const void* drafts, int dead, void* probs, void* ids, cudaStream_t stream) {
  const Pick a{static_cast<const float*>(logits), static_cast<const float*>(bias), static_cast<const int*>(tokens),
               static_cast<const int*>(drafts), dead, static_cast<float*>(probs), static_cast<int*>(ids)};
  slim_pick<<<Rows, Experts, 0, stream>>>(a);
  return cudaGetLastError();
}
