// SPDX-License-Identifier: Apache-2.0
// From a target layer's input to its experts' work plan for a round's six rows, in one launch: the router's 384 scores
// a row, a quarter on each of a stage's four cards; each row's six experts and their weights; the 36 routes in the
// order of their experts. The bytes of v41retry's gate6, deepseek_v41_router.py's _live_pick6 / _astra_pick6 and
// v41astra's group6.
//
// Why: they are three small launches with a wait after each, and nothing else of the layer can go on meanwhile. The
// score of an expert is 5,120 products in 640 short chains: a quarter of the experts is a quarter of the time.
//
// The mailbox holds one launch and has no turns. A score may be written again only after all four cards have taken
// the last one: between two launches of this kernel the caller must have a four-card sum on the same stream (every
// layer has two), which no card passes before all have finished this launch.
//
// Waiting blocks: six, and they come after the 48 that never wait. Any seven free units keep it moving.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {
constexpr int Rows = 6, Hidden = 5120, Experts = 384, Top = 6, Routes = Rows * Top;
constexpr int Cards = 4, Share = Experts / Cards, Pair = 2, Senders = Share / Pair;
constexpr int Groups = 20, Parts = 4, Wide = 8, Fold = Groups * Wide, Warps = Experts / 32;
constexpr unsigned Empty = 0xffffffffu;  // a NaN that no sum makes

struct Args {
  unsigned* box[Cards];  // [6, 384] and one word that only test builds write
  int rank;
  const half* x;           // [6, 5120]
  const uint16_t* weight;  // BF16 [384, 5120]
  const float* bias;       // [384]
  const int *tokens, *drafts;  // null: every row is live
  int dead;                    // a draft with this id takes row 0's route (live_rows.py)
  const int* place;            // [384] the experts' places on the card
  int *routes, *rows_done;     // work: [36] the places in the rows' order, and how many rows are written; 0 between launches
  float* probs;                // [6, 6]
  int *ids, *perm, *groups, *starts;  // [6, 6], [36], [36], [37]
};

__device__ __forceinline__ void send(unsigned* dst, unsigned a, unsigned b) {
  asm volatile("st.volatile.global.v2.b32 [%0], {%1,%2};" : : "l"(dst), "r"(a), "r"(b) : "memory");
}
__device__ __forceinline__ unsigned bits(float score) {
  const unsigned word = __float_as_uint(score);
  return word == Empty ? 0x7fffffffu : word;
}

// Two experts a block, 160 threads each. Twenty groups of eight threads: a group folds 256 products, eight in a chain,
// and thread i has the chains i, i + 8, i + 16 and i + 24 of the 32. Chain 0 meets 16, then 8, 4, 2, 1. Then four
// groups at a time, (0 + 2) + (1 + 3), and the five of those in order. The block's last 64 threads have nothing to fold.
__device__ __forceinline__ void fold(const Args& a, float (&part)[Pair][Rows][Groups]) {
  if (threadIdx.x >= Pair * Fold) return;
  const int one = threadIdx.x / Fold, t = threadIdx.x % Fold, lane = t % Wide, start = (t / Wide * 32 + lane) * 8;
  const int first = a.rank * Share + blockIdx.x * Pair;
  const uint4* weight = reinterpret_cast<const uint4*>(a.weight + (first + one) * Hidden + start);
  const uint4* from = reinterpret_cast<const uint4*>(a.x + start);
  uint4 b[Parts], v[Parts];
#pragma unroll
  for (int p = 0; p < Parts; ++p) b[p] = __ldcs(weight + p * Wide);
#pragma unroll
  for (int p = 0; p < Parts; ++p) v[p] = __ldg(from + p * Wide);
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
        const float value = __half2float(reinterpret_cast<const half*>(&v[p])[i]);
        dot[p] = fmaf(value, __uint_as_float(unsigned(reinterpret_cast<const uint16_t*>(&b[p])[i]) << 16), dot[p]);
      }
    float sum = __fadd_rn(__fadd_rn(dot[0], dot[2]), __fadd_rn(dot[1], dot[3]));
#pragma unroll
    for (int k = Wide / 2; k; k /= 2) sum = __fadd_rn(sum, __shfl_xor_sync(~0u, sum, k, Wide));
    if (!lane) part[one][r][t / Wide] = sum;
#pragma unroll
    for (int p = 0; p < Parts; ++p) v[p] = next[p];
  }
}
__device__ __forceinline__ void scores(const Args& a, float (&part)[Pair][Rows][Groups]) {
  fold(a, part);
  __syncthreads();
  const int row = threadIdx.x, first = a.rank * Share + blockIdx.x * Pair;
  if (row >= Rows) return;
  const bool dead = a.tokens && row && a.tokens[row] == a.dead && *a.drafts;
  unsigned out[Pair];
#pragma unroll 1
  for (int e = 0; e < Pair; ++e) {
    float total = 0.f;
#pragma unroll 1
    for (int g = 0; g < Groups / 4; ++g) {
      const float4 s = reinterpret_cast<const float4*>(part[e][dead ? 0 : row])[g];
      total = __fadd_rn(total, __fadd_rn(__fadd_rn(s.x, s.z), __fadd_rn(s.y, s.w)));
    }
    out[e] = bits(total);
  }
#pragma unroll
  for (int c = 0; c < Cards; ++c) send(a.box[c] + row * Experts + first, out[0], out[1]);
}

struct Row {
  long long best[Warps];
  float value[8];
  int chosen[Top], last, slot[Routes], fresh[Routes];
};
__device__ __forceinline__ long long top(long long v) {
#pragma unroll 1
  for (int s = 16; s; s >>= 1) v = max(v, __shfl_xor_sync(~0u, v, s));
  return v;
}

// The routes in the order of their experts' places, equal ones as they came: perm. The k-th expert's place and its
// first route: groups[k], starts[k]; after the last expert 0 and 36.
__device__ __forceinline__ void plan(const Args& a, Row& s) {
  const int i = threadIdx.x;
  if (i < Routes) s.slot[i] = const_cast<const volatile int*>(a.routes)[i];
  __syncthreads();
  const int mine = i < Routes ? s.slot[i] : 0;
  int before = 0, twin = 0;
  if (i < Routes) {
#pragma unroll 1
    for (int j = 0; j < Routes; ++j) {
      const int other = s.slot[j];
      before += other < mine || (other == mine && j < i);
      twin += other == mine && j < i;
    }
    s.fresh[i] = !twin;
    a.perm[before] = i;
  }
  __syncthreads();
  if (i > Routes) return;
  int group = 0, all = 0;
#pragma unroll 1
  for (int j = 0; j < Routes; ++j) group += s.fresh[j] && s.slot[j] < mine, all += s.fresh[j];
  if (i < Routes && !twin) a.groups[group] = mine, a.starts[group] = before;
  if (i >= all) {
    a.starts[i] = Routes;
    if (i < Routes) a.groups[i] = 0;
  }
}

// One row, one thread an expert. Six times: the largest score + bias, the lowest id on a tie.
__device__ __forceinline__ void pick(const Args& a, Row& s) {
  const int row = blockIdx.x - Senders, e = threadIdx.x, lane = e & 31;
  volatile unsigned* mail = a.box[a.rank] + row * Experts + e;
  unsigned word;
  do {
    word = *mail;
  } while (word == Empty);
  *mail = Empty;
  const float g = __uint_as_float(word);
  float score = g;
  if (!(g > 20.f)) {
    float ex;
    asm("ex2.approx.f32 %0,%1;" : "=f"(ex) : "f"(__fmul_rn(fminf(g, 20.f), __uint_as_float(0x3fb8aa3b))));
    score = logf(__fadd_rn(1.f, ex));
  }
  asm("sqrt.approx.ftz.f32 %0,%1;" : "=f"(score) : "f"(score));
  const int sum = __float_as_int(__fadd_rn(score, __ldg(a.bias + e))), order = sum >= 0 ? sum : sum ^ 0x7fffffff;
  long long key = (static_cast<long long>(order) << 32) | (511 - e);
  if (e < 8) s.value[e] = 0.f;
#pragma unroll 1
  for (int j = 0; j < Top; ++j) {
    const long long mine = top(key);
    if (!lane) s.best[e / 32] = mine;
    __syncthreads();
    const int id = 511 - int(top(lane < Warps ? s.best[lane] : INT64_MIN) & 0xffffffffll);
    if (e == id) key = INT64_MIN, s.value[j] = score, s.chosen[j] = id;
    __syncthreads();
  }
  if (e < Top) {
    const float total = __fadd_rn(__fadd_rn(__fadd_rn(s.value[0], s.value[4]), __fadd_rn(s.value[2], s.value[6])),
                                  __fadd_rn(__fadd_rn(s.value[1], s.value[5]), __fadd_rn(s.value[3], s.value[7])));
    float part;
    asm("div.full.f32 %0,%1,%2;" : "=f"(part) : "f"(s.value[e]), "f"(__fadd_rn(total, 1e-20f)));
    a.probs[row * Top + e] = __fmul_rn(part, 1.5f);
    a.ids[row * Top + e] = s.chosen[e];
    a.routes[row * Top + e] = a.place[s.chosen[e]];
  }
  __threadfence();
  __syncthreads();
  if (!e) {
    s.last = atomicAdd(a.rows_done, 1) == Rows - 1;
    __threadfence();  // the other rows' routes were written before their counts
  }
  __syncthreads();
  if (!s.last) return;
  if (!e) *a.rows_done = 0;
  plan(a, s);
}

__global__ void __launch_bounds__(Experts) slim_route4_kernel(const __grid_constant__ Args a) {
  __shared__ __align__(16) float data[Pair][Rows][Groups];
  static_assert(sizeof(Row) <= sizeof(data) && Pair * Fold <= Experts);
  if (blockIdx.x < Senders)
    scores(a, data);
  else
    pick(a, *reinterpret_cast<Row*>(data));
}
}  // namespace

// The bytes a card's mailbox takes, and a new mailbox: every score "not there yet".
extern "C" long long slim_route4_bytes() { return (Rows * Experts + 4) * sizeof(unsigned); }
extern "C" int slim_route4_open(void* box) {
  if (const auto rc = cudaMemset(box, 0xff, Rows * Experts * sizeof(unsigned))) return rc;
  return cudaMemset(static_cast<unsigned*>(box) + Rows * Experts, 0, 4 * sizeof(unsigned));
}
// box: the four cards' mailboxes. at: x, weight, bias, tokens, drafts, place, routes, rows_done, probs, ids, perm, groups, starts.
extern "C" int slim_route4(int rank, void* const* box, void* const* at, int dead, cudaStream_t stream) {
  Args a{};
  for (int i = 0; i < Cards; ++i) a.box[i] = static_cast<unsigned*>(box[i]);
  a.rank = rank, a.dead = dead;
  a.x = static_cast<const half*>(at[0]), a.weight = static_cast<const uint16_t*>(at[1]), a.bias = static_cast<const float*>(at[2]);
  a.tokens = static_cast<const int*>(at[3]), a.drafts = static_cast<const int*>(at[4]), a.place = static_cast<const int*>(at[5]);
  a.routes = static_cast<int*>(at[6]), a.rows_done = static_cast<int*>(at[7]), a.probs = static_cast<float*>(at[8]);
  a.ids = static_cast<int*>(at[9]), a.perm = static_cast<int*>(at[10]), a.groups = static_cast<int*>(at[11]), a.starts = static_cast<int*>(at[12]);
  slim_route4_kernel<<<Senders + Rows, Experts, 0, stream>>>(a);
  return cudaGetLastError();
}
