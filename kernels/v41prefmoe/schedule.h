// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cassert>
#ifdef __CUDACC__
#define KOPT_HD __host__ __device__
#else
#define KOPT_HD
#endif
namespace kopt1105 {
struct TilePosition { int member; int column; };

// Adjacent CTAs reuse the same N/K weight slab across a small M group.
// Groups may straddle an expert boundary; this affects locality, not ownership.
// All live tasks remain a permutation; no tickets or global synchronization.
template<int Group>
KOPT_HD inline TilePosition map_task(int task, int members, int columns) {
  static_assert(Group > 0);
  assert(members > 0 && columns > 0 && task >= 0 && task < members * columns);
  const int base = (task / (Group * columns)) * Group;
  const int remaining = members - base;
  const int width = remaining < Group ? remaining : Group;
  const int local = task - base * columns;
  return {base + local % width, local / width};
}
}  // namespace kopt1105
#undef KOPT_HD
