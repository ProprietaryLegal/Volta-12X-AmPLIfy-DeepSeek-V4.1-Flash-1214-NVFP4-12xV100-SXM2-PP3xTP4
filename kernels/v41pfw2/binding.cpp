// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include "w2.h"

namespace {
using at::Tensor;
void project(const Tensor& x, const Tensor& code, const Tensor& scale,
             const Tensor& global, const Tensor& perm, const Tensor& ids,
             const Tensor& off, Tensor y) {
  TORCH_CHECK(x.is_cuda(), "v41pfw2 requires CUDA");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(prop->major == 7 && prop->minor == 0, "v41pfw2 requires SM70");
  constexpr int n = 5120, k = 576;
  TORCH_CHECK(
      y.dim() == 2 && y.size(0) >= 192 * 6 && y.size(0) % 6 == 0 && y.size(0) <= 4096 * 6,
      "v41pfw2 needs 192..4096 tokens with six routes each");
  const int slots = y.size(0), m = slots / 6;
  auto check = [&](const Tensor& t, at::ScalarType type,
                   at::IntArrayRef shape) {
    TORCH_CHECK(t.device() == x.device() && t.scalar_type() == type &&
                    t.is_contiguous() && t.sizes() == shape,
                "v41pfw2 requires colocated contiguous ", type, " ", shape);
  };
  check(x, at::kHalf, {slots, k});
  check(y, at::kHalf, {slots, n});
  check(code, at::kByte, {384, n, k / 2});
  check(scale, at::kByte, {384, n, k / 32});
  check(global, at::kFloat, {384});
  check(perm, at::kInt, {slots});
  check(ids, at::kInt, {slots});
  check(off, at::kInt, {slots + 1});
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(code.data_ptr()) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(y.data_ptr()) % 8 == 0,
              "unaligned v41pfw2 input or output");
  launch_w2(code.data_ptr(), scale.data_ptr<uint8_t>(),
         global.data_ptr<float>(), x.data_ptr(), y.data_ptr(),
         perm.data_ptr<int>(), ids.data_ptr<int>(), off.data_ptr<int>(), m,
         at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

TORCH_LIBRARY(v41pfw2, m) {
  m.def("w2(Tensor x, Tensor code, Tensor scale, Tensor gs, Tensor perm, "
        "Tensor ids, Tensor off, Tensor(a!) y) -> ()");
}
TORCH_LIBRARY_IMPL(v41pfw2, CUDA, m) { m.impl("w2", &project); }
