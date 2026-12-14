#pragma once

#include <cassert>

#include "core/precision.hpp"

namespace elmm {

template <class T, class Op>
__device__ __forceinline__ T warp_reduce(T v, Op op) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = op(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// Block-wide reduction; the result is valid in all threads. The block must consist of
// whole warps (blockDim.x*y*z a multiple of 32, at most 1024): the warp shuffles use a full mask.
template <class T, class Op>
__device__ T block_reduce(T v, Op op, T identity) {
  __shared__ T partial[32];
  const int tid = int(threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z));
  const int nthreads = int(blockDim.x * blockDim.y * blockDim.z);
  assert(nthreads % 32 == 0 && nthreads <= 1024);
  v = warp_reduce(v, op);
  __syncthreads();  // protect `partial` from a previous call
  if ((tid & 31) == 0) partial[tid >> 5] = v;
  __syncthreads();
  const int nwarps = (nthreads + 31) >> 5;
  v = tid < nwarps ? partial[tid] : identity;
  if (tid < 32) v = warp_reduce(v, op);
  if (tid == 0) partial[0] = v;
  __syncthreads();
  return partial[0];
}

__device__ __forceinline__ real block_reduce_sum(real v) {
  return block_reduce(v, [](real a, real b) { return a + b; }, real(0));
}
__device__ __forceinline__ real block_reduce_max(real v) {
  return block_reduce(v, [](real a, real b) { return a > b ? a : b; }, real(0));
}

// atomicMax for non-negative floating point values (bit patterns are ordered). The sign bit
// is cleared, so that -0.0 counts as 0 (and not as the largest pattern).
__device__ __forceinline__ void atomic_max_nonneg(float* addr, float v) {
  atomicMax(reinterpret_cast<unsigned int*>(addr), __float_as_uint(v) & 0x7fffffffU);
}
__device__ __forceinline__ void atomic_max_nonneg(double* addr, double v) {
  atomicMax(reinterpret_cast<unsigned long long*>(addr),
            static_cast<unsigned long long>(__double_as_longlong(v)) & 0x7fffffffffffffffULL);
}

}  // namespace elmm
