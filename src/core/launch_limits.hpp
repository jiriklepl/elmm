#pragma once

// The grid extents that the kernels' launch shapes allow. CUDA limits a launch to 65535
// blocks along y and along z; the configuration is checked against these bounds before
// anything is allocated.

namespace elmm {

inline constexpr int kMaxBlocksYZ = 65535;

// pressure_kernels.cu: blocks of 32 x kPressureBlockY x 2 threads over x, y and z, the
// fewest threads along y of all kernels that map the y extent to blocks
inline constexpr int kPressureBlockY = 4;
inline constexpr int kMaxNy = kMaxBlocksYZ * kPressureBlockY;

// momentum_kernels.cu: the fused stage prologue launches up to
// kProloguePlanesPerLevel * nz + 1 blocks along z
inline constexpr int kProloguePlanesPerLevel = 4;
inline constexpr int kMaxNz = (kMaxBlocksYZ - 1) / kProloguePlanesPerLevel;

}  // namespace elmm
