#pragma once

// The ELMM release build runs in single precision (`prec=sp`, knd=real32) and
// consumer/workstation Ampere/Blackwell GPUs have 1/64-rate FP64, so `real`
// defaults to float. Build with -DELMM_DOUBLE_PRECISION=ON for double.
namespace elmm {
#ifdef ELMM_DOUBLE_PRECISION
using real = double;
#else
using real = float;
#endif
}  // namespace elmm
