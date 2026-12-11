#pragma once

// Vertical profile files (vertical_profiles.f90 Profiles_Save): profu.txt,
// profuu.txt, ..., profother.txt, written with gfortran's list-directed and
// g0 number formats.

#include <string>
#include <vector>

#include "config/config.hpp"
#include "core/grid.hpp"

namespace elmm {

// gfortran list-directed output of one real (leading separator included).
std::string fortran_list_real(real x);
// gfortran g0 edit descriptor of one real.
std::string fortran_g0(real x);

// Horizontal sums [quantity][level] (levels 0..nz+1, see ProfileQuantity) are
// reduced to means and written into `dir` (which must exist). `nth` > 0 adds
// the "-<nth>" suffix of instantaneous profiles.
void save_profiles(const Config& c, const HostGrid& g, std::vector<real> sums, const std::string& dir, long nth);

}  // namespace elmm
