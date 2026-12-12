// PolyhedronSurface without CGAL (ELMM_WITH_CGAL=OFF): obstacles from OFF files are rejected.

#include <stdexcept>

#include "geometry/polyhedron.hpp"

namespace elmm {

struct PolyhedronSurface::Impl {};

PolyhedronSurface::PolyhedronSurface(const std::string& off_file) {
  throw std::runtime_error("Unsupported configuration: obstacle file " + off_file +
                           " (elmm-gpu was built with ELMM_WITH_CGAL=OFF)");
}
PolyhedronSurface::~PolyhedronSurface() = default;
bool PolyhedronSurface::inside(const Point3&, const Point3&) const { return false; }
Point3 PolyhedronSurface::closest(const Point3& q) const { return q; }
void PolyhedronSurface::bbox(Point3& min, Point3& max) const { min = max = {0, 0, 0}; }

}  // namespace elmm
