#pragma once

// Closed triangulated surface read from an OFF file, with the queries ELMM's
// cgal_polyhedra.cc provides (CGAL AABB tree, double precision). Implemented in
// polyhedron_cgal.cpp; without CGAL (ELMM_WITH_CGAL=OFF) opening a file throws.

#include <array>
#include <memory>
#include <string>

namespace elmm {

using Point3 = std::array<double, 3>;

class PolyhedronSurface {
 public:
  explicit PolyhedronSurface(const std::string& off_file);  // polyhedron_from_file
  ~PolyhedronSurface();
  PolyhedronSurface(const PolyhedronSurface&) = delete;
  PolyhedronSurface& operator=(const PolyhedronSurface&) = delete;

  // polyhedron_inside with infinity_outside: the number of distinct points (closer
  // than 1e-5 counts as the same) where the segment query--outside_ref crosses the
  // surface is odd. Segments lying in a face do not count.
  [[nodiscard]] bool inside(const Point3& query, const Point3& outside_ref) const;
  [[nodiscard]] Point3 closest(const Point3& query) const;  // polyhedron_closest
  void bbox(Point3& min, Point3& max) const;   // polyhedron_bbox

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace elmm
