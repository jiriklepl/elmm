// CGAL implementation of PolyhedronSurface: the same kernel, data structures and
// queries as ELMM's src/cgal_polyhedra.cc, so that cells are classified identically.

#include <cstddef>
#include <fstream>
#include <iterator>
#include <list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include <CGAL/AABB_face_graph_triangle_primitive.h>
#include <CGAL/AABB_traits_3.h>
#include <CGAL/AABB_tree.h>
#include <CGAL/Polyhedron_3.h>
#include <CGAL/Simple_cartesian.h>

#include <CGAL/Bbox_3.h>
#include <CGAL/boost/graph/graph_traits_Polyhedron_3.h>
#include "geometry/polyhedron.hpp"

namespace elmm {

namespace {
using K = CGAL::Simple_cartesian<double>;
using Point = K::Point_3;
using Vector = K::Vector_3;
using Segment = K::Segment_3;
using Polyhedron = CGAL::Polyhedron_3<K>;
using Primitive = CGAL::AABB_face_graph_triangle_primitive<Polyhedron>;
using Traits = CGAL::AABB_traits_3<K, Primitive>;
using Tree = CGAL::AABB_tree<Traits>;
using SegmentIntersection = std::optional<Tree::Intersection_and_primitive_id<Segment>::Type>;
}  // namespace

struct PolyhedronSurface::Impl {
  Polyhedron poly;
  std::unique_ptr<Tree> tree;
};

PolyhedronSurface::PolyhedronSurface(const std::string& off_file) : impl_(std::make_unique<Impl>()) {
  std::ifstream in(off_file);
  if (!in) throw std::runtime_error("Error reading file " + off_file + ".");
  try {
    in >> impl_->poly;
  } catch (...) {
    throw std::runtime_error("Error reading file " + off_file + ".");
  }
  if (in.fail()) throw std::runtime_error("Error reading file " + off_file + " (not a valid OFF polyhedron).");
  Polyhedron const& p = impl_->poly;
  if (p.size_of_facets() == 0 || p.size_of_halfedges() == 0 || p.size_of_vertices() == 0)
    throw std::runtime_error("Error reading file " + off_file + ", it appears to be empty.");
  // The tree's primitives are the first three vertices of each face: ELMM silently uses
  // wrong surfaces for other polygons.
  if (!p.is_pure_triangle())
    throw std::runtime_error("The polyhedron in " + off_file + " has faces that are not triangles; triangulate it.");
  impl_->tree = std::make_unique<Tree>(faces(p).first, faces(p).second, p);
  // build both search structures now: the cells are classified by several threads
  impl_->tree->build();
  impl_->tree->accelerate_distance_queries();
}

PolyhedronSurface::~PolyhedronSurface() = default;

bool PolyhedronSurface::inside(const Point3& q, const Point3& ref) const {
  const Segment seg(Point(q[0], q[1], q[2]), Point(ref[0], ref[1], ref[2]));
  std::list<SegmentIntersection> intersections;
  impl_->tree->all_intersections(seg, std::back_inserter(intersections));
  std::vector<Point> points;
  for (const auto& op : intersections) {
    if (!op.has_value()) continue;
    if (const Point* pt = std::get_if<Point>(&op->first)) points.push_back(*pt);
  }
  int n_dist = 0;
  for (std::size_t i = 0; i < points.size(); ++i) {
    bool distinct = true;
    for (std::size_t j = 0; j < i; ++j) {
      const Vector v = points[i] - points[j];
      distinct = v.squared_length() > 1e-10;
      if (!distinct) break;
    }
    if (distinct) n_dist += 1;
  }
  return n_dist % 2 == 1;  // infinity_outside
}

Point3 PolyhedronSurface::closest(const Point3& q) const {
  const Point c = impl_->tree->closest_point(Point(q[0], q[1], q[2]));
  return {c.x(), c.y(), c.z()};
}

void PolyhedronSurface::bbox(Point3& min, Point3& max) const {
  const CGAL::Bbox_3 b = impl_->tree->bbox();
  min = {b.xmin(), b.ymin(), b.zmin()};
  max = {b.xmax(), b.ymax(), b.zmax()};
}

}  // namespace elmm
