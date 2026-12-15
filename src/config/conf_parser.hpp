#pragma once

// Parsers for the three ELMM configuration file formats:
//  1. "get" files (main.conf, grid.conf, large_scale.conf): every value is
//     preceded by two comment lines (Fortran `read(unit,'(/)')` + list-directed read).
//  2. Tree-object files (boundconds.conf, les.conf, time_stepping.conf, frames.conf):
//       name( field = value, field = [a, b], field = (nested = 1) )
//     with `!` and `#` comments (see ELMM strings.f90, module ParseTrees).
//  3. Fortran namelists (output.conf: `&output store%avg_U = 3 /`).

#include <map>
#include <optional>
#include <string>
#include <vector>

namespace elmm::conf {

std::string trim(const std::string& s);
std::string downcase(std::string s);

// ---- 1. positional "get" files -------------------------------------------
class GetFile {
 public:
  explicit GetFile(const std::string& path);
  // Skips two lines and returns the first list-directed token of the next non-blank line.
  std::string next_token();
  double next_real();
  long next_int();
  bool next_logical();
  [[nodiscard]] bool at_end() const { return pos_ >= lines_.size(); }

 private:
  std::vector<std::string> lines_;
  std::size_t pos_ = 0;
  std::string path_;
};

// Fortran list-directed scalar conversions.
double parse_real(const std::string& s);
long parse_int(const std::string& s);
bool parse_logical(const std::string& s);
std::vector<std::string> split_list(const std::string& s);  // "[a, b, c]" -> {"a","b","c"}

// ---- 2. tree objects --------------------------------------------------------
struct TreeObject;
struct TreeField {
  std::string name;
  std::string value;  // raw text for scalar / array values (arrays keep brackets)
  std::vector<TreeObject> nested;  // non-empty if the value is "( ... )"
  mutable bool looked_up = false;  // set by TreeObject::find, to find the fields nothing reads
  [[nodiscard]] bool is_object() const { return !nested.empty(); }
};
struct TreeObject {
  std::string name;
  std::vector<TreeField> fields;
  // Exact (case-sensitive) name, as ELMM; of repeated fields the last one counts, as in ELMM.
  // Marks every field of that name as looked up.
  [[nodiscard]] const TreeField* find(const std::string& field) const;
  // Throws, naming the field, the object and `file`, if a field was never looked up with find().
  void reject_unread_fields(const std::string& file) const;
};

std::vector<TreeObject> parse_tree_file(const std::string& path);
std::vector<TreeObject> parse_tree_string(const std::string& text);

// ---- 3. namelists -------------------------------------------------------------
// Returns key -> value (keys lower-cased, e.g. "store%avg_u").
std::map<std::string, std::string> parse_namelist_file(const std::string& path, const std::string& group);

bool file_exists(const std::string& path);

}  // namespace elmm::conf
