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
#include <set>
#include <string>
#include <utility>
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
  [[nodiscard]] bool is_object() const { return !nested.empty(); }
};
struct TreeObject {
  std::string name;
  std::vector<TreeField> fields;
  // Exact (case-sensitive) name, as ELMM; of repeated fields the last one counts, as in ELMM.
  [[nodiscard]] const TreeField* find(const std::string& field) const;
};

std::vector<TreeObject> parse_tree_file(const std::string& path);
std::vector<TreeObject> parse_tree_string(const std::string& text);

// Reads the fields of one tree object and keeps track of the ones it reads. ELMM skips
// fields it does not know, so a misspelt name would silently keep its default; read_fields()
// therefore rejects every field that was neither read nor ignored.
class FieldReader {
 public:
  explicit FieldReader(const TreeObject& o) : o_(o), read_(o.fields.size(), false) {}
  [[nodiscard]] const TreeObject& object() const { return o_; }
  // The field (as TreeObject::find), marked read with every other field of its name; nullptr if absent.
  const TreeField* read(const std::string& name);
  // Calls f(field) if the field is present.
  template <class F>
  void read(const std::string& name, const F& f) {
    if (const TreeField* fld = read(name)) f(*fld);
  }
  // Whether the field is present. Does not mark it read.
  [[nodiscard]] bool has(const std::string& name) const { return o_.find(name) != nullptr; }
  // Accepts the field without using it (the caller says why ELMM's value has no effect here).
  void ignore(const std::string& name) { (void)read(name); }
  // Throws, naming the field, the object and `file`, for the first field neither read nor ignored.
  void reject_unread(const std::string& file) const;

 private:
  const TreeObject& o_;
  std::vector<bool> read_;
};

// Runs f(FieldReader&) over the fields of `o`, then rejects the fields it left unread.
template <class F>
void read_fields(const TreeObject& o, const std::string& file, const F& f) {
  FieldReader r(o);
  f(r);
  r.reject_unread(file);
}

// ---- 3. namelists -------------------------------------------------------------
// Returns key -> value (keys lower-cased, e.g. "store%avg_u").
std::map<std::string, std::string> parse_namelist_file(const std::string& path, const std::string& group);

// Reads the assignments of one namelist group and keeps track of the keys it reads.
class NamelistReader {
 public:
  explicit NamelistReader(std::map<std::string, std::string> kv) : kv_(std::move(kv)) {}
  // The value of `key` (lower case), marked read; nullptr if absent.
  const std::string* read(const std::string& key);
  // Calls f(value) if the key is present.
  template <class F>
  void read(const std::string& key, const F& f) {
    if (const std::string* v = read(key)) f(*v);
  }
  // Accepts the key without using it (the caller says why ELMM's value has no effect here).
  void ignore(const std::string& key) { (void)read(key); }
  // The keys that were neither read nor ignored, in alphabetical order.
  [[nodiscard]] std::vector<std::string> unread() const;

 private:
  std::map<std::string, std::string> kv_;
  std::set<std::string> read_;
};

bool file_exists(const std::string& path);

}  // namespace elmm::conf
