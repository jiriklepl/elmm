#include "config/conf_parser.hpp"

#include <cctype>
#include <cmath>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace elmm::conf {

std::string trim(const std::string& s) {
  std::size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

std::string downcase(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

bool file_exists(const std::string& path) { return std::filesystem::exists(path); }

namespace {

std::string strip_quotes(std::string s) {
  s = trim(s);
  if (s.size() >= 2 && (s.front() == '"' || s.front() == '\'') && s.back() == s.front())
    return s.substr(1, s.size() - 2);
  return s;
}

}  // namespace

// Like a Fortran read, the whole item must be a number (no trailing characters).
double parse_real(const std::string& s0) {
  std::string s = strip_quotes(s0);
  // Fortran exponent letters d/D/q
  for (char& c : s)
    if (c == 'd' || c == 'D' || c == 'q' || c == 'Q') c = 'e';
  std::size_t used = 0;
  double v = 0;
  try {
    v = std::stod(s, &used);
  } catch (const std::exception&) {
    used = 0;
  }
  if (used == 0 || used != s.size()) throw std::runtime_error("invalid real number '" + s0 + "'");
  if (!std::isfinite(v)) throw std::runtime_error("non-finite real number '" + s0 + "'");
  return v;
}

long parse_int(const std::string& s0) {
  const std::string s = strip_quotes(s0);
  std::size_t used = 0;
  long v = 0;
  try {
    v = std::stol(s, &used);
  } catch (const std::exception&) {
    used = 0;
  }
  if (used == 0 || used != s.size()) throw std::runtime_error("invalid integer '" + s0 + "'");
  return v;
}

bool parse_logical(const std::string& s0) {
  std::string s = downcase(strip_quotes(s0));
  if (!s.empty() && s[0] == '.') s = s.substr(1);
  if (s.empty()) throw std::runtime_error("empty logical value");
  if (s[0] == 't') return true;
  if (s[0] == 'f') return false;
  // ELMM's lget accepts integers as well (nonzero = true)
  return std::stol(s) != 0;
}

std::vector<std::string> split_list(const std::string& s0) {
  std::string s = trim(s0);
  if (!s.empty() && (s.front() == '[' || s.front() == '(')) s = s.substr(1);
  if (!s.empty() && (s.back() == ']' || s.back() == ')')) s.pop_back();
  std::vector<std::string> out;
  std::string cur;
  for (const char c : s) {
    if (c == ',') {
      out.push_back(strip_quotes(cur));
      cur.clear();
    } else {
      cur += c;
    }
  }
  if (!trim(cur).empty()) out.push_back(strip_quotes(cur));
  return out;
}

// ---------------------------------------------------------------------------
GetFile::GetFile(const std::string& path) : path_(path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::string line;
  while (std::getline(f, line)) lines_.push_back(line);
}

std::string GetFile::next_token() {
  pos_ += 2;  // read(unit,fmt='(/)') skips two records
  // list-directed read skips empty records
  while (pos_ < lines_.size() && trim(lines_[pos_]).empty()) ++pos_;
  if (pos_ >= lines_.size()) throw std::runtime_error("unexpected end of file " + path_);
  std::string line = trim(lines_[pos_++]);
  // first token separated by blank or comma
  std::size_t e = 0;
  if (!line.empty() && (line[0] == '"' || line[0] == '\'')) {
    e = line.find(line[0], 1);
    return line.substr(1, e == std::string::npos ? std::string::npos : e - 1);
  }
  while (e < line.size() && !std::isspace(static_cast<unsigned char>(line[e])) && line[e] != ',' && line[e] != '!') ++e;
  return line.substr(0, e);
}

double GetFile::next_real() { return parse_real(next_token()); }
long GetFile::next_int() { return parse_int(next_token()); }
bool GetFile::next_logical() { return parse_logical(next_token()); }

// ---------------------------------------------------------------------------
const TreeField* TreeObject::find(const std::string& field) const {
  const TreeField* last = nullptr;
  for (const auto& f : fields)
    if (f.name == field) last = &f;
  return last;
}

const TreeField* FieldReader::read(const std::string& name) {
  const TreeField* last = nullptr;
  for (std::size_t i = 0; i < o_.fields.size(); ++i) {
    if (o_.fields[i].name != name) continue;
    read_[i] = true;
    last = &o_.fields[i];
  }
  return last;
}

void FieldReader::reject_unread(const std::string& file) const {
  for (std::size_t i = 0; i < o_.fields.size(); ++i)
    if (!read_[i])
      throw std::runtime_error("unknown or unsupported field '" + o_.fields[i].name + "' in " + o_.name + "() in " +
                               file);
}

const std::string* NamelistReader::read(const std::string& key) {
  const auto it = kv_.find(key);
  if (it == kv_.end()) return nullptr;
  read_.insert(key);
  return &it->second;
}

std::vector<std::string> NamelistReader::unread() const {
  std::vector<std::string> keys;
  for (const auto& [k, v] : kv_)
    if (!read_.contains(k)) keys.push_back(k);
  return keys;
}

namespace {

class TreeParser {
 public:
  explicit TreeParser(std::string text) : t_(strip_comments(std::move(text))) {}

  std::vector<TreeObject> parse_all() {
    std::vector<TreeObject> objs;
    skip_ws();
    while (p_ < t_.size()) {
      TreeObject o;
      o.name = read_name();
      if (o.name.empty()) throw err("expected object name");
      skip_ws();
      expect('(');
      o.fields = parse_fields();
      objs.push_back(std::move(o));
      skip_ws();
    }
    return objs;
  }

 private:
  static std::string strip_comments(std::string s) {
    std::string out;
    bool in_q = false;
    char q = 0;
    for (std::size_t i = 0; i < s.size(); ++i) {
      const char c = s[i];
      if (in_q) {
        out += c;
        if (c == q) in_q = false;
      } else if (c == '"' || c == '\'') {
        in_q = true;
        q = c;
        out += c;
      } else if (c == '!' || c == '#') {
        while (i < s.size() && s[i] != '\n') ++i;
        out += '\n';
      } else {
        out += c;
      }
    }
    return out;
  }
  [[nodiscard]] std::runtime_error err(const std::string& m) const {
    return std::runtime_error("config parse error: " + m + " near position " + std::to_string(p_));
  }
  void skip_ws() {
    while (p_ < t_.size() && std::isspace(static_cast<unsigned char>(t_[p_]))) ++p_;
  }
  void expect(char c) {
    skip_ws();
    if (p_ >= t_.size() || t_[p_] != c) throw err(std::string("expected '") + c + "'");
    ++p_;
  }
  std::string read_name() {
    skip_ws();
    const std::size_t b = p_;
    while (p_ < t_.size() && (std::isalnum(static_cast<unsigned char>(t_[p_])) || t_[p_] == '_' || t_[p_] == '%')) ++p_;
    return t_.substr(b, p_ - b);
  }
  // fields until the matching ')'; recursive for nested objects, as deep as the input nests them
  std::vector<TreeField> parse_fields() {  // NOLINT(misc-no-recursion)
    std::vector<TreeField> fields;
    while (true) {
      skip_ws();
      while (p_ < t_.size() && t_[p_] == ',') {
        ++p_;
        skip_ws();
      }
      if (p_ >= t_.size()) throw err("unterminated object");
      if (t_[p_] == ')') {
        ++p_;
        return fields;
      }
      TreeField f;
      f.name = read_name();
      if (f.name.empty()) throw err("expected field name");
      expect('=');
      skip_ws();
      std::size_t q = p_;  // a named object value: Name( ... )
      while (q < t_.size() && (std::isalnum(static_cast<unsigned char>(t_[q])) || t_[q] == '_')) ++q;
      std::size_t r = q;
      while (r < t_.size() && (t_[r] == ' ' || t_[r] == '\t')) ++r;
      const bool named = q > p_ && std::isalpha(static_cast<unsigned char>(t_[p_])) && r < t_.size() && t_[r] == '(';
      if (named || (p_ < t_.size() && t_[p_] == '(')) {
        TreeObject o;
        if (named) {
          o.name = t_.substr(p_, q - p_);
          p_ = r;
        }
        ++p_;
        o.fields = parse_fields();
        f.nested.push_back(std::move(o));
      } else {
        f.value = read_value();
      }
      fields.push_back(std::move(f));
    }
  }
  std::string read_value() {
    skip_ws();
    const std::size_t b = p_;
    if (p_ < t_.size() && t_[p_] == '[') {
      int depth = 0;
      while (p_ < t_.size()) {
        if (t_[p_] == '[') ++depth;
        if (t_[p_] == ']' && --depth == 0) {
          ++p_;
          return trim(t_.substr(b, p_ - b));
        }
        ++p_;
      }
      p_ = b;
      throw err("unterminated '['");
    }
    if (p_ < t_.size() && (t_[p_] == '"' || t_[p_] == '\'')) {
      const char q = t_[p_++];
      while (p_ < t_.size() && t_[p_] != q) ++p_;
      if (p_ >= t_.size()) {
        p_ = b;
        throw err("unterminated string");
      }
      ++p_;
      return strip_quotes(t_.substr(b, p_ - b));
    }
    while (p_ < t_.size() && t_[p_] != ',' && t_[p_] != ')' && t_[p_] != '\n') ++p_;
    return trim(t_.substr(b, p_ - b));
  }

  std::string t_;
  std::size_t p_ = 0;
};

}  // namespace

std::vector<TreeObject> parse_tree_string(const std::string& text) { return TreeParser(text).parse_all(); }

std::vector<TreeObject> parse_tree_file(const std::string& path) {
  const std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return parse_tree_string(ss.str());
}

// ---------------------------------------------------------------------------
std::map<std::string, std::string> parse_namelist_file(const std::string& path, const std::string& group) {
  const std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  std::string text = ss.str();
  const std::string lower = downcase(text);
  std::size_t b = lower.find("&" + downcase(group));
  if (b == std::string::npos) throw std::runtime_error("namelist group &" + group + " not found in " + path);
  b += group.size() + 1;
  std::map<std::string, std::string> kv;
  std::string body;
  // collect until the terminating '/' (outside quotes), dropping '!' comments
  bool in_q = false;
  char q = 0;
  for (std::size_t i = b; i < text.size(); ++i) {
    const char c = text[i];
    if (in_q) {
      body += c;
      if (c == q) in_q = false;
      continue;
    }
    if (c == '"' || c == '\'') {
      in_q = true;
      q = c;
      body += c;
    } else if (c == '!') {
      while (i < text.size() && text[i] != '\n') ++i;
      body += '\n';
    } else if (c == '/') {
      break;
    } else {
      body += c;
    }
  }
  // tokens: key = value [, value...] separated by whitespace/commas
  std::size_t p = 0;
  const auto skip = [&] {
    while (p < body.size() && (std::isspace(static_cast<unsigned char>(body[p])) || body[p] == ',')) ++p;
  };
  while (true) {
    skip();
    if (p >= body.size()) break;
    const std::size_t kb = p;
    while (p < body.size() && body[p] != '=' && !std::isspace(static_cast<unsigned char>(body[p]))) ++p;
    const std::string key = downcase(trim(body.substr(kb, p - kb)));
    while (p < body.size() && body[p] != '=') ++p;
    if (p >= body.size())
      throw std::runtime_error(std::string("namelist &")
                                   .append(group)
                                   .append(" in ")
                                   .append(path)
                                   .append(": '")
                                   .append(key)
                                   .append("' without '='"));
    ++p;  // '='
    while (p < body.size() && std::isspace(static_cast<unsigned char>(body[p]))) ++p;
    const std::size_t vb = p;
    while (p < body.size() && body[p] != '\n' && body[p] != ',') ++p;
    kv[key] = trim(body.substr(vb, p - vb));
  }
  return kv;
}

}  // namespace elmm::conf
