#pragma once

// Output files with error checks: a failed write (a full disk, a quota) must stop the run
// instead of leaving a silently truncated output behind. The file is closed when the object
// goes out of scope; closing flushes the buffer (and network file systems report deferred
// write errors there), so the destructor throws when that fails, unless the scope is being
// left by an exception already.

#include <cstdio>
#include <exception>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>

namespace elmm {

class OutFile {
 public:
  OutFile(const std::string& path, const char* mode) : path_(path), f_(std::fopen(path.c_str(), mode)) {
    if (!f_) throw std::runtime_error("cannot open " + path + " for writing");
  }
  // reports a failed close, see above
  // NOLINTNEXTLINE(performance-noexcept-destructor,bugprone-unsafe-to-allow-exceptions)
  ~OutFile() noexcept(false) {
    const bool closed = std::fclose(f_) == 0;
    if (!closed && std::uncaught_exceptions() == exceptions_at_open_) fail();
  }
  OutFile(const OutFile&) = delete;
  OutFile& operator=(const OutFile&) = delete;
  OutFile(OutFile&&) = delete;
  OutFile& operator=(OutFile&&) = delete;

  void write(const void* p, std::size_t n) {
    if (n > 0 && std::fwrite(p, 1, n, f_) != n) fail();
  }
  void write(const std::string& s) { write(s.data(), s.size()); }
  // std::format with a format string checked at compile time
  template <class... Args>
  void print(std::format_string<Args...> fmt, Args&&... args) {
    write(std::format(fmt, std::forward<Args>(args)...));
  }
  [[nodiscard]] const std::string& path() const { return path_; }

 private:
  [[noreturn]] void fail() const { throw std::runtime_error("cannot write " + path_); }
  std::string path_;
  std::FILE* f_;
  int exceptions_at_open_ = std::uncaught_exceptions();
};

}  // namespace elmm
