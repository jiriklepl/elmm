#pragma once

// Output files with error checks: a failed write (a full disk, a quota) must stop the run
// instead of leaving a silently truncated output behind. The file is closed when the object
// goes out of scope; closing flushes the buffer (and network file systems report deferred
// write errors there), so the destructor throws when that fails, unless the scope is being
// left by an exception already.

#include <cstdarg>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>

namespace elmm {

class OutFile {
 public:
  OutFile(const std::string& path, const char* mode) : path_(path), f_(std::fopen(path.c_str(), mode)) {
    if (!f_) throw std::runtime_error("cannot open " + path + " for writing");
  }
  // NOLINTNEXTLINE(performance-noexcept-destructor): reports a failed close, see above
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
#if defined(__GNUC__)
  __attribute__((format(printf, 2, 3)))
#endif
  void printf(const char* fmt, ...) {
    std::va_list args;
    va_start(args, fmt);
    const int r = std::vfprintf(f_, fmt, args);
    va_end(args);
    if (r < 0) fail();
  }
  const std::string& path() const { return path_; }

 private:
  [[noreturn]] void fail() const { throw std::runtime_error("cannot write " + path_); }
  std::string path_;
  std::FILE* f_;
  int exceptions_at_open_ = std::uncaught_exceptions();
};

}  // namespace elmm
