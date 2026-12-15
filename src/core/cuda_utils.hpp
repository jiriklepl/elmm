#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <source_location>
#include <stdexcept>
#include <string>
#include <utility>

namespace elmm {

// Throws on a CUDA error, naming the place of the call.
inline void cuda_check(cudaError_t err, const std::source_location& where = std::source_location::current()) {
  if (err != cudaSuccess)
    throw std::runtime_error(std::string("CUDA error '") + cudaGetErrorString(err) + "' at " + where.file_name() + ":" +
                             std::to_string(where.line()));
}

// Kernel launch errors (asynchronous errors surface at the next synchronisation).
inline void cuda_check_launch(const std::source_location& where = std::source_location::current()) {
  cuda_check(cudaGetLastError(), where);
}

inline int div_up(long a, long b) { return static_cast<int>((a + b - 1) / b); }

// Owning, move-only device allocation.
template <class T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t n) { allocate(n); }
  ~DeviceBuffer() { release(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& o) noexcept : ptr_(std::exchange(o.ptr_, nullptr)), n_(std::exchange(o.n_, 0)) {}
  DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
    if (this != &o) {
      release();
      ptr_ = std::exchange(o.ptr_, nullptr);
      n_ = std::exchange(o.n_, 0);
    }
    return *this;
  }

  void allocate(std::size_t n) {
    release();
    if (n) cuda_check(cudaMalloc(&ptr_, n * sizeof(T)));
    n_ = n;
  }
  void zero() {
    if (n_) cuda_check(cudaMemset(ptr_, 0, n_ * sizeof(T)));
  }
  void upload(const T* host, std::size_t n) {
    if (n > n_) throw std::runtime_error("DeviceBuffer::upload: more elements than allocated");
    cuda_check(cudaMemcpy(ptr_, host, n * sizeof(T), cudaMemcpyHostToDevice));
  }
  void download(T* host, std::size_t n) const {
    if (n > n_) throw std::runtime_error("DeviceBuffer::download: more elements than allocated");
    cuda_check(cudaMemcpy(host, ptr_, n * sizeof(T), cudaMemcpyDeviceToHost));
  }

  [[nodiscard]] T* get() const { return ptr_; }
  [[nodiscard]] std::size_t size() const { return n_; }
  [[nodiscard]] std::size_t bytes() const { return n_ * sizeof(T); }

 private:
  void release() {
    if (ptr_) cudaFree(ptr_);
    ptr_ = nullptr;
    n_ = 0;
  }
  T* ptr_ = nullptr;
  std::size_t n_ = 0;
};

// Owning page-locked host allocation (for asynchronous device->host copies).
template <class T>
class PinnedBuffer {
 public:
  PinnedBuffer() = default;
  explicit PinnedBuffer(std::size_t n) { allocate(n); }
  ~PinnedBuffer() { release(); }
  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;
  PinnedBuffer(PinnedBuffer&& o) noexcept : ptr_(std::exchange(o.ptr_, nullptr)), n_(std::exchange(o.n_, 0)) {}
  PinnedBuffer& operator=(PinnedBuffer&& o) noexcept {
    if (this != &o) {
      release();
      ptr_ = std::exchange(o.ptr_, nullptr);
      n_ = std::exchange(o.n_, 0);
    }
    return *this;
  }

  void allocate(std::size_t n) {
    release();
    if (n) cuda_check(cudaMallocHost(&ptr_, n * sizeof(T)));
    n_ = n;
  }
  [[nodiscard]] T* get() const { return ptr_; }
  // pointer-like: a const buffer still gives access to its elements (as get() and unique_ptr<T[]>)
  T& operator[](std::size_t i) const { return ptr_[i]; }
  [[nodiscard]] std::size_t size() const { return n_; }

 private:
  void release() {
    if (ptr_) cudaFreeHost(ptr_);
    ptr_ = nullptr;
    n_ = 0;
  }
  T* ptr_ = nullptr;
  std::size_t n_ = 0;
};

// A blocking stream: the synchronous copies and memsets of DeviceBuffer (and any other work
// on the legacy default stream) are ordered with the kernels on it. A non-blocking stream
// could start a kernel before an earlier upload's last chunk has arrived, or overwrite a
// buffer that a queued kernel still reads.
class Stream {
 public:
  Stream() { cuda_check(cudaStreamCreateWithFlags(&s_, cudaStreamDefault)); }
  ~Stream() { cudaStreamDestroy(s_); }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  [[nodiscard]] cudaStream_t get() const { return s_; }
  void sync() const { cuda_check(cudaStreamSynchronize(s_)); }

 private:
  cudaStream_t s_{};
};

}  // namespace elmm
