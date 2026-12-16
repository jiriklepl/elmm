// Preloaded into elmm-gpu by tools/golden.py: prints the node count of every CUDA graph the
// run instantiates ("[graph nodes] N" on stderr), so that a change of the kernels a step
// launches shows up next to its outputs.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <dlfcn.h>

extern "C" cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, unsigned long long flags) {
  using Instantiate = cudaError_t (*)(cudaGraphExec_t*, cudaGraph_t, unsigned long long);
  static const auto next = reinterpret_cast<Instantiate>(dlsym(RTLD_NEXT, "cudaGraphInstantiate"));
  std::size_t n = 0;
  if (cudaGraphGetNodes(graph, nullptr, &n) == cudaSuccess) std::fprintf(stderr, "[graph nodes] %zu\n", n);
  return next(exec, graph, flags);
}
