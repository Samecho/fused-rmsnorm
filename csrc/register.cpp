#include <ATen/ATen.h>
#include <torch/library.h>

#include <tuple>

std::tuple<at::Tensor, at::Tensor> fused_rmsnorm_cuda(
    const at::Tensor& x, const at::Tensor& residual, const at::Tensor& weight, double eps);

TORCH_LIBRARY(fused_rmsnorm, m) {
    m.def("forward(Tensor x, Tensor residual, Tensor weight, float eps) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(fused_rmsnorm, CUDA, m) {
    m.impl("forward", &fused_rmsnorm_cuda);
}
