#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cmath>
#include <limits>
#include <tuple>

namespace {

constexpr int threads = 128;
constexpr int warp = 32;

__device__ float warp_sum(float value) {
    for (int offset = warp / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

template <typename T, int items>
__global__ void block_rows(
    const T* x, const T* residual, const T* weight, T* added, T* normalized,
    int hidden, float eps) {
    __shared__ float partial[threads / warp];
    __shared__ float scale;

    const int64_t row = int64_t(blockIdx.x) * hidden;
    const int lane = threadIdx.x % warp;
    const int warp_id = threadIdx.x / warp;
    float values[items == 0 ? 1 : items];
    float sum = 0;
    if constexpr (items == 0) {
        for (int col = threadIdx.x; col < hidden; col += threads) {
            T value = T(float(x[row + col]) + float(residual[row + col]));
            added[row + col] = value;
            sum += float(value) * float(value);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < items; ++i) {
            const int col = threadIdx.x + i * threads;
            if (col < hidden) {
                T value = T(float(x[row + col]) + float(residual[row + col]));
                added[row + col] = value;
                values[i] = float(value);
                sum += values[i] * values[i];
            }
        }
    }

    sum = warp_sum(sum);
    if (lane == 0) {
        partial[warp_id] = sum;
    }
    __syncthreads();
    if (warp_id == 0) {
        sum = lane < threads / warp ? partial[lane] : 0;
        sum = warp_sum(sum);
        if (lane == 0) {
            scale = rsqrtf(sum / hidden + eps);
        }
    }
    __syncthreads();

    // Llama rounds the normalized value to the input dtype before applying its weight.
    if constexpr (items == 0) {
        for (int col = threadIdx.x; col < hidden; col += threads) {
            T value = T(float(added[row + col]) * scale);
            normalized[row + col] = T(float(value) * float(weight[col]));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < items; ++i) {
            const int col = threadIdx.x + i * threads;
            if (col < hidden) {
                T value = T(values[i] * scale);
                normalized[row + col] = T(float(value) * float(weight[col]));
            }
        }
    }
}

template <typename T>
void launch(const at::Tensor& x, const at::Tensor& residual, const at::Tensor& weight,
            at::Tensor& added, at::Tensor& normalized, int rows, int hidden, float eps,
            cudaStream_t stream) {
    const T* x_ptr = x.const_data_ptr<T>();
    const T* residual_ptr = residual.const_data_ptr<T>();
    const T* weight_ptr = weight.const_data_ptr<T>();
    T* added_ptr = added.mutable_data_ptr<T>();
    T* normalized_ptr = normalized.mutable_data_ptr<T>();
    if (hidden <= 512) {
        block_rows<T, 4><<<rows, threads, 0, stream>>>(
            x_ptr, residual_ptr, weight_ptr, added_ptr, normalized_ptr, hidden, eps);
    } else if (hidden <= 1024) {
        block_rows<T, 8><<<rows, threads, 0, stream>>>(
            x_ptr, residual_ptr, weight_ptr, added_ptr, normalized_ptr, hidden, eps);
    } else if (hidden <= 2048) {
        block_rows<T, 16><<<rows, threads, 0, stream>>>(
            x_ptr, residual_ptr, weight_ptr, added_ptr, normalized_ptr, hidden, eps);
    } else {
        block_rows<T, 0><<<rows, threads, 0, stream>>>(
            x_ptr, residual_ptr, weight_ptr, added_ptr, normalized_ptr, hidden, eps);
    }
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> fused_rmsnorm_cuda(
    const at::Tensor& x, const at::Tensor& residual, const at::Tensor& weight, double eps) {
    TORCH_CHECK(x.is_cuda() && residual.device() == x.device() && weight.device() == x.device(),
                "all tensors must be on the same CUDA device");
    TORCH_CHECK(x.is_contiguous() && residual.is_contiguous() && weight.is_contiguous(),
                "all tensors must be contiguous");
    TORCH_CHECK(x.sizes() == residual.sizes() && x.dim() >= 1, "input shapes must match");
    TORCH_CHECK(x.scalar_type() == residual.scalar_type() && x.scalar_type() == weight.scalar_type(),
                "input and weight dtypes must match");
    TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                    x.scalar_type() == at::kBFloat16,
                "expected float32, float16, or bfloat16");
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == x.size(-1), "weight must match the hidden size");
    TORCH_CHECK(eps > 0 && std::isfinite(float(eps)) && float(eps) > 0,
                "epsilon must be finite and positive in float32");

    const int64_t hidden = x.size(-1);
    TORCH_CHECK(hidden > 0 && hidden <= 131072, "hidden size must be in [1, 131072]");
    const int64_t rows = x.numel() / hidden;
    TORCH_CHECK(rows <= std::numeric_limits<int>::max(), "too many rows");
    const c10::cuda::CUDAGuard guard(x.device());
    auto added = at::empty_like(x);
    auto normalized = at::empty_like(x);
    if (rows == 0) {
        return {added, normalized};
    }
    auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    switch (x.scalar_type()) {
        case at::kFloat: launch<float>(x, residual, weight, added, normalized, rows, hidden, eps, stream); break;
        case at::kHalf: launch<at::Half>(x, residual, weight, added, normalized, rows, hidden, eps, stream); break;
        case at::kBFloat16: launch<at::BFloat16>(x, residual, weight, added, normalized, rows, hidden, eps, stream); break;
        default: TORCH_INTERNAL_ASSERT(false);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {added, normalized};
}
