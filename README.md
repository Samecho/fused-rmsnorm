# fused-rmsnorm

A CUDA operator for the residual add and RMSNorm between attention and the MLP in SmolLM2. It returns the residual for the next add and the normalized input for the MLP.

On an RTX 5070, the custom op took **12.0 µs per call** at batch 1 and sequence length 1. PyTorch eager took **84.7 µs** and warmed-up `torch.compile` took **30.1 µs**. The GPU trace shows the other side of that comparison. The compiled kernel itself ran in **1.13 µs**, while the custom kernel took **2.72 µs**. The end-to-end gain was smaller. At batch 1 with a 128-token prompt, SmolLM2's first token fell from **22.3 to 20.3 ms** and later tokens went from **21.7 to 19.1 ms** each.

![Operator latency across shapes, GPU kernel times and model generation latency](results/latency.png)

## Reproduce

~~~sh
docker compose run --build --rm experiment bash run.sh
~~~

The run needs Docker Compose with access to an NVIDIA GPU. It runs 23 tests, warms all three paths, downloads the pinned SmolLM2 weights and saves JSON and a plot in `out/`.

## Measurements

The operator measurements are medians of nine samples. Each sample uses CUDA events around 64 calls from Python. For the two trace shapes, PyTorch Profiler also records kernel counts and sums the GPU kernel durations. Eager launched nine kernels per call. Both fused paths launched one. In both traced shapes the compiled kernel was faster on-device. The larger CUDA-event interval also includes gaps while the host submits work.

SmolLM2 uses bfloat16 weights and SDPA in both runs. The fused run replaces only the residual add and the following RMSNorm inside each decoder block. It reuses the same model weights and attention implementation. Time to first token starts with token IDs on the GPU and ends after the first argmax. Decode time is the mean wall time per token for the next 12 cached steps. Across the three input shapes, the greedy tokens matched. The largest absolute difference in first-token logits was 0.41. [Raw timings and profiler counts](results/run.json).

## Kernel

The tests use a separate FP32 reference and include float16, bfloat16, odd hidden sizes, an unaligned input pointer, and a non-default stream. The kernel rounds the residual sum to the input dtype before the RMS calculation. It accumulates the sum of squares in FP32 and rounds the normalized value before applying the weight, matching Llama's RMSNorm order.

Each block handles one row. For hidden sizes up to 2048, a thread keeps the residual values it already loaded in registers until the scale is ready. Larger rows use a second read of the residual, which keeps per-thread storage bounded.

To collect hardware counters on a host with profiling enabled, run:

~~~sh
docker compose run --rm experiment ncu --profile-from-start off --section SpeedOfLight python profile_case.py cuda 16 128
~~~

The Windows driver returned `ERR_NVGPUCTRPERM` in the recorded run. The trace establishes the number of launches and GPU durations. This run has no DRAM traffic or occupancy measurements.

Measured with PyTorch 2.7.1, CUDA 12.8 and Transformers 4.53.2. [PyTorch custom operators](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html) · [SmolLM2-135M checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) · [Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html).
