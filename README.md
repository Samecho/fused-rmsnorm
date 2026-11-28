# fused-rmsnorm

A CUDA operator for the residual add and RMSNorm between attention and the MLP in a Llama decoder block. It returns both the residual for the next add and the normalized input to the MLP.

Run the correctness tests on a CUDA GPU with Docker Compose.

~~~sh
docker compose run --build --rm experiment
~~~

The tests compare the float16, bfloat16 and float32 outputs to a separate FP32 reference. They also cover odd hidden sizes, an unaligned input pointer, and a non-default CUDA stream.

The kernel rounds the residual sum to the input dtype before normalization and accumulates the sum of squares in FP32. It rounds once more before applying the weight, which matches the order in Llama's RMSNorm. For hidden sizes up to 2048, each thread keeps its part of the row in registers until the scale is available.
