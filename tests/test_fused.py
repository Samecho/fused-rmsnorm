import pytest
import torch

from fused import fused, load_extension


def fp32_reference(x, residual, weight, eps):
    added = (x.float() + residual.float()).to(x.dtype)
    fp32 = added.float()
    rms = torch.linalg.vector_norm(fp32, dim=-1, keepdim=True) / (x.shape[-1] ** 0.5)
    unit = (fp32 / torch.sqrt(rms * rms + eps)).to(x.dtype)
    return added, (unit.float() * weight.float()).to(x.dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1,), (3, 129), (2, 5, 576), (9, 1025), (3, 2048), (3, 2049), (0, 576)])
def test_matches_fp32_reference(dtype, shape):
    rng = torch.Generator(device="cuda").manual_seed(42)
    size = 1
    for dim in shape:
        size *= dim
    x = torch.randn(size + 1, device="cuda", generator=rng, dtype=dtype)[1:].view(shape)
    residual = torch.randn(shape, device="cuda", generator=rng, dtype=dtype)
    weight = torch.randn(shape[-1], device="cuda", generator=rng, dtype=dtype)

    actual_added, actual_normalized = fused(x, residual, weight, 1e-6)
    expected_added, expected_normalized = fp32_reference(x, residual, weight, 1e-6)
    torch.testing.assert_close(actual_added, expected_added, rtol=0, atol=0)
    torch.testing.assert_close(actual_normalized, expected_normalized)


def test_uses_current_stream():
    load_extension()
    x = torch.empty((3, 129), device="cuda")
    weight = torch.ones(129, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        x.fill_(2)
        added, normalized = fused(x, x, weight)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(added, torch.full_like(x, 4))
    torch.testing.assert_close(normalized, torch.ones_like(x))


def test_rejects_noncontiguous_input():
    x = torch.zeros((64, 2), device="cuda").T
    weight = torch.ones(64, device="cuda")
    with pytest.raises(RuntimeError, match="contiguous"):
        fused(x, x, weight)
