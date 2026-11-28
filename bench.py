import argparse
import json
import platform
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path
from statistics import median

import torch
from torch.profiler import ProfilerActivity, profile

from fused import eager, fused, load_extension
from model_path import fused_decoder

MODEL = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
HIDDEN = 576
DTYPE = torch.bfloat16
EPS = 1e-5
GRAMMAR = (
    "A bike path follows the river past the old railway bridge. "
    "On Sunday the repair shop opens at nine. "
    "Bring a patch kit, a pump, and a spare tube before leaving. "
)


def inputs(batch, seq, hidden=HIDDEN):
    rng = torch.Generator(device="cuda").manual_seed(734)
    x = torch.randn((batch, seq, hidden), device="cuda", dtype=DTYPE, generator=rng)
    residual = torch.randn_like(x)
    weight = torch.randn(hidden, device="cuda", dtype=DTYPE, generator=rng)
    return x, residual, weight, EPS


def sample_us(fn, args, repeat=9, iterations=64):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(16):
        fn(*args)
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeat):
        begin.record()
        for _ in range(iterations):
            fn(*args)
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end) * 1000 / iterations)
    return samples


def profile_launches(fn, args):
    fn(*args)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as capture:
        for _ in range(8):
            fn(*args)
        torch.cuda.synchronize()
    kernels = [
        item for item in capture.events()
        if item.device_type == torch.autograd.DeviceType.CUDA and "Memcpy" not in item.name
    ]
    return {
        "kernels_per_call": len(kernels) / 8,
        "gpu_kernel_us_per_call": sum(item.device_time_total for item in kernels) / 8,
    }


def bench_operator():
    torch._dynamo.config.cache_size_limit = 32
    compiled = torch.compile(eager, fullgraph=True, dynamic=False)
    paths = {"eager": eager, "compile": compiled, "cuda": fused}
    rows = []
    for batch in (1, 4, 16):
        for seq in (1, 16, 128):
            args = inputs(batch, seq)
            expected = eager(*args)
            row = {"batch": batch, "seq": seq, "hidden": HIDDEN, "us": {}, "samples_us": {}}
            for name, fn in paths.items():
                actual = fn(*args)
                torch.testing.assert_close(actual, expected)
                samples = sample_us(fn, args)
                row["us"][name] = median(samples)
                row["samples_us"][name] = samples
            rows.append(row)
            print(f"operator {batch}x{seq} {row['us']}", flush=True)

    launch_counts = {}
    for batch, seq in ((1, 1), (16, 128)):
        args = inputs(batch, seq)
        launch_counts[f"{batch}x{seq}"] = {name: profile_launches(fn, args) for name, fn in paths.items()}
    return rows, launch_counts


def decode(model, prompt, steps):
    torch.cuda.synchronize()
    started = time.perf_counter()
    result = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
    token = result.logits[:, -1].argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - started) * 1000
    first_logits = result.logits
    tokens = [token]
    started = time.perf_counter()
    for _ in range(steps):
        result = model(input_ids=token, past_key_values=result.past_key_values, use_cache=True, logits_to_keep=1)
        token = result.logits[:, -1].argmax(dim=-1, keepdim=True)
        tokens.append(token)
    torch.cuda.synchronize()
    decode_ms = (time.perf_counter() - started) * 1000 / steps
    return prefill_ms, decode_ms, torch.cat(tokens, dim=-1), first_logits


def bench_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=DTYPE, attn_implementation="sdpa"
    ).eval().to("cuda")
    token_ids = tokenizer(GRAMMAR * 16, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
    rows = []
    for batch, seq in ((1, 32), (1, 128), (4, 128)):
        prompt = token_ids[:, :seq].expand(batch, -1).contiguous()
        methods = {"eager": nullcontext, "cuda": lambda: fused_decoder(model)}
        samples = {name: [] for name in methods}
        outputs = {}
        for name, method in methods.items():
            with method():
                for _ in range(2):
                    outputs[name] = decode(model, prompt, 12)
        torch.testing.assert_close(outputs["cuda"][2], outputs["eager"][2], rtol=0, atol=0)
        logits_a, logits_b = outputs["eager"][3].float(), outputs["cuda"][3].float()
        max_logit_error = (logits_a - logits_b).abs().max().item()
        for index in range(9):
            order = methods if index % 2 == 0 else reversed(methods)
            for name in order:
                with methods[name]():
                    ttft, decode_ms, _, _ = decode(model, prompt, 12)
                samples[name].append((ttft, decode_ms))
        row = {
            "batch": batch,
            "prompt_tokens": seq,
            "decode_steps": 12,
            "max_prefill_logit_error": max_logit_error,
            "same_greedy_tokens": True,
            "ttft_ms": {name: median(sample[0] for sample in rows) for name, rows in samples.items()},
            "decode_ms": {name: median(sample[1] for sample in rows) for name, rows in samples.items()},
            "samples_ms": samples,
        }
        print(f"model {batch}x{seq} TTFT {row['ttft_ms']}, decode {row['decode_ms']}", flush=True)
        rows.append(row)
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("out/results.json"))
    parser.add_argument("--model-only", action="store_true")
    parser.add_argument("--operator-only", action="store_true")
    args = parser.parse_args()
    if args.model_only and args.operator_only:
        parser.error("pick at most one workload")
    load_extension()
    report = {
        "gpu": torch.cuda.get_device_name(),
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "dtype": str(DTYPE),
        "model": MODEL,
        "model_revision": REVISION,
    }
    if not args.model_only:
        report["operator"], report["profile"] = bench_operator()
    if not args.operator_only:
        report["decode"] = bench_model()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
