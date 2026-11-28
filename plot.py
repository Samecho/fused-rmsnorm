import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"eager": "#56636d", "compile": "#98662d", "cuda": "#167e8a"}
LABELS = {"eager": "PyTorch eager", "compile": "torch.compile", "cuda": "CUDA extension"}


def plot(report, path):
    fig = plt.figure(figsize=(10, 7.4), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    operator = fig.add_subplot(grid[0, :])
    device = fig.add_subplot(grid[1, 0])
    model = fig.add_subplot(grid[1, 1])

    rows = report["operator"]
    x = list(range(len(rows)))
    for name, color in COLORS.items():
        operator.plot(x, [row["us"][name] for row in rows], "o-", color=color, label=LABELS[name])
    operator.set_xticks(x, [f"{row['batch']}×{row['seq']}" for row in rows])
    operator.set_title("Residual add + RMSNorm", loc="left")
    operator.set_xlabel("Batch × sequence length · hidden size 576 · bfloat16")
    operator.set_ylabel("CUDA-event interval (µs/call)")
    operator.legend(loc="center right", frameon=False)

    points = list(report["profile"])
    for offset, name in zip((-0.22, 0, 0.22), COLORS):
        values = [report["profile"][shape][name]["gpu_kernel_us_per_call"] for shape in points]
        device.bar([i + offset for i in range(len(points))], values, width=0.2, color=COLORS[name])
    device.set_xticks(range(len(points)), [point.replace("x", "×") for point in points])
    device.set_title("GPU kernel time from trace", loc="left")
    device.set_ylabel("Sum of kernel durations (µs/call)")

    rows = report["decode"]
    model_rows = []
    for row in rows:
        for field, name in (("ttft_ms", "first"), ("decode_ms", "next")):
            model_rows.append((f"{row['batch']}×{row['prompt_tokens']}\n{name}", row[field]))
    x = list(range(len(model_rows)))
    for offset, name in ((-0.16, "eager"), (0.16, "cuda")):
        model.bar([i + offset for i in x], [row[name] for _, row in model_rows], width=0.3, color=COLORS[name])
    model.set_xticks(x, [label for label, _ in model_rows])
    model.set_title("SmolLM2 generation", loc="left")
    model.set_ylabel("Wall time (ms/token)")

    for ax in (operator, device, model):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.input.read_text()), args.output)


if __name__ == "__main__":
    main()
