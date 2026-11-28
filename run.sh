#!/usr/bin/env bash
set -euo pipefail

export HF_HUB_DISABLE_XET=1
python -m pytest -q
python bench.py
python plot.py out/results.json out/latency.png
