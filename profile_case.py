import argparse

import torch

from bench import inputs
from fused import eager, fused, load_extension


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", choices=["eager", "cuda"])
    p.add_argument("batch", type=int)
    p.add_argument("seq", type=int)
    args = p.parse_args()
    load_extension()
    fn = fused if args.path == "cuda" else eager
    tensors = inputs(args.batch, args.seq)
    for _ in range(8):
        fn(*tensors)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    fn(*tensors)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
