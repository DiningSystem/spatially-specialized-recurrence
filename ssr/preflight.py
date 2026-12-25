"""Inspect CUDA devices and validate the requested precision before training."""
import argparse
import json

import torch


def inspect_cuda(nproc=1, precision="bfloat16", require_l40s=False):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install a CUDA-enabled PyTorch build and check the NVIDIA driver.")
    if nproc < 1 or torch.cuda.device_count() < nproc:
        raise RuntimeError(f"Requested {nproc} GPUs, found {torch.cuda.device_count()}")
    devices = []
    for i in range(nproc):
        with torch.cuda.device(i):
            props = torch.cuda.get_device_properties(i)
            bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
            if precision == "bfloat16" and not bf16:
                raise RuntimeError(f"GPU {i} lacks native BF16 support. Select float16 or fp32 for all runs.")
            if require_l40s and "L40S" not in props.name.upper():
                raise RuntimeError(f"GPU {i} is {props.name}, expected L40S")
            devices.append({"index": i, "name": props.name, "capability": list(torch.cuda.get_device_capability(i)),
                            "memory_bytes": props.total_memory, "native_bfloat16": bf16})
    return {"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "precision": precision, "devices": devices}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nproc", type=int, default=1)
    p.add_argument("--precision", choices=["bfloat16", "float16", "fp32"], default="bfloat16")
    p.add_argument("--require-l40s", action="store_true")
    args = p.parse_args()
    try:
        print(json.dumps(inspect_cuda(args.nproc, args.precision, args.require_l40s), indent=2))
    except RuntimeError as exc:
        p.exit(1, f"Preflight failed: {exc}\n")


if __name__ == "__main__":
    main()
