"""Measure inference MACs and synchronized timing on the selected device."""
import argparse
from contextlib import nullcontext
import json
import statistics
import time
from pathlib import Path

import torch
from torch import nn

from .loading import load_model


def count_macs(model, x):
    """Count Conv2d and Linear multiply-accumulates for one forward."""
    total = 0
    handles = []

    def hook(module, inputs, output):
        nonlocal total
        if isinstance(module, nn.Conv2d):
            total += output.numel() * (module.in_channels // module.groups) * module.kernel_size[0] * module.kernel_size[1]
        elif isinstance(module, nn.Linear):
            total += output.numel() * module.in_features

    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            handles.append(module.register_forward_hook(hook))
    try:
        with torch.no_grad():
            model(x)
    finally:
        for handle in handles:
            handle.remove()
    return total


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark(model, device, size, batch, warmup, repeats, precision="fp32"):
    if batch < 1 or repeats < 1 or warmup < 0:
        raise ValueError("Invalid batch, repeats or warmup")
    if precision != "fp32" and device.type != "cuda":
        raise ValueError("Mixed-precision benchmark requires CUDA")
    if precision == "bfloat16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Native CUDA BF16 is unavailable")
    def autocast():
        if precision == "fp32":
            return nullcontext()
        return torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bfloat16" else torch.float16)
    model.eval()
    x = torch.randn(batch, 3, size, size, device=device)
    with autocast():
        macs = count_macs(model, x)
    times = []
    with torch.no_grad(), autocast():
        for _ in range(warmup):
            model(x)
        synchronize(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(repeats):
            synchronize(device)
            start = time.perf_counter()
            model(x)
            synchronize(device)
            times.append(time.perf_counter() - start)
        inference_memory = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    model.train()
    parameter_storage = {p.untyped_storage().data_ptr() for p in model.parameters()}
    saved = {}

    def pack(tensor):
        storage = tensor.untyped_storage()
        if storage.data_ptr() not in parameter_storage:
            saved[storage.data_ptr()] = storage.nbytes()
        return tensor

    model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    synchronize(device)
    start = time.perf_counter()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t), autocast():
        loss = model(x)[0].float().square().mean()
    loss.backward()
    synchronize(device)
    training_seconds = time.perf_counter() - start
    memory = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    model.zero_grad(set_to_none=True)
    model.eval()
    mean = sum(times) / len(times)
    return {"batch": batch, "image_size": size, "parameters": sum(p.numel() for p in model.parameters()),
            "macs_batch": macs, "conv_linear_flops_batch": 2 * macs, "latency_seconds": times,
            "mean_latency_seconds": mean, "median_latency_seconds": statistics.median(times),
            "images_per_second": batch / mean, "precision": precision,
            "training_forward_backward_seconds": training_seconds,
            "peak_inference_allocated_bytes": inference_memory,
            "peak_training_allocated_bytes": memory, "saved_nonparameter_storage_bytes": sum(saved.values()),
            "device": str(device), "torch_version": torch.__version__,
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "tf32_cudnn": torch.backends.cudnn.allow_tf32}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--batches", default="1,32")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--precision", choices=["fp32", "bfloat16", "float16"], default="fp32")
    p.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.repeats < 1 or args.warmup < 0:
        p.error("repeats must be positive and warmup nonnegative")
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.backends.cudnn.allow_tf32 = args.tf32
    model, _ = load_model(args.checkpoint, device=device)
    results = [benchmark(model, device, args.size, b, args.warmup, args.repeats, args.precision)
               for b in map(int, args.batches.split(","))]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
