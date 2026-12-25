"""Synthetic CUDA, AMP, EMA and optional multi-GPU DDP smoke test."""
import argparse
import io
import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from timm.utils import ModelEmaV3

from .models import SSRSpec, build_model
from .preflight import inspect_cuda


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--precision", choices=["bfloat16", "float16", "fp32"], default="bfloat16")
    p.add_argument("--variant", choices=["B0", "B1", "B2", "B3", "B4"], default="B3")
    p.add_argument("--policy", choices=["block", "execution"], default="execution")
    p.add_argument("--model", choices=["a", "t"], default="a")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--kernel", type=int, default=3)
    p.add_argument("--full-architecture", action="store_true", help="Use Tiny study ARR1/ARR2 and 1000 classes")
    p.add_argument("--checkpoint-blocks", action="store_true")
    p.add_argument("--require-l40s", action="store_true")
    args = p.parse_args()
    inspect_cuda(int(os.environ.get("LOCAL_WORLD_SIZE", 1)), args.precision, args.require_l40s)
    rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(rank)
    distributed = "RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl")
    try:
        depths = (3, 3, 3, 1) if args.full_architecture else (1, 2, 2, 1)
        repeats = (6, 6, 6, 6) if args.full_architecture else (2, 2, 2, 2)
        model = build_model(depths, repeats,
                            spec=SSRSpec(args.variant, policy=args.policy, checkpoint_blocks=args.checkpoint_blocks),
                            convnext_version=2, conv_model=args.model,
                            num_classes=1000 if args.full_architecture else 5, kernel_size=args.kernel).cuda(rank)
        wrapped = DDP(model, device_ids=[rank]) if distributed else model
        ema = ModelEmaV3(model, decay=0.9, foreach=True)
        optimizer = torch.optim.AdamW(wrapped.parameters())
        scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "float16")
        dtype = torch.bfloat16 if args.precision == "bfloat16" else torch.float16
        with torch.autocast("cuda", dtype=dtype, enabled=args.precision != "fp32"):
            loss = wrapped(torch.randn(args.batch, 3, args.size, args.size,
                                       device=torch.device("cuda", rank)))[0].float().square().mean()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        ema.update(model, step=1)
        torch.cuda.synchronize()
        state = io.BytesIO()
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "ema": ema.module.state_dict(), "scaler": scaler.state_dict()}, state)
        state.seek(0)
        saved = torch.load(state, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        ema.module.load_state_dict(saved["ema"])
        scaler.load_state_dict(saved["scaler"])
        print(f"CUDA smoke passed on local rank {rank}, peak bytes {torch.cuda.max_memory_allocated()}")
    finally:
        if distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
