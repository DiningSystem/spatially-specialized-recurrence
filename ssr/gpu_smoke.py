"""Synthetic CUDA, AMP, EMA and optional multi-GPU DDP smoke test."""
import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from timm.utils import ModelEmaV3

from .models import SSRSpec, build_model


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(rank)
    distributed = "RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl")
    try:
        model = build_model((1, 2, 2, 1), (2, 2, 2, 2), spec=SSRSpec("B3", checkpoint_blocks=True),
                            convnext_version=2, conv_model="a", num_classes=5, kernel_size=3).cuda(rank)
        ema = ModelEmaV3(model, decay=0.9, foreach=True)
        wrapped = DDP(model, device_ids=[rank]) if distributed else model
        optimizer = torch.optim.AdamW(wrapped.parameters())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = wrapped(torch.randn(2, 3, 64, 64, device=rank))[0].float().square().mean()
        loss.backward()
        optimizer.step()
        ema.update(model, step=1)
        torch.cuda.synchronize()
        print(f"CUDA smoke passed on local rank {rank}")
    finally:
        if distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
