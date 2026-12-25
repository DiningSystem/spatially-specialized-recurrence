"""Evaluate an SSR or upstream checkpoint with the upstream evaluation loop."""
import argparse
import json
from types import SimpleNamespace

import torch
from timm.data import create_transform
from torch.utils.data import DataLoader

from recognition.imagenet_data import NumericImageFolder
from recognition.imagenet_recurrent_cnn_official import evaluate, IMAGENET_MEAN, IMAGENET_STD
from .loading import load_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--ema", action="store_true")
    args = p.parse_args()
    model, checkpoint = load_model(args.checkpoint, ema=args.ema, device=args.device)
    transform = create_transform(input_size=args.size, is_training=False, interpolation="bicubic",
                                 crop_pct=0.875, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    dataset = NumericImageFolder(args.val, transform=transform)
    if len(dataset.classes) != model.head.out_features:
        raise ValueError("Validation class count differs from the checkpoint head")
    loader = DataLoader(dataset, batch_size=args.batch, num_workers=args.workers)
    result = evaluate(SimpleNamespace(device=torch.device(args.device), amp=False), model, loader)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
