"""ADE20K fine-tuning with the same lightweight decoder for every encoder."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

from .loading import load_model
from .checkpoints import convert_state_dict, model_kwargs
from .fcmae import file_sha256
from .models import SSRSpec, build_model


class ADEImages(Dataset):
    def __init__(self, root, split, size, training=False):
        self.images = sorted((Path(root) / "images" / split).glob("*.jpg"))
        self.labels = Path(root) / "annotations" / split
        self.size, self.training = size, training
        if not self.images:
            raise FileNotFoundError(f"No ADE20K images in {Path(root) / 'images' / split}")
        for path in self.images:
            if not (self.labels / (path.stem + ".png")).is_file():
                raise FileNotFoundError(f"Missing annotation for {path}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        path = self.images[index]
        with Image.open(path) as f:
            image = f.convert("RGB")
        with Image.open(self.labels / (path.stem + ".png")) as f:
            mask = f.copy()
        image = TF.resize(image, [self.size, self.size], InterpolationMode.BICUBIC)
        mask = TF.resize(mask, [self.size, self.size], InterpolationMode.NEAREST)
        if self.training and random.random() < 0.5:
            image, mask = TF.hflip(image), TF.hflip(mask)
        image = TF.normalize(TF.to_tensor(image), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        mask = torch.from_numpy(np.array(mask, dtype=np.int64)) - 1
        mask[(mask < 0) | (mask >= 150)] = 255
        return image, mask


class Decoder(nn.Module):
    def __init__(self, widths, channels=128, classes=150):
        super().__init__()
        self.lateral = nn.ModuleList(nn.Conv2d(w, channels, 1) for w in widths)
        self.fuse = nn.Sequential(nn.Conv2d(channels * len(widths), channels, 3, padding=1),
                                  nn.GroupNorm(8, channels), nn.GELU(), nn.Conv2d(channels, classes, 1))

    def forward(self, features, size):
        target = features[0].shape[-2:]
        maps = [F.interpolate(layer(x), target, mode="bilinear", align_corners=False)
                for layer, x in zip(self.lateral, features)]
        return F.interpolate(self.fuse(torch.cat(maps, 1)), size, mode="bilinear", align_corners=False)


class Segmenter(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        if encoder.active_stages != 4:
            raise ValueError("ADE20K requires all four encoder stages")
        self.encoder = encoder
        self.encoder.head.requires_grad_(False)
        self.encoder.head_norm.requires_grad_(False)
        self.decoder = Decoder(encoder.stage_widths)

    def forward(self, x):
        features = self.encoder.forward_spatial_features(x)
        return self.decoder([features[i]["features"] for i in range(1, 5)], x.shape[-2:])


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    confusion = torch.zeros(150, 150, dtype=torch.int64, device=device)
    for images, labels in loader:
        labels = labels.to(device)
        pred = model(images.to(device)).argmax(1)
        valid = labels != 255
        bins = labels[valid] * 150 + pred[valid]
        confusion += torch.bincount(bins, minlength=150**2).reshape(150, 150)
    intersection = confusion.diag().float()
    union = confusion.sum(0) + confusion.sum(1) - intersection
    present = union > 0
    return {"miou": (intersection[present] / union[present]).mean().item(),
            "pixel_accuracy": (intersection.sum() / confusion.sum().clamp_min(1)).item(),
            "class_iou": [float(intersection[i] / union[i]) if present[i] else None for i in range(150)]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, help="Encoder checkpoint or SSR warm-start bundle")
    p.add_argument("--ema", action="store_true")
    p.add_argument("--variant", choices=["B0", "B1", "B2", "B3", "B4"],
                   help="Convert the same B0 checkpoint for a controlled comparison")
    p.add_argument("--stages", default="3,4")
    p.add_argument("--policy", choices=["shared", "block", "repetition", "execution"], default="execution")
    p.add_argument("--reduction", type=int, default=4)
    p.add_argument("--allow-lossy-init", action="store_true")
    p.add_argument("--data", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    encoder, checkpoint = load_model(args.checkpoint, ema=args.ema, device="cpu")
    if args.variant:
        if encoder.ssr_spec.variant != "B0":
            raise ValueError("--variant requires a B0 source checkpoint")
        if args.variant != "B0":
            arch = checkpoint.get("architecture") or checkpoint["config"]["architecture"]
            classes = encoder.head.out_features
            spec = SSRSpec(args.variant, tuple(map(int, args.stages.split(","))), args.policy, args.reduction)
            target = build_model(arch["arr1"], arch["arr2"], spec=spec, **model_kwargs(arch, classes))
            convert_state_dict(encoder.state_dict(), target, allow_lossy=args.allow_lossy_init)
            encoder = target
    # The decoder must start from identical weights for each encoder variant.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(args.seed)
        model = Segmenter(encoder)
    model = model.to(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    train = DataLoader(ADEImages(args.data, "training", args.size, True), batch_size=args.batch,
                       shuffle=True, num_workers=args.workers, generator=generator)
    val = DataLoader(ADEImages(args.data, "validation", args.size), batch_size=args.batch,
                     num_workers=args.workers)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    args.output.mkdir(parents=True)
    metadata = {**vars(args), "output": str(args.output), "checkpoint_sha256": file_sha256(args.checkpoint),
                "optimizer": "AdamW", "weight_decay": 0.05, "schedule": "cosine",
                "decoder": "multiscale-conv-128", "dataset": str(Path(args.data).resolve())}
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2))
    history = []
    for epoch in range(args.epochs):
        start = time.perf_counter()
        model.train()
        for images, labels in train:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images.to(args.device)), labels.to(args.device), ignore_index=255)
            loss.backward()
            optimizer.step()
        scheduler.step()
        metrics = evaluate(model, val, args.device)
        history.append({"epoch": epoch + 1, "seconds": time.perf_counter() - start, **metrics})
        (args.output / "metrics.json").write_text(json.dumps(history, indent=2))
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch, "arguments": metadata},
                   args.output / "checkpoint.pt")


if __name__ == "__main__":
    main()
