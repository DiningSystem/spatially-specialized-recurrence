"""Extract recurrent updates, filter similarities and receptive fields."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets, transforms

from recognition.recurrent_cnn import RepeatedStage
from .loading import load_model


def update_statistics(updates, passes):
    u = torch.stack([d.float().flatten() for d in updates])
    normalized = F.normalize(u, dim=1, eps=1e-12)
    cosine = normalized @ normalized.T
    centered = u - u.mean(0, keepdim=True)
    gram = centered @ centered.T
    gram = gram / gram.trace().clamp_min(1e-12)
    singular = torch.linalg.eigvalsh(gram).clamp_min(0).sqrt()
    probabilities = singular / singular.sum().clamp_min(1e-12)
    rank = (-(probabilities * probabilities.clamp_min(1e-12).log()).sum()).exp() if singular.sum() > 0 else torch.tensor(0.)
    p = torch.tensor(passes)
    within = (p[:, None] == p[None, :]) & ~torch.eye(len(p), dtype=torch.bool)
    across = p[:, None] != p[None, :]
    mean = lambda mask: cosine[mask].mean().item() if mask.any() else None
    return {"cosine": cosine, "gram": gram, "effective_rank": rank.item(),
            "within_pass": mean(within), "across_pass": mean(across)}


@torch.no_grad()
def extract(model, image):
    """Capture each actual block update in execution order for one image."""
    x = model.stem(image)
    records = {}
    stage_number = 0
    for module in model.features:
        if not isinstance(module, RepeatedStage):
            x = module(x)
            continue
        stage_number += 1
        updates, handles = [], []
        def collect(_module, inputs, output):
            updates.append((output - inputs[0]).detach().cpu())
        for block in module.stage:
            handles.append(block.register_forward_hook(collect))
        try:
            x, _, _ = module(x)
        finally:
            for handle in handles:
                handle.remove()
        passes = [i for i, group in enumerate(module.execution_groups) for _ in group]
        if len(passes) != len(updates):
            raise RuntimeError("Observed updates do not match execution groups")
        records[stage_number] = update_statistics(updates, passes)
        records[stage_number]["example_maps"] = torch.stack(
            [u.abs().mean((0, 1)) for u in updates[:min(8, len(updates))]])
    return records


def filter_similarity(model):
    result = {}
    for number, index in enumerate(model.stage_feature_indices, 1):
        stage = model.features[index]
        filters = [m.weight.detach().float().cpu().flatten(1) for m in stage.modules()
                   if isinstance(m, nn.Conv2d) and m.groups == m.in_channels == m.out_channels]
        weights = F.normalize(torch.stack(filters), dim=-1, eps=1e-12)
        result[number] = torch.einsum("kcd,jcd->kjc", weights, weights).mean(-1)
    return result


def theoretical_field(model):
    field, stride, result = 4, 4, {}
    for number, index in enumerate(model.stage_feature_indices, 1):
        stage = model.features[index]
        field += sum(map(len, stage.execution_groups)) * (model.kernel_size - 1) * stride
        result[number] = {"local_receptive_field": field, "stride": stride}
        if number < model.active_stages:
            field += stride
            stride *= 2
    return result


def empirical_field(model, image):
    x = image.detach().clone().requires_grad_(True)
    maps = model.forward_spatial_features(x)
    result = {}
    for stage, entry in maps.items():
        feature = entry["features"]
        y = feature[0, :, feature.shape[-2] // 2, feature.shape[-1] // 2].square().mean()
        grad = torch.autograd.grad(y, x, retain_graph=True)[0][0].float().square().sum(0).detach().cpu()
        yy, xx = torch.meshgrid(torch.arange(grad.shape[0]), torch.arange(grad.shape[1]), indexing="ij")
        distance = ((yy - (grad.shape[0] - 1) / 2).square() + (xx - (grad.shape[1] - 1) / 2).square()).sqrt()
        order = distance.flatten().argsort()
        cumulative = grad.flatten()[order].cumsum(0)
        threshold = cumulative[-1] * 0.9
        radius = distance.flatten()[order][torch.searchsorted(cumulative, threshold).clamp_max(len(order)-1)]
        result[stage] = (grad, float(radius) if cumulative[-1] > 0 else None)
    return result


def save_heatmap(array, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(array, cmap="viridis", aspect="auto")
    ax.set_title(title)
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--val", required=True, help="ImageFolder validation directory")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--images", type=int, default=8)
    parser.add_argument("--ema", action="store_true")
    parser.add_argument("--erf", action="store_true")
    args = parser.parse_args()
    if args.images < 1:
        parser.error("--images must be positive")
    model, _ = load_model(args.checkpoint, ema=args.ema, device=args.device)
    model.eval()
    transform = transforms.Compose([
        transforms.Resize(int(args.size / 0.875), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(args.size), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    dataset = datasets.ImageFolder(args.val, transform=transform)
    args.output.mkdir(parents=True, exist_ok=True)
    collected = {}
    for i in range(min(args.images, len(dataset))):
        image = dataset[i][0].unsqueeze(0).to(args.device)
        for stage, stats in extract(model, image).items():
            collected.setdefault(stage, []).append(stats)
        if i == 0 and args.erf:
            for stage, (field, radius) in empirical_field(model, image).items():
                save_heatmap(field, args.output / f"stage{stage}_erf.png", f"Stage {stage} gradient energy")
                (args.output / f"stage{stage}_radius.json").write_text(json.dumps({"radius_90_pixels": radius}))
    summary = {"images": min(args.images, len(dataset)), "theoretical": theoretical_field(model), "stages": {}}
    for stage, records in collected.items():
        cosine = torch.stack([r["cosine"] for r in records]).mean(0)
        gram = torch.stack([r["gram"] for r in records]).mean(0)
        save_heatmap(cosine, args.output / f"stage{stage}_cosine.png", f"Stage {stage} update cosine")
        save_heatmap(gram, args.output / f"stage{stage}_gram.png", f"Stage {stage} centered normalized Gram")
        for j, field in enumerate(records[0]["example_maps"]):
            save_heatmap(field, args.output / f"stage{stage}_update{j}.png", f"Stage {stage} update {j}")
        def average(key):
            values = [r[key] for r in records if r[key] is not None]
            return sum(values) / len(values) if values else None
        summary["stages"][stage] = {k: average(k) for k in ("effective_rank", "within_pass", "across_pass")}
    for stage, matrix in filter_similarity(model).items():
        save_heatmap(matrix, args.output / f"stage{stage}_filters.png", f"Stage {stage} filter cosine")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
