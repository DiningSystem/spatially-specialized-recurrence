"""Convert raw upstream weights to a new architecture for a fresh optimizer."""
import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from .models import ExplicitStage, SSRSpec, build_model


def convert_state_dict(source, target, *, allow_lossy=False):
    """Map every target tensor from an upstream B0 state dictionary.

    New modulation tensors retain their identity initialization. Policies that
    merge different baseline spatial kernels require explicit lossy consent.
    """
    result = {}
    target_state = target.state_dict()
    stages = {f"features.{i}": m for i, m in enumerate(target.features)
              if isinstance(m, ExplicitStage)}
    for name, initial in target_state.items():
        parts = name.split(".")
        stage = stages.get(".".join(parts[:2]))
        source_name = name
        if stage is not None:
            if parts[2] == "spatial_ops":
                op = int(parts[3])
                block = stage.spatial_sources[op]
                source_name = ".".join(parts[:2] + ["stage", str(block), "dwconv"] + parts[4:])
                for group, ids in zip(stage.execution_groups, stage.operator_ids):
                    for other_block, other_op in zip(group, ids):
                        if other_op == op:
                            other = ".".join(parts[:2] + ["stage", str(other_block), "dwconv"] + parts[4:])
                            if not allow_lossy and not torch.equal(source[source_name], source[other]):
                                raise ValueError("Spatial policy merges unequal kernels. Use allow_lossy explicitly.")
            elif parts[2] == "stage":
                if "modulation" in parts:
                    result[name] = initial.clone()
                    continue
                if stage.untied:
                    parts[3] = str(stage.source_blocks[int(parts[3])])
                    source_name = ".".join(parts)
        if source_name not in source:
            raise KeyError(f"Missing baseline tensor {source_name} for {name}")
        value = source[source_name]
        if value.shape != initial.shape:
            raise ValueError(f"Shape mismatch for {name}: {value.shape} vs {initial.shape}")
        result[name] = value.detach().clone()
    target.load_state_dict(result, strict=True)
    return result


def model_kwargs(architecture, num_classes):
    return dict(num_classes=num_classes, convnext_version=architecture.get("convnext_version", 2),
                conv_model=architecture.get("conv_model", "t"),
                kernel_size=architecture.get("kernel_size", 7),
                midloop=architecture.get("midloop", 0),
                drop_path_rate=architecture.get("drop_path_rate", 0.0))


def convert_checkpoint(checkpoint, spec, *, allow_lossy=False):
    arch = checkpoint["config"]["architecture"]
    if arch.get("ssr", {}).get("variant", "B0") != "B0":
        raise ValueError("Conversion requires a B0 baseline checkpoint")
    classes = checkpoint["config"]["dataset"]["num_classes"]
    model = build_model(arch["arr1"], arch["arr2"], spec=spec, **model_kwargs(arch, classes))
    raw = convert_state_dict(checkpoint["model"], model, allow_lossy=allow_lossy)
    result = {"format": "ssr-warmstart-v1", "model": raw, "architecture": arch,
              "num_classes": classes, "ssr_spec": asdict(spec)}
    if "model_ema" in checkpoint:
        result["model_ema"] = convert_state_dict(checkpoint["model_ema"], model, allow_lossy=allow_lossy)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--variant", choices=["B0", "B1", "B2", "B3", "B4"], required=True)
    parser.add_argument("--stages", default="3,4")
    parser.add_argument("--policy", choices=["shared", "block", "repetition", "execution"], default="block")
    parser.add_argument("--reduction", type=int, default=4)
    parser.add_argument("--allow-lossy", action="store_true")
    args = parser.parse_args()
    spec = SSRSpec(args.variant, tuple(map(int, args.stages.split(","))), args.policy, args.reduction)
    if args.destination.exists():
        raise FileExistsError(args.destination)
    # Only load checkpoints from trusted sources.
    source = torch.load(args.source, map_location="cpu", weights_only=False)
    torch.save(convert_checkpoint(source, spec, allow_lossy=args.allow_lossy), args.destination)


if __name__ == "__main__":
    main()
