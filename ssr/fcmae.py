"""Load a common timm FCMAE encoder into the repository's ConvNeXt V2 models."""
import hashlib
import re
from collections.abc import Mapping
from pathlib import Path

import torch

from .checkpoints import convert_state_dict
from .models import SSRSpec, build_model

SCALES = {
    "atto": {"model": "a", "depths": (2, 2, 6, 2), "epochs": 600, "warmup": 0,
             "base_lr": 0.0002, "weight_decay": 0.3, "drop_path_rate": 0.1,
             "mixup": 0.0, "cutmix": 0.0, "smoothing": 0.2},
    "nano": {"model": "n", "depths": (2, 2, 8, 2), "epochs": 600, "warmup": 0,
             "base_lr": 0.0002, "weight_decay": 0.3, "drop_path_rate": 0.1,
             "mixup": 0.5, "cutmix": 0.5, "smoothing": 0.2},
    "tiny": {"model": "t", "depths": (3, 3, 9, 3), "epochs": 300, "warmup": 40,
             "base_lr": 0.0008, "weight_decay": 0.05, "drop_path_rate": 0.2,
             "mixup": 0.8, "cutmix": 1.0, "smoothing": 0.1},
}
REPEATS = {"none": (1, 1, 1, 1), "late": (1, 1, 2, 2), "uniform": (2, 2, 2, 2)}


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_encoder(path, scale):
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, Mapping) and "format" in state:
        if state["format"] != "ssr-fcmae-v1" or state["scale"] != scale:
            raise ValueError("FCMAE bundle scale or format mismatch")
        state = state["encoder"]
    elif isinstance(state, Mapping) and "state_dict" in state:
        state = state["state_dict"]
    elif isinstance(state, Mapping) and "model" in state:
        state = state["model"]
    if not isinstance(state, Mapping) or not state or not all(torch.is_tensor(v) for v in state.values()):
        raise ValueError("Expected a timm-format FCMAE encoder state dictionary")
    return state


def timm_to_baseline(state, baseline, scale):
    """Map timm ConvNeXt V2 tensors into the local B0, keeping its new classifier."""
    recipe = SCALES[scale]
    if (baseline.conv_model != recipe["model"] or baseline.stage_depths != recipe["depths"]
            or baseline.kernel_size != 7 or baseline.convnext_version != 2):
        raise ValueError("FCMAE requires the matching native ConvNeXt V2 scale and kernel 7")
    result, used = {}, set()
    for name, target in baseline.state_dict().items():
        if name.startswith("head."):
            result[name] = target
            continue
        if name.startswith("stem."):
            source = name
        elif name.startswith("head_norm."):
            source = name.replace("head_norm.", "head.norm.", 1)
        else:
            match = re.fullmatch(r"features\.(\d+)\.stage\.(\d+)\.(.+)", name)
            down = re.fullmatch(r"features\.(\d+)\.(.+)", name)
            if match:
                feature, block, rest = match.groups()
                stage = baseline.stage_feature_indices.index(int(feature))
                replacements = {"dwconv.": "conv_dw.", "norm.": "norm.",
                                "pwconv1.": "mlp.fc1.", "pwconv2.": "mlp.fc2.",
                                "grn.gamma": "mlp.grn.weight", "grn.beta": "mlp.grn.bias"}
                suffix = next((v + rest[len(k):] for k, v in replacements.items() if rest.startswith(k)), None)
                if suffix is None:
                    raise KeyError(name)
                source = f"stages.{stage}.blocks.{block}.{suffix}"
            elif down and int(down.group(1)) % 2 == 1:
                feature, rest = down.groups()
                source = f"stages.{(int(feature) + 1) // 2}.downsample.{rest}"
            else:
                raise KeyError(name)
        if source not in state:
            raise KeyError(f"Missing FCMAE tensor {source} for {name}")
        value = state[source]
        if value.shape != target.shape:
            if value.numel() != target.numel() or not (
                ".pwconv" in name or ".grn." in name
            ):
                raise ValueError(f"FCMAE shape mismatch for {source}: {value.shape} vs {target.shape}")
            value = value.reshape(target.shape)
        result[name] = value
        used.add(source)
    extra = set(state) - used - {"head.fc.weight", "head.fc.bias"}
    if extra:
        raise ValueError(f"Unexpected FCMAE tensors: {sorted(extra)[:8]}")
    baseline.load_state_dict(result, strict=True)
    return baseline.state_dict()


def initialize_fcmae(model, path, scale, seed, allow_lossy=False):
    """Initialize every variant from the same encoder and seeded fresh classifier."""
    recipe = SCALES[scale]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        baseline = build_model(recipe["depths"], model.stage_repeats, spec=SSRSpec(),
                               convnext_version=2, conv_model=recipe["model"], kernel_size=7,
                               drop_path_rate=model.drop_path_rate, num_classes=model.head.out_features)
        torch.nn.init.trunc_normal_(baseline.head.weight, std=2e-5)
        torch.nn.init.zeros_(baseline.head.bias)
    source = timm_to_baseline(read_encoder(path, scale), baseline, scale)
    convert_state_dict(source, model, allow_lossy=allow_lossy)


def layer_id(name, model):
    """Assign every copied spatial operator to its original block's LR layer."""
    if name.startswith("stem."):
        return 1
    match = re.match(r"features\.(\d+)\.(.+)", name)
    depths = model.stage_depths
    if match:
        feature, rest = int(match.group(1)), match.group(2)
        if feature not in model.stage_feature_indices:
            stage = (feature + 1) // 2
            return sum(depths[:stage]) + 1
        stage = model.stage_feature_indices.index(feature)
        module = model.features[feature]
        parts = rest.split(".")
        if len(parts) >= 2 and parts[0] in ("stage", "spatial_ops"):
            block = int(parts[1])
            if parts[0] == "spatial_ops":
                block = module.spatial_sources[block]
            elif getattr(module, "untied", False):
                block = module.source_blocks[block]
            return sum(depths[:stage]) + 1 + block
    return sum(depths) + 1


def layer_groups(model, weight_decay, decay):
    if not 0 < decay <= 1:
        raise ValueError("Layer decay must be in (0, 1]")
    maximum = sum(model.stage_depths) + 1
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        level = layer_id(name, model)
        no_decay = parameter.ndim <= 1 or name.endswith((".bias", ".gamma", ".beta"))
        key = (level, no_decay)
        if key not in groups:
            groups[key] = {"params": [], "weight_decay": 0.0 if no_decay else weight_decay,
                           "lr_scale": decay ** (maximum - level)}
        groups[key]["params"].append(parameter)
    return list(groups.values())


def recipe_mismatches(args):
    """Compare the recorded training settings with the scale-specific paper recipe."""
    recipe = SCALES[args.fcmae_scale]
    expected = {
        "epochs": recipe["epochs"], "warmup_epochs": recipe["warmup"], "image_size": 224,
        "base_lr": recipe["base_lr"], "reference_batch_size": 256, "weight_decay": recipe["weight_decay"],
        "drop_path_rate": recipe["drop_path_rate"], "mixup": recipe["mixup"], "cutmix": recipe["cutmix"],
        "smoothing": recipe["smoothing"], "layer_decay": 0.9, "reprob": 0.25,
        "aa": "rand-m9-mstd0.5-inc1", "ema_decay": 0.9999, "min_lr": 1e-6,
        "warmup_lr": 1e-6, "color_jitter": 0.4,
    }
    mismatches = [f"{key}: expected={value!r}, actual={getattr(args, key)!r}"
                  for key, value in expected.items() if getattr(args, key) != value]
    batch = args.batch_size * args.world_size * args.grad_accum_steps
    if batch != 1024:
        mismatches.append(f"global_batch_size: expected=1024, actual={batch}")
    for key in ("limit_train", "limit_val"):
        if getattr(args, key):
            mismatches.append(f"{key}: expected=0, actual={getattr(args, key)}")
    return mismatches
