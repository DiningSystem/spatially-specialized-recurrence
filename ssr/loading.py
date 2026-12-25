"""Load trusted official checkpoints and SSR warm-start bundles."""
import torch

from .checkpoints import model_kwargs
from .models import SSRSpec, build_model


def load_model(path, *, ema=False, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") == "ssr-warmstart-v1":
        arch, classes = checkpoint["architecture"], checkpoint["num_classes"]
        spec = SSRSpec(**checkpoint["ssr_spec"])
    else:
        arch = checkpoint["config"]["architecture"]
        classes = checkpoint["config"]["dataset"]["num_classes"]
        spec = SSRSpec(**arch.get("ssr", {}))
    model = build_model(arch["arr1"], arch["arr2"], spec=spec, **model_kwargs(arch, classes))
    model.load_state_dict(checkpoint["model_ema" if ema else "model"], strict=True)
    return model.to(device), checkpoint
