import json
import os
import subprocess
import sys

import numpy as np
import torch
from PIL import Image

from ssr.models import build_model


def test_segmentation_uses_same_source_and_decoder(tmp_path):
    encoder = build_model((1, 1, 1, 1), (2, 2, 2, 2), convnext_version=2,
                          conv_model="a", kernel_size=3, num_classes=5)
    path = tmp_path / "baseline.pt"
    arch = {"arr1": [1, 1, 1, 1], "arr2": [2, 2, 2, 2], "convnext_version": 2,
            "conv_model": "a", "kernel_size": 3}
    torch.save({"model": encoder.state_dict(), "config": {"architecture": arch,
               "dataset": {"num_classes": 5}}}, path)
    for split in ("training", "validation"):
        images = tmp_path / "ade" / "images" / split
        labels = tmp_path / "ade" / "annotations" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        Image.new("RGB", (64, 64)).save(images / "sample.jpg")
        Image.fromarray(np.ones((64, 64), dtype=np.uint8)).save(labels / "sample.png")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for variant in ("B0", "B3"):
        result = subprocess.run([sys.executable, "-m", "ssr.segmentation", "--checkpoint", str(path),
            "--variant", variant, "--data", str(tmp_path / "ade"), "--output", str(tmp_path / variant),
            "--device", "cpu", "--epochs", "1", "--size", "64", "--batch", "1", "--workers", "0",
            "--lr", "0", "--seed", "7"], capture_output=True, text=True, env=env, timeout=180)
        assert result.returncode == 0, result.stdout + result.stderr
    configs = [json.loads((tmp_path / v / "config.json").read_text()) for v in ("B0", "B3")]
    assert configs[0]["checkpoint_sha256"] == configs[1]["checkpoint_sha256"]
    states = [torch.load(tmp_path / v / "checkpoint.pt", weights_only=True)["model"] for v in ("B0", "B3")]
    for name in states[0]:
        if name.startswith("decoder."):
            torch.testing.assert_close(states[0][name], states[1][name], atol=0, rtol=0)
