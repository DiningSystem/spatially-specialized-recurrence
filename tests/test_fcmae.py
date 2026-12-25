"""Synthetic tests for the shared FCMAE path."""
import os
import subprocess
import sys

import pytest
import timm
import torch
from PIL import Image

from ssr.fcmae import SCALES, initialize_fcmae, layer_groups, layer_id, timm_to_baseline
from ssr.models import SSRSpec, build_model


def make_model(variant="B0"):
    return build_model(SCALES["atto"]["depths"], (1, 1, 2, 2),
                       spec=SSRSpec(variant, (3, 4), "execution"),
                       convnext_version=2, conv_model="a", kernel_size=7, num_classes=5)


def test_timm_encoder_equivalence():
    torch.set_num_threads(1)
    encoder = timm.create_model("convnextv2_atto.fcmae", pretrained=False, num_classes=0).eval()
    model = build_model(SCALES["atto"]["depths"], (1, 1, 1, 1), convnext_version=2,
                        conv_model="a", kernel_size=7, num_classes=5).eval()
    timm_to_baseline(encoder.state_dict(), model, "atto")
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        expected = encoder.forward_head(encoder.forward_features(x), pre_logits=True)
        actual = model.forward_features(x)[0]
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


def test_fcmae_common_initialization_and_layers(tmp_path):
    encoder = timm.create_model("convnextv2_atto.fcmae", pretrained=False, num_classes=0)
    path = tmp_path / "encoder.pt"
    torch.save({"format": "ssr-fcmae-v1", "scale": "atto", "encoder": encoder.state_dict()}, path)
    baseline = make_model().eval()
    initialize_fcmae(baseline, path, "atto", 42)
    x = torch.randn(1, 3, 64, 64)
    for variant in ("B1", "B2", "B3", "B4"):
        model = make_model(variant).eval()
        initialize_fcmae(model, path, "atto", 42)
        torch.testing.assert_close(model(x)[0], baseline(x)[0], atol=1e-6, rtol=1e-5)
        groups = layer_groups(model, 0.3, 0.9)
        params = [p for g in groups for p in g["params"]]
        assert len(params) == len({id(p) for p in params}) == len(list(model.parameters()))
        assert all(0 < g["lr_scale"] <= 1 for g in groups)
        assert layer_id("head.weight", model) == sum(SCALES["atto"]["depths"]) + 1
    with pytest.raises(ValueError, match="scale"):
        initialize_fcmae(make_model(), path, "nano", 42)


def test_fcmae_dry_run_and_smoke(tmp_path):
    encoder = timm.create_model("convnextv2_atto.fcmae", pretrained=False, num_classes=0)
    weights = tmp_path / "encoder.pt"
    torch.save({"format": "ssr-fcmae-v1", "scale": "atto", "encoder": encoder.state_dict()}, weights)
    for split in ("train", "val"):
        for cls in ("a", "b"):
            folder = tmp_path / "data" / split / cls
            folder.mkdir(parents=True)
            Image.new("RGB", (72, 72)).save(folder / "sample.png")
    command = [sys.executable, "-m", "ssr.run", "--protocol", "fcmae", "--fcmae-scale", "atto",
               "--fcmae-weights", str(weights), "--data", str(tmp_path / "data"),
               "--output", str(tmp_path / "out"), "--experiment", "main_b1_execution",
               "--seeds", "0", "--device", "cpu", "--precision", "fp32", "--batch", "2",
               "--global-batch", "2", "--size", "64"]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    dry = subprocess.run(command + ["--dry-run"], capture_output=True, text=True, env=env, timeout=180)
    assert dry.returncode == 0, dry.stderr
    assert "--epochs 600" in dry.stdout and "--layer-decay 0.9" in dry.stdout
    result = subprocess.run(command + ["--smoke"], capture_output=True, text=True, env=env, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    import json
    cfg = json.loads(next((tmp_path / "out").rglob("config.json")).read_text())
    plan = json.loads(next((tmp_path / "out").rglob("plan.json")).read_text())
    assert cfg["initialization"]["sha256"] == plan["init_sha256"]
    assert cfg["training"]["layerwise_lr_decay"] == 0.9


@pytest.mark.parametrize("scale", ["nano", "tiny"])
def test_native_scale_mapping(scale):
    torch.set_num_threads(1)
    recipe = SCALES[scale]
    encoder = timm.create_model(f"convnextv2_{scale}.fcmae", pretrained=False, num_classes=0).eval()
    model = build_model(recipe["depths"], (1, 1, 1, 1), convnext_version=2,
                        conv_model=recipe["model"], kernel_size=7, num_classes=5).eval()
    timm_to_baseline(encoder.state_dict(), model, scale)
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        expected = encoder.forward_head(encoder.forward_features(x), pre_logits=True)
        actual = model.forward_features(x)[0]
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


def test_fcmae_checkpoint_resume(tmp_path):
    import json
    encoder = timm.create_model("convnextv2_atto.fcmae", pretrained=False, num_classes=0)
    weights = tmp_path / "encoder.pt"
    torch.save({"format": "ssr-fcmae-v1", "scale": "atto", "encoder": encoder.state_dict()}, weights)
    for split in ("train", "val"):
        for cls in ("a", "b"):
            folder = tmp_path / "data" / split / cls
            folder.mkdir(parents=True)
            Image.new("RGB", (72, 72)).save(folder / "sample.png")
    common = [sys.executable, "-m", "recognition.imagenet_recurrent_cnn_official",
              "--data-root", str(tmp_path / "data"), "--output-dir", str(tmp_path / "run"),
              "--arr1", "2,2,6,2", "--arr2", "1,1,2,2", "--convnext-version", "2",
              "--conv-model", "a", "--kernel-size", "7", "--ssr-variant", "B3",
              "--ssr-policy", "execution", "--fcmae-scale", "atto", "--layer-decay", "0.9",
              "--epochs", "2", "--warmup-epochs", "0", "--batch-size", "2",
              "--grad-accum-steps", "1", "--workers", "0", "--image-size", "64",
              "--device", "cpu", "--no-amp", "--no-strict-official-recipe",
              "--save-every", "1", "--wandb-mode", "disabled"]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    first = subprocess.run(common + ["--init-fcmae", str(weights)], capture_output=True,
                           text=True, env=env, timeout=180)
    assert first.returncode == 0, first.stdout + first.stderr
    checkpoint = next(tmp_path.glob("run*/checkpoint_epoch_0001.pt"))
    before = json.loads((checkpoint.parent / "config.json").read_text())["initialization"]
    resumed = subprocess.run(common + ["--resume", str(checkpoint)], capture_output=True,
                             text=True, env=env, timeout=180)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    after = json.loads((checkpoint.parent / "config.json").read_text())["initialization"]
    assert before == after and after["sha256"]
