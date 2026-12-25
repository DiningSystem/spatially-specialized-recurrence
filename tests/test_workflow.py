import json
import os
import subprocess
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PIL import Image

from ssr.audit import audit
from ssr.check_data import check_ade, check_imagenet
from ssr.preflight import inspect_cuda
from ssr.prepare_imagenet import ARCHIVES, prepare


def test_cuda_preflight(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "device", lambda i: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(
        name="NVIDIA L40S", total_memory=48 * 1024**3))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: (8, 9))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **kwargs: True)
    assert inspect_cuda(1, "bfloat16", True)["devices"][0]["capability"] == [8, 9]
    with pytest.raises(RuntimeError, match="Requested"):
        inspect_cuda(2)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **kwargs: False)
    with pytest.raises(RuntimeError, match="BF16"):
        inspect_cuda(1)


def test_prepare_requires_archives_and_preserves_outputs(tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare(tmp_path)
    for name in ARCHIVES:
        (tmp_path / name).touch()
    with patch("ssr.prepare_imagenet.parse_devkit_archive") as devkit, \
         patch("ssr.prepare_imagenet.parse_train_archive") as train, \
         patch("ssr.prepare_imagenet.parse_val_archive") as val:
        prepare(tmp_path)
        devkit.assert_called_once_with(tmp_path)
        train.assert_called_once_with(tmp_path)
        val.assert_called_once_with(tmp_path)
    (tmp_path / "train").mkdir()
    with pytest.raises(FileExistsError):
        prepare(tmp_path)


def test_dataset_checks(tmp_path):
    for split in ("train", "val"):
        (tmp_path / "im" / split / "class").mkdir(parents=True)
    with pytest.raises(ValueError, match="1000"):
        check_imagenet(tmp_path / "im")
    for split in ("training", "validation"):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "annotations" / split).mkdir(parents=True)
        (tmp_path / "images" / split / "one.jpg").touch()
        (tmp_path / "annotations" / split / "one.png").touch()
    assert check_ade(tmp_path) == {"training": 1, "validation": 1}


def test_upstream_l40s_dry_run():
    command = [sys.executable, "-m", "ssr.run", "--protocol", "scratch", "--data", "data",
               "--preset", "upstream", "--hardware-profile", "l40s", "--experiment", "main_b0",
               "--seeds", "0", "--dry-run"]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    assert "--kernel-size 3" in result.stdout
    assert "--batch-size 32" in result.stdout
    assert "--grad-accum-steps 128" in result.stdout
    assert "--ssr-variant B0" in result.stdout


def test_fairness_audit(tmp_path):
    for name in ("a", "b"):
        folder = tmp_path / name
        run = folder / "run"
        run.mkdir(parents=True)
        plan = {"protocol": "finetune", "experiment": name, "seed": 0, "init_sha256": "abc",
                "training_signature": {"protocol": {"epochs": 1}, "smoke": False}}
        (folder / "plan.json").write_text(json.dumps(plan))
        (run / "config.json").write_text(json.dumps({"training": {"amp": True}, "dataset": {"num_classes": 1000},
                                                     "architecture": {"kernel_size": 3}}))
        (run / "metrics.jsonl").write_text(json.dumps({"epoch": 0}) + "\n")
    assert audit(tmp_path, "finetune", ["a", "b"], [0])["passed"]
    path = tmp_path / "b" / "plan.json"
    plan = json.loads(path.read_text())
    plan["init_sha256"] = "different"
    path.write_text(json.dumps(plan))
    assert not audit(tmp_path, "finetune", ["a", "b"], [0])["passed"]
    plan["init_sha256"] = "abc"
    path.write_text(json.dumps(plan))
    cfg = tmp_path / "b" / "run" / "config.json"
    config = json.loads(cfg.read_text())
    config["architecture"]["kernel_size"] = 7
    cfg.write_text(json.dumps(config))
    assert not audit(tmp_path, "finetune", ["a", "b"], [0])["passed"]
    assert audit(tmp_path, "finetune", ["a", "b"], [0], ["kernel_size"])["passed"]


def test_runner_cpu_smoke(tmp_path):
    from pathlib import Path
    config = json.loads(Path("configs/experiments.json").read_text())
    config["base"].update(arr1=[1, 1, 1, 1], arr2=[2, 2, 2, 2], conv_model="a", kernel=3)
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(config))
    for split in ("train", "val"):
        for cls in ("a", "b"):
            folder = tmp_path / "data" / split / cls
            folder.mkdir(parents=True)
            Image.new("RGB", (72, 72)).save(folder / "sample.png")
    command = [sys.executable, "-m", "ssr.run", "--config", str(cfg), "--protocol", "scratch",
               "--data", str(tmp_path / "data"), "--output", str(tmp_path / "out"),
               "--experiment", "main_b1_execution", "--seeds", "0", "--device", "cpu",
               "--precision", "fp32", "--batch", "2", "--global-batch", "2", "--size", "64", "--smoke"]
    result = subprocess.run(command, capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="1"),
                            timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(list((tmp_path / "out").rglob("metrics.jsonl"))) == 1
