import os
import subprocess
import sys
from pathlib import Path

from PIL import Image


def test_upstream_training_conversion_and_resume(tmp_path):
    data = tmp_path / "data"
    for split in ("train", "val"):
        for cls in ("a", "b"):
            folder = data / split / cls
            folder.mkdir(parents=True)
            for i in range(2):
                Image.new("RGB", (72, 72), (40 + i * 30, 70, 100)).save(folder / f"{i}.png")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    common = [sys.executable, "-m", "recognition.imagenet_recurrent_cnn_official",
              "--device", "cpu", "--no-amp", "--data-root", str(data), "--conv-model", "a",
              "--arr1", "1,1,1,1", "--arr2", "2,2,2,2", "--kernel-size", "3",
              "--image-size", "64", "--epochs", "2", "--warmup-epochs", "0",
              "--batch-size", "2", "--grad-accum-steps", "1", "--workers", "0",
              "--save-every", "1", "--wandb-mode", "disabled"]
    def run(extra):
        result = subprocess.run(common + extra, capture_output=True, text=True, env=env,
                                cwd=Path(__file__).resolve().parents[1], timeout=180)
        assert result.returncode == 0, result.stdout + result.stderr
    run(["--output-dir", str(tmp_path / "baseline"), "--ssr-variant", "B0"])
    baseline = next(tmp_path.glob("baseline*/checkpoint_final.pt"))
    run(["--output-dir", str(tmp_path / "combined"), "--ssr-variant", "B3", "--init-baseline", str(baseline)])
    first = next(tmp_path.glob("combined*/checkpoint_epoch_0001.pt"))
    run(["--output-dir", str(tmp_path / "combined"), "--ssr-variant", "B3", "--resume", str(first)])
    assert (first.parent / "checkpoint_final.pt").is_file()
