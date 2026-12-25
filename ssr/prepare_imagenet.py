"""Arrange locally obtained ILSVRC2012 archives using torchvision's parser."""
import argparse
from pathlib import Path

from torchvision.datasets.imagenet import parse_devkit_archive, parse_train_archive, parse_val_archive

ARCHIVES = ("ILSVRC2012_devkit_t12.tar.gz", "ILSVRC2012_img_train.tar", "ILSVRC2012_img_val.tar")


def prepare(root):
    root = Path(root)
    missing = [name for name in ARCHIVES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing official archives under {root}: {missing}")
    if any((root / name).exists() for name in ("train", "val", "meta.bin")):
        raise FileExistsError("Use a fresh directory containing the three archives. Existing outputs are preserved.")
    parse_devkit_archive(root)
    parse_train_archive(root)
    parse_val_archive(root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path, help="Directory containing the three official archives")
    args = p.parse_args()
    prepare(args.root)
    print(f"Prepared train/ and val/ under {args.root}")


if __name__ == "__main__":
    main()
