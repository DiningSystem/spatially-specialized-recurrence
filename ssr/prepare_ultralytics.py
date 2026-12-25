"""Optionally retrieve ImageNet through the installed Ultralytics downloader."""
import argparse
from pathlib import Path
from unittest.mock import patch

from .check_data import check_imagenet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="New directory named imagenet")
    parser.add_argument("--download", action="store_true", help="Allow the upstream download and extraction scripts")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if not args.download:
        parser.error("Pass --download to authorize the large download and upstream scripts")
    if root.name != "imagenet":
        parser.error("--root must end in imagenet")
    if root.exists():
        raise FileExistsError(f"{root} already exists. Use a fresh location or inspect the existing data.")
    from ultralytics.data import utils
    # Override the directory only for this call without modifying global Ultralytics settings.
    with patch.object(utils, "SETTINGS", dict(utils.SETTINGS, datasets_dir=str(root.parent))):
        result = utils.check_cls_dataset("imagenet")
    if Path(result["train"]).resolve() != root / "train":
        raise ValueError("Ultralytics returned an unexpected dataset path")
    print(check_imagenet(root, count=True))


if __name__ == "__main__":
    main()
