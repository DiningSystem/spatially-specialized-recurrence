"""Check ImageNet folder mappings or ADE20K image/annotation pairs."""
import argparse
import json
from pathlib import Path

from torchvision.datasets.folder import find_classes, IMG_EXTENSIONS


def check_imagenet(root, count=False):
    root = Path(root)
    _, train = find_classes(str(root / "train"))
    _, val = find_classes(str(root / "val"))
    if train != val:
        raise ValueError("Train and validation class folders differ")
    if len(train) != 1000:
        raise ValueError(f"Expected 1000 ImageNet classes, found {len(train)}")
    result = {"classes": len(train), "mapping_matches": True}
    if count:
        for split in ("train", "val"):
            result[split + "_images"] = sum(1 for p in (root / split).rglob("*")
                                             if p.is_file() and p.name.lower().endswith(IMG_EXTENSIONS))
    return result


def check_ade(root):
    root = Path(root)
    result = {}
    for split in ("training", "validation"):
        images = sorted((root / "images" / split).glob("*.jpg"))
        if not images:
            raise FileNotFoundError(f"No images for {split}")
        missing = [p.name for p in images if not (root / "annotations" / split / (p.stem + ".png")).is_file()]
        if missing:
            raise ValueError(f"Missing {len(missing)} annotations in {split}")
        result[split] = len(images)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=["imagenet", "ade20k"], required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--count-images", action="store_true", help="Scan all ImageNet files")
    args = p.parse_args()
    result = check_imagenet(args.root, args.count_images) if args.kind == "imagenet" else check_ade(args.root)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
