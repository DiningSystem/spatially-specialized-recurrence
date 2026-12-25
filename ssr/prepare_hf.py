"""Download gated Hugging Face ImageNet-1K into the trainer's ImageFolder layout."""
import argparse
import io
import json
import os
from pathlib import Path

from PIL import Image

REPO_ID = "ILSVRC/imagenet-1k"
SPLITS = {"train": ("train", 1_281_167), "validation": ("val", 50_000)}
MANIFEST = ".ssr-hf-imagenet.json"
NUM_CLASSES = 1000
EXTENSIONS = {"JPEG": ".jpg", "MPO": ".jpg", "PNG": ".png", "WEBP": ".webp",
              "BMP": ".bmp", "PPM": ".ppm", "TIFF": ".tiff"}


def write_split(rows, destination, expected_count, num_classes=1000, progress=None):
    """Write original encoded bytes with stable names. Existing complete files can be reused."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    count, labels, written = 0, set(), 0
    for index, row in enumerate(rows):
        if index >= expected_count:
            raise ValueError(f"Split has more than {expected_count} records")
        label = row["label"]
        if isinstance(label, bool) or not isinstance(label, int) or not 0 <= label < num_classes:
            raise ValueError(f"Invalid label at row {index}: {label!r}")
        image = row["image"]
        data = image.get("bytes") if isinstance(image, dict) else None
        if not isinstance(data, bytes) or not data:
            raise ValueError(f"Image bytes missing at row {index}")
        with Image.open(io.BytesIO(data)) as decoded:
            extension = EXTENSIONS.get(decoded.format)
            if extension is None:
                # ImageFolder does not recognize every Pillow format.
                buffer = io.BytesIO()
                decoded.convert("RGB").save(buffer, format="PNG")
                data, extension = buffer.getvalue(), ".png"
        folder = destination / f"{label:04d}"
        folder.mkdir(exist_ok=True)
        path = folder / f"{index:08d}{extension}"
        if path.exists():
            if not path.is_file() or path.stat().st_size != len(data):
                raise ValueError(f"Existing file differs in size: {path}. Inspect it before retrying.")
        else:
            temporary = path.with_suffix(path.suffix + ".partial")
            with temporary.open("wb") as output:
                output.write(data)
            os.replace(temporary, path)
            written += 1
        labels.add(label)
        count += 1
        if progress is not None:
            progress.update(1)
    if count != expected_count or len(labels) != num_classes:
        raise ValueError(f"Expected {expected_count} images and {num_classes} classes, got {count} and {len(labels)}")
    return {"images": count, "classes": len(labels), "new_files": written}


def validate_split(path, expected_count, num_classes=1000):
    path = Path(path)
    folders = sorted(p for p in path.iterdir() if p.is_dir())
    expected = [f"{i:04d}" for i in range(num_classes)]
    if [p.name for p in folders] != expected:
        raise ValueError(f"Class folders differ from expected labels in {path}")
    count = sum(1 for folder in folders for p in folder.iterdir()
                if p.is_file() and p.suffix.lower() in EXTENSIONS.values())
    if count != expected_count:
        raise ValueError(f"Expected {expected_count} images in {path}, found {count}")
    return count


def save_manifest(path, manifest):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="New or previously prepared ImageNet directory")
    parser.add_argument("--revision", default=None, help="HF commit or branch. Defaults to main for new downloads")
    parser.add_argument("--splits", nargs="+", choices=list(SPLITS), default=list(SPLITS))
    args = parser.parse_args()
    from huggingface_hub import HfApi, get_token
    if not get_token():
        parser.error("Hugging Face login required. Accept the dataset terms and run 'hf auth login'.")
    api = HfApi()
    try:
        api.auth_check(REPO_ID, repo_type="dataset", token=True)
    except Exception as exc:
        raise SystemExit("Cannot access ILSVRC/imagenet-1k. Accept the dataset terms on Hugging Face and check your login.") from exc

    root = args.root.expanduser().resolve()
    manifest_path = root / MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
    revision = args.revision or (manifest["revision"] if manifest else "main")
    commit = api.dataset_info(REPO_ID, revision=revision, token=True).sha
    if not commit:
        raise ValueError("Hugging Face did not return a dataset revision")
    if manifest and (manifest.get("repo_id") != REPO_ID or manifest.get("revision") != commit):
        raise ValueError("Existing dataset uses a different repository or revision. Choose a fresh root.")
    if not manifest and root.exists() and any(root.iterdir()):
        raise ValueError("Output directory is not empty and has no matching manifest. Choose a fresh root.")
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".ssr-hf-imagenet.lock"
    try:
        lock_handle = lock.open("x", encoding="utf-8")
    except FileExistsError:
        raise SystemExit(f"Download lock exists at {lock}. Remove it only after confirming no downloader is running.")
    try:
        with lock_handle:
            lock_handle.write(str(os.getpid()))
        if manifest is None:
            manifest = {"repo_id": REPO_ID, "revision": commit, "completed": []}
            save_manifest(manifest_path, manifest)
        from datasets import Image as HFImage, load_dataset
        from tqdm import tqdm
        for split in dict.fromkeys(args.splits):
            folder, expected = SPLITS[split]
            if split in manifest["completed"]:
                validate_split(root / folder, expected, NUM_CLASSES)
                print(f"{split} already complete")
                continue
            dataset = load_dataset(REPO_ID, split=split, revision=commit, streaming=True, token=True)
            if not dataset.features or "image" not in dataset.features or "label" not in dataset.features:
                raise ValueError("Expected image and label columns in the Hugging Face dataset")
            label_feature = dataset.features["label"]
            if getattr(label_feature, "num_classes", None) != NUM_CLASSES:
                raise ValueError("Expected the ImageNet-1K ClassLabel mapping")
            dataset = dataset.cast_column("image", HFImage(decode=False))
            with tqdm(total=expected, desc=split, unit="image") as progress:
                result = write_split(dataset, root / folder, expected, NUM_CLASSES, progress=progress)
            validate_split(root / folder, expected, NUM_CLASSES)
            manifest["completed"].append(split)
            save_manifest(manifest_path, manifest)
            print(f"{split}: {result}")
    finally:
        lock.unlink(missing_ok=True)
    print(f"Prepared data at {root} using revision {commit}")


if __name__ == "__main__":
    main()
