import io
import json
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

from ssr import prepare_hf as hf


def image_bytes(fmt="JPEG"):
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (20, 40, 60)).save(buffer, format=fmt)
    return buffer.getvalue()


def rows():
    return [{"label": i % 2, "image": {"bytes": image_bytes()}} for i in range(4)]


def test_write_and_resume_split(tmp_path):
    data = rows()
    result = hf.write_split(data, tmp_path, 4, 2)
    assert result == {"images": 4, "classes": 2, "new_files": 4}
    assert hf.validate_split(tmp_path, 4, 2) == 4
    assert hf.write_split(data, tmp_path, 4, 2)["new_files"] == 0
    assert (tmp_path / "0001" / "00000001.jpg").read_bytes() == data[1]["image"]["bytes"]
    (tmp_path / "0001" / "00000001.jpg").write_bytes(b"bad")
    with pytest.raises(ValueError, match="differs in size"):
        hf.write_split(data, tmp_path, 4, 2)


def test_formats_and_invalid_rows(tmp_path):
    data = [{"label": 0, "image": {"bytes": image_bytes("GIF")}},
            {"label": 1, "image": {"bytes": image_bytes("PPM")}}]
    hf.write_split(data, tmp_path / "formats", 2, 2)
    assert (tmp_path / "formats/0000/00000000.png").is_file()
    assert (tmp_path / "formats/0001/00000001.ppm").is_file()
    with pytest.raises(ValueError, match="Invalid label"):
        hf.write_split([{"label": -1, "image": {"bytes": image_bytes()}}], tmp_path / "bad", 1, 2)
    with pytest.raises(ValueError, match="bytes missing"):
        hf.write_split([{"label": 0, "image": {"path": "missing"}}], tmp_path / "bad2", 1, 2)


def test_cli_download_and_resume_with_mock_hub(tmp_path, monkeypatch):
    data = rows()
    calls = []

    class Hub:
        def auth_check(self, *args, **kwargs):
            pass

        def dataset_info(self, *args, **kwargs):
            return SimpleNamespace(sha="pinned-commit")

    class Dataset:
        features = {"image": object(), "label": SimpleNamespace(num_classes=2)}

        def cast_column(self, *args):
            return self

        def __iter__(self):
            return iter(data)

    def load(*args, **kwargs):
        calls.append(kwargs)
        return Dataset()

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=Hub, get_token=lambda: "test"))
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(Image=lambda **kw: object(), load_dataset=load))
    monkeypatch.setattr(hf, "NUM_CLASSES", 2)
    monkeypatch.setattr(hf, "SPLITS", {"train": ("train", 4), "validation": ("val", 4)})
    root = tmp_path / "imagenet"
    monkeypatch.setattr(sys, "argv", ["prepare_hf", "--root", str(root)])
    hf.main()
    manifest = json.loads((root / hf.MANIFEST).read_text())
    assert manifest["revision"] == "pinned-commit"
    assert manifest["completed"] == ["train", "validation"]
    assert len(calls) == 2 and all(c["streaming"] and c["revision"] == "pinned-commit" for c in calls)
    hf.main()
    assert len(calls) == 2
    assert not (root / ".ssr-hf-imagenet.lock").exists()
    monkeypatch.setattr(sys, "argv", ["prepare_hf", "--root", str(root), "--revision", "other"])
    # The mocked hub resolves every revision to the same commit.
    monkeypatch.setattr(Hub, "dataset_info", lambda *a, **kw: SimpleNamespace(sha="other-commit"))
    with pytest.raises(ValueError, match="different repository or revision"):
        hf.main()


def test_login_required(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=object, get_token=lambda: None))
    monkeypatch.setattr(sys, "argv", ["prepare_hf", "--root", str(tmp_path / "imagenet")])
    with pytest.raises(SystemExit) as error:
        hf.main()
    assert error.value.code == 2
    assert not (tmp_path / "imagenet").exists()


def test_hf_iterable_image_feature(tmp_path):
    datasets = pytest.importorskip("datasets")
    data = rows()
    features = datasets.Features({"image": datasets.Image(), "label": datasets.ClassLabel(names=["a", "b"])})
    dataset = datasets.Dataset.from_list(data, features=features).to_iterable_dataset()
    dataset = dataset.cast_column("image", datasets.Image(decode=False))
    assert hf.write_split(dataset, tmp_path, 4, 2)["new_files"] == 4
    assert hf.validate_split(tmp_path, 4, 2) == 4
