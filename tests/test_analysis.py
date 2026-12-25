import numpy as np
import torch
from PIL import Image

from ssr import SSRSpec, build_model
from ssr.analyze import extract, filter_similarity, theoretical_field, empirical_field
from ssr.matching import match_budget
from ssr.segmentation import ADEImages, Segmenter, evaluate
from ssr.systems import benchmark, count_macs
from torch.utils.data import DataLoader


def model():
    return build_model((1, 2, 2, 1), (2, 2, 2, 2), spec=SSRSpec("B3"),
                       convnext_version=2, conv_model="a", num_classes=5, kernel_size=3)


def test_update_analysis_and_fields():
    m = model().eval()
    x = torch.randn(1, 3, 64, 64)
    records = extract(m, x)
    assert set(records) == {1, 2, 3, 4}
    for record in records.values():
        assert torch.isfinite(record["cosine"]).all()
        assert abs(record["gram"].trace().item() - 1) < 1e-5
        assert record["effective_rank"] >= 1
    assert len(filter_similarity(m)) == 4
    assert theoretical_field(m)[4]["stride"] == 32
    assert len(empirical_field(m, x)) == 4


def test_systems_and_matching():
    m = model().eval()
    assert count_macs(m, torch.randn(1, 3, 64, 64)) > 0
    result = benchmark(m, torch.device("cpu"), 64, 1, 1, 2)
    assert result["images_per_second"] > 0
    match = match_budget((1, 1, 1, 1), (2, 2, 2, 2), SSRSpec("B1"),
                         dict(convnext_version=2, conv_model="a", num_classes=5, kernel_size=3),
                         64, "parameters")
    assert match["relative_mismatch"] >= 0


def test_ade_decoder_and_metrics(tmp_path):
    for split in ("training", "validation"):
        images = tmp_path / "images" / split
        labels = tmp_path / "annotations" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        Image.new("RGB", (64, 64), (50, 60, 70)).save(images / "sample.jpg")
        Image.fromarray(np.ones((64, 64), dtype=np.uint8)).save(labels / "sample.png")
    data = ADEImages(tmp_path, "training", 64, training=True)
    segmenter = Segmenter(model())
    image, label = data[0]
    assert label.min() == 0
    out = segmenter(image[None])
    assert out.shape == (1, 150, 64, 64)
    out.mean().backward()
    metrics = evaluate(segmenter, DataLoader(ADEImages(tmp_path, "validation", 64)), "cpu")
    assert 0 <= metrics["miou"] <= 1
