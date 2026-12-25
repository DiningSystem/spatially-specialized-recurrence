from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.flop_counter import FlopCounterMode
from timm.utils import ModelEmaV3

from recognition.recurrent_cnn import RecurrentCNN
from recognition.imagenet_recurrent_cnn_official import evaluate, parse_args
from ssr import SSRSpec, build_model, parameter_report
from ssr.checkpoints import convert_state_dict
from ssr.models import ExplicitStage
from ssr.describe import sharing_audit

DEPTHS = (1, 2, 2, 1)
REPEATS = (2, 2, 2, 2)
KW = dict(convnext_version=2, conv_model="a", num_classes=5, kernel_size=3)


def baseline(**kwargs):
    return RecurrentCNN(DEPTHS, REPEATS, **(KW | kwargs))


def specialized(variant, **kwargs):
    return build_model(DEPTHS, REPEATS, spec=SSRSpec(variant, **kwargs), **KW)


@pytest.mark.parametrize("variant", ["B0", "B1", "B2", "B3", "B4"])
def test_baseline_equivalence_and_shapes(variant):
    torch.manual_seed(4)
    original = baseline().eval()
    model = specialized(variant, stages=(1, 2, 3, 4)).eval()
    convert_state_dict(original.state_dict(), model)
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        a, _ = original(x)
        b, _ = model(x)
    assert b.shape == (2, 5)
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    print(f"{variant}: max_abs={(a-b).abs().max().item():.3g}, "
          f"max_rel={((a-b).abs()/a.abs().clamp_min(1e-8)).max().item():.3g}")


@pytest.mark.parametrize("policy,expected", [("shared", 1), ("block", 2),
                                             ("repetition", 2), ("execution", 4)])
def test_operator_indexing_and_sharing(policy, expected):
    model = specialized("B1", stages=(3,), policy=policy)
    stage = model.features[model.stage_feature_indices[2]]
    assert isinstance(stage, ExplicitStage)
    assert len(stage.spatial_ops) == expected
    assert len({id(op.weight) for op in stage.spatial_ops}) == expected
    assert len(stage.stage) == 2
    assert len({id(b.pwconv1.weight) for b in stage.stage}) == 2
    assert stage.operator_ids == ([(0, 0), (0, 0)] if policy == "shared" else
                                  [(0, 1), (0, 1)] if policy == "block" else
                                  [(0, 0), (1, 1)] if policy == "repetition" else
                                  [(0, 1), (2, 3)])
    report = parameter_report(model, baseline())
    assert report["additional_depthwise"] == report["depthwise"] - parameter_report(baseline(), baseline())["depthwise"]


def test_lossy_policy_requires_consent():
    source = baseline()
    target = specialized("B1", stages=(3,), policy="shared")
    with pytest.raises(ValueError, match="unequal kernels"):
        convert_state_dict(source.state_dict(), target)
    convert_state_dict(source.state_dict(), target, allow_lossy=True)


@pytest.mark.parametrize("variant", ["B0", "B1", "B2", "B3", "B4"])
def test_pointwise_identity_audit(variant):
    audit = sharing_audit(specialized(variant))
    expected = 4 if variant == "B4" else 2
    assert audit[3]["pointwise_pairs"] == expected


@pytest.mark.parametrize("variant", ["B1", "B2", "B3", "B4"])
def test_gradients(variant):
    model = specialized(variant, stages=(1, 2, 3, 4)).train()
    model(torch.randn(2, 3, 64, 64))[0].square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_checkpointing_gradients():
    a = specialized("B3", stages=(3, 4)).train()
    b = specialized("B3", stages=(3, 4), checkpoint_blocks=True).train()
    b.load_state_dict(a.state_dict())
    x = torch.randn(2, 3, 64, 64)
    ya, yb = a(x)[0], b(x)[0]
    ya.sum().backward()
    yb.sum().backward()
    torch.testing.assert_close(ya, yb)
    for pa, pb in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(pa.grad, pb.grad)


def test_optimizer_ema_resume(tmp_path):
    model = specialized("B3")
    opt = torch.optim.AdamW(model.parameters())
    ema = ModelEmaV3(model, decay=0.9, foreach=False)
    model(torch.randn(2, 3, 64, 64))[0].sum().backward()
    opt.step()
    ema.update(model, step=1)
    path = tmp_path / "resume.pt"
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "model_ema": ema.module.state_dict()}, path)
    state = torch.load(path, weights_only=True)
    restored = specialized("B3")
    restored.load_state_dict(state["model"])
    opt2 = torch.optim.AdamW(restored.parameters())
    opt2.load_state_dict(state["optimizer"])
    ema2 = ModelEmaV3(restored, decay=0.9, foreach=False)
    ema2.module.load_state_dict(state["model_ema"])
    x = torch.randn(1, 3, 64, 64)
    torch.testing.assert_close(model(x)[0], restored(x)[0])
    torch.testing.assert_close(ema.module(x)[0], ema2.module(x)[0])
    assert len(opt2.state) == len(opt.state) > 0


def test_cpu_amp():
    model = specialized("B3")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = model(torch.randn(2, 3, 64, 64))[0]
    output.float().sum().backward()
    assert torch.isfinite(output).all()
    assert all(p.grad is not None for p in model.parameters())


@pytest.mark.skipif(not torch.distributed.is_available(), reason="distributed unavailable")
def test_cpu_ddp(tmp_path):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    try:
        dist.init_process_group("gloo", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1)
    except RuntimeError as exc:
        if "unsupported gloo device" in str(exc):
            pytest.skip(f"Installed Gloo cannot initialize on this host: {exc}")
        raise
    try:
        model = DistributedDataParallel(specialized("B3", checkpoint_blocks=True))
        model(torch.randn(2, 3, 64, 64))[0].sum().backward()
        assert all(p.grad is not None for p in model.parameters())
    finally:
        dist.destroy_process_group()


def test_flop_count_same_for_static_specialization():
    x = torch.randn(1, 3, 64, 64)
    counts = []
    for model in (baseline().eval(), specialized("B1").eval()):
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            model(x)
        counts.append(counter.get_total_flops())
    assert counts[0] > 0 and counts[0] == counts[1]


def test_upstream_evaluation():
    model = specialized("B3").eval()
    loader = DataLoader(TensorDataset(torch.randn(3, 3, 64, 64), torch.tensor([0, 1, 2])), batch_size=2)
    metrics = evaluate(SimpleNamespace(device=torch.device("cpu"), amp=False), model, loader)
    assert set(metrics) == {"loss", "acc1", "acc5"}
    assert metrics["acc5"] == 100
    assert parse_args(["--ssr-variant", "B1"]).ssr_variant == "B1"
