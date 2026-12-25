"""Explicitly indexed extensions to the upstream ConvNeXt V2 model."""
from copy import deepcopy
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torchvision.ops import stochastic_depth

from recognition.recurrent_cnn import RecurrentCNN, RepeatedStage, ConvNeXtV2Block


@dataclass(frozen=True)
class SSRSpec:
    variant: str = "B0"
    stages: tuple = (3, 4)
    policy: str = "block"
    reduction: int = 4
    checkpoint_blocks: bool = False

    def __post_init__(self):
        object.__setattr__(self, "stages", tuple(sorted(set(self.stages))))
        if self.variant not in ("B0", "B1", "B2", "B3", "B4"):
            raise ValueError("variant must be B0, B1, B2, B3 or B4")
        if self.policy not in ("shared", "block", "repetition", "execution"):
            raise ValueError("unknown spatial operator policy")
        if any(s not in (1, 2, 3, 4) for s in self.stages) or self.reduction < 1:
            raise ValueError("stages must be in 1..4 and reduction must be positive")


class Modulation(nn.Module):
    def __init__(self, width, reduction):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, max(1, width // reduction)),
                                 nn.GELU(), nn.Linear(max(1, width // reduction), 2 * width))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z):
        a, b = self.net(z.mean((2, 3))).chunk(2, dim=1)
        return (1 + a[:, :, None, None]) * z + b[:, :, None, None]


class ChannelBlock(nn.Module):
    """Own the original non-spatial modules once per distinct block."""
    def __init__(self, original, modulation, reduction):
        super().__init__()
        if not isinstance(original, ConvNeXtV2Block):
            raise TypeError("SSR requires upstream ConvNeXt V2 blocks")
        self.norm = original.norm
        self.pwconv1 = original.pwconv1
        self.act = original.act
        self.grn = original.grn
        self.pwconv2 = original.pwconv2
        self.modulation = Modulation(original.dwconv.in_channels, reduction) if modulation else None

    def forward(self, x, spatial, probability):
        z = spatial(x)
        if self.modulation is not None:
            z = self.modulation(z)
        z = self.norm(z.permute(0, 2, 3, 1))
        z = self.pwconv2(self.grn(self.act(self.pwconv1(z)))).permute(0, 3, 1, 2)
        return x + stochastic_depth(z, probability, "row", self.training)


class ExplicitStage(RepeatedStage):
    """A stage with immutable execution IDs, including optional checkpointing."""
    def __init__(self, original, spec, specialize=False, modulate=False, untie=False):
        groups = original.execution_groups
        original_blocks = original.stage
        super().__init__(original_blocks, original.repeats, original.drop_path_probs,
                         midloop=original.midloop)
        self.checkpoint_blocks = spec.checkpoint_blocks
        self.untied = untie
        self.specialize = specialize
        self.spatial_ops = nn.ModuleList()
        self.source_blocks = []
        self.spatial_sources = []
        self.operator_ids = []
        if untie:
            self.stage = nn.ModuleList()
            for group in groups:
                for block_id in group:
                    self.source_blocks.append(block_id)
                    self.stage.append(deepcopy(original_blocks[block_id]))
            return
        if not (specialize or modulate):
            return
        self.stage = nn.ModuleList(ChannelBlock(b, modulate, spec.reduction) for b in original_blocks)
        ids = {}
        for repeat_id, group in enumerate(groups):
            row = []
            for block_id in group:
                key = (0 if spec.policy == "shared" else block_id if spec.policy == "block"
                       else repeat_id if spec.policy == "repetition" else sum(map(len, groups[:repeat_id])) + len(row))
                if not specialize:
                    key = block_id
                if key not in ids:
                    ids[key] = len(self.spatial_ops)
                    self.spatial_ops.append(deepcopy(original_blocks[block_id].dwconv))
                    self.spatial_sources.append(block_id)
                row.append(ids[key])
            self.operator_ids.append(tuple(row))

    def forward(self, inputs, log_residuals=False, *, pass_observer=None, readout_observer=None):
        outputs, residuals, application = inputs, [], 0
        for repeat_id, group in enumerate(self.execution_groups):
            previous = outputs
            for position, block_id in enumerate(group):
                probability = self.drop_path_probs[application]
                if self.untied:
                    block = self.stage[application]
                    args = (outputs, probability)
                elif self.operator_ids:
                    block = self.stage[block_id]
                    args = (outputs, self.spatial_ops[self.operator_ids[repeat_id][position]], probability)
                else:
                    block = self.stage[block_id]
                    args = (outputs, probability)
                outputs = (checkpoint(block, *args, use_reentrant=False)
                           if self.checkpoint_blocks and self.training else block(*args))
                application += 1
            if pass_observer is not None:
                pass_observer(repeat_id + 1, outputs)
            if readout_observer is not None:
                readout_observer(outputs, None)
            if log_residuals:
                numerator = (outputs - previous).float().flatten(1).norm(dim=1).mean()
                denominator = outputs.float().flatten(1).norm(dim=1).mean().clamp_min(1e-8)
                residuals.append((numerator / denominator).item())
        return outputs, None, residuals


def build_model(depths, repeats, *, spec=SSRSpec(), **kwargs):
    """Build B0 with the untouched upstream model, or replace selected stages."""
    model = RecurrentCNN(depths, repeats, **kwargs)
    model.ssr_spec = spec
    if spec.variant == "B0" and not spec.checkpoint_blocks:
        return model
    if model.convnext_version != 2:
        raise ValueError("SSR variants require ConvNeXt V2")
    for stage_number, index in enumerate(model.stage_feature_indices, 1):
        selected = stage_number in spec.stages
        spatial = selected and spec.variant in ("B1", "B3")
        modulate = selected and spec.variant in ("B2", "B3")
        untie = spec.variant == "B4"
        if spatial or modulate or untie or spec.checkpoint_blocks:
            model.features[index] = ExplicitStage(model.features[index], spec, spatial, modulate, untie)
    return model


def parameter_report(model, baseline):
    """Count unique parameters; PyTorch deduplicates shared parameter objects."""
    def count(module):
        return sum(p.numel() for p in module.parameters())
    def spatial(module):
        return sum(count(m) for m in module.modules()
                   if isinstance(m, nn.Conv2d) and m.groups == m.in_channels == m.out_channels)
    total, reference = count(model), count(baseline)
    mod = sum(count(m) for m in model.modules() if isinstance(m, Modulation))
    return {"total": total, "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "baseline": reference, "depthwise": spatial(model),
            "additional_depthwise": spatial(model) - spatial(baseline),
            "modulation": mod, "increase": total - reference,
            "increase_percent": 100 * (total - reference) / reference}


def spec_dict(spec):
    return asdict(spec)
