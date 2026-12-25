"""Report parameter counts and pointwise identity across executions."""
import argparse
import json

import torch

from .models import ExplicitStage, SSRSpec, build_model, parameter_report


def sharing_audit(model):
    result = {}
    for number, index in enumerate(model.stage_feature_indices, 1):
        stage = model.features[index]
        seen, rows, application = {}, [], 0
        for repeat, group in enumerate(stage.execution_groups):
            row = []
            for position, block_id in enumerate(group):
                untied = isinstance(stage, ExplicitStage) and stage.untied
                block = stage.stage[application if untied else block_id]
                identity = (id(block.pwconv1.weight), id(block.pwconv2.weight))
                key = application if untied else block_id
                if key in seen and seen[key] != identity:
                    raise AssertionError("Pointwise parameters changed across executions")
                seen[key] = identity
                row.append(key)
                application += 1
            rows.append(row)
        if len(set(seen.values())) != len(seen):
            raise AssertionError("Unexpected sharing between distinct pointwise blocks")
        result[number] = {"pointwise_pairs": len(seen), "execution_block_ids": rows,
                          "spatial_operators": len(stage.spatial_ops)
                          if isinstance(stage, ExplicitStage) and stage.operator_ids else len(seen)}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=["B0", "B1", "B2", "B3", "B4"], default="B1")
    p.add_argument("--stages", default="3,4")
    p.add_argument("--policy", choices=["shared", "block", "repetition", "execution"], default="block")
    p.add_argument("--arr1", default="3,3,3,1")
    p.add_argument("--arr2", default="6,6,6,6")
    p.add_argument("--conv-model", choices=["t", "a", "n"], default="t")
    p.add_argument("--kernel", type=int, default=7)
    p.add_argument("--classes", type=int, default=1000)
    args = p.parse_args()
    ints = lambda s: tuple(map(int, s.split(",")))
    kw = dict(convnext_version=2, conv_model=args.conv_model, kernel_size=args.kernel, num_classes=args.classes)
    with torch.device("meta"):
        baseline = build_model(ints(args.arr1), ints(args.arr2), spec=SSRSpec("B0"), **kw)
        model = build_model(ints(args.arr1), ints(args.arr2),
                            spec=SSRSpec(args.variant, ints(args.stages), args.policy), **kw)
    print(json.dumps({"parameters": parameter_report(model, baseline),
                      "sharing": sharing_audit(model)}, indent=2))


if __name__ == "__main__":
    main()
