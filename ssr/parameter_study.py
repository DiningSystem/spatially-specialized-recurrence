"""Generate parameter counts for the default Tiny study without allocating weights."""
import json
from pathlib import Path

import torch

from .describe import sharing_audit
from .models import SSRSpec, build_model, parameter_report


def main():
    kw = dict(convnext_version=2, conv_model="t", num_classes=1000, kernel_size=7)
    depths, repeats = (3, 3, 3, 1), (6, 6, 6, 6)
    result = {"configuration": {"arr1": depths, "arr2": repeats, "kernel": 7, "width": "tiny",
                                "classes": 1000, "stages": [3, 4], "policy": "block"}, "variants": {}}
    with torch.device("meta"):
        base = build_model(depths, repeats, spec=SSRSpec("B0"), **kw)
        for name, variant, policy in [(f"B{i}", f"B{i}", "block") for i in range(5)] + [
            ("B1_execution", "B1", "execution"), ("B3_execution", "B3", "execution")]:
            model = build_model(depths, repeats, spec=SSRSpec(variant, policy=policy), **kw)
            audit = sharing_audit(model)
            result["variants"][name] = parameter_report(model, base) | {
                "pointwise_pairs_by_stage": [audit[i]["pointwise_pairs"] for i in range(1, 5)]}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
