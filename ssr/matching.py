"""Search nearby baseline architectures for an explicitly reported budget match."""
import torch

from .models import SSRSpec, build_model
from .systems import count_macs


def measure(depths, repeats, spec, common, size):
    with torch.device("meta"):
        model = build_model(depths, repeats, spec=spec, **common).eval()
        params = sum(p.numel() for p in model.parameters())
        macs = count_macs(model, torch.empty(1, 3, size, size, device="meta"))
    return {"parameters": params, "macs": macs}


def match_budget(depths, repeats, target_spec, common, size, metric):
    if metric not in ("parameters", "macs"):
        raise ValueError("metric must be parameters or macs")
    target = measure(depths, repeats, target_spec, common, size)
    candidates = [(tuple(depths), tuple(repeats))]
    for stage in range(4):
        if not depths[stage]:
            continue
        for change in (-1, 1):
            d, r = list(depths), list(repeats)
            if metric == "parameters" and d[stage] + change > 0:
                d[stage] += change
            elif metric == "macs" and r[stage] + change > 0:
                r[stage] += change
            else:
                continue
            candidates.append((tuple(d), tuple(r)))
    evaluated = []
    for d, r in candidates:
        counts = measure(d, r, SSRSpec("B0"), common, size)
        error = abs(counts[metric] - target[metric]) / target[metric]
        evaluated.append((error, d, r, counts))
    error, d, r, counts = min(evaluated, key=lambda item: item[0])
    return {"metric": metric, "target": target, "control": counts, "arr1": list(d), "arr2": list(r),
            "relative_mismatch": error, "candidates_evaluated": len(evaluated)}
