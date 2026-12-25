"""Check a comparison cohort for matching training settings and completed seeds."""
import argparse
import json
from pathlib import Path

TRAIN_KEYS = ("epochs", "warmup_epochs", "effective_batch_size", "peak_lr", "updates_per_epoch",
              "total_updates", "optimizer", "optimizer_betas", "optimizer_eps", "weight_decay",
              "mixup", "cutmix", "smoothing", "reprob", "aa", "color_jitter", "ema_decay",
              "drop_path_rate", "image_size", "amp", "amp_dtype", "grad_accum_steps",
              "batch_size", "world_size", "reference_batch_size", "base_lr", "warmup_lr", "min_lr",
              "layerwise_lr_decay")
ARCH_KEYS = ("arr1", "arr2", "conv_model", "convnext_version", "kernel_size", "midloop", "drop_path_rate")


def audit(root, protocol, names, seeds, allow_architecture_change=()):
    errors, records = [], {}
    for path in root.rglob("plan.json"):
        plan = json.loads(path.read_text())
        if plan["protocol"] != protocol or plan["experiment"] not in names or plan["seed"] not in seeds:
            continue
        key = (plan["experiment"], plan["seed"])
        if key in records:
            errors.append(f"Duplicate run {key}")
            continue
        files = list(path.parent.glob("*/metrics.jsonl"))
        if len(files) != 1:
            errors.append(f"{key}: expected one metrics file")
            continue
        config = json.loads((files[0].parent / "config.json").read_text())
        metrics = [json.loads(line) for line in files[0].read_text().splitlines() if line.strip()]
        expected = plan.get("training_signature", {}).get("protocol", {}).get("epochs")
        if not expected or len(metrics) != expected or [m["epoch"] for m in metrics] != list(range(expected)):
            errors.append(f"{key}: incomplete or inconsistent epochs")
        if plan.get("training_signature", {}).get("smoke"):
            errors.append(f"{key}: smoke run cannot be used for comparison")
        if protocol == "fcmae":
            initialization = config.get("initialization", {})
            if initialization.get("kind") != "fcmae" or not plan.get("init_sha256") or initialization.get("sha256") != plan["init_sha256"]:
                errors.append(f"{key}: recorded FCMAE initialization does not match the plan")
        training = config["training"]
        records[key] = {"signature": plan.get("training_signature"),
                        "training": {k: training.get(k) for k in TRAIN_KEYS},
                        "architecture": {k: config["architecture"].get(k) for k in ARCH_KEYS
                                         if k not in allow_architecture_change},
                        "dataset": config["dataset"], "init": plan.get("init_sha256"),
                        "devices": (plan.get("hardware") or {}).get("devices")}
    for name in names:
        for seed in seeds:
            if (name, seed) not in records:
                errors.append(f"Missing {name}, seed {seed}")
    if records:
        first = next(iter(records.values()))
        for key, record in records.items():
            for field in ("signature", "training", "architecture", "dataset", "devices"):
                if record[field] != first[field]:
                    errors.append(f"{key}: {field} differs from the cohort")
        if protocol == "fcmae" and len({r["init"] for r in records.values()}) != 1:
            errors.append("FCMAE runs must use one common pretrained encoder")
        if protocol in ("finetune", "fcmae"):
            for seed in seeds:
                hashes = {r["init"] for (name, s), r in records.items() if s == seed}
                if None in hashes or len(hashes) != 1:
                    errors.append(f"Seed {seed}: initialization checkpoints differ or lack hashes")
    return {"passed": not errors, "runs_checked": len(records), "issues": errors}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--protocol", choices=["scratch", "finetune", "fcmae"], required=True)
    p.add_argument("--experiments", default="main_b0,main_b1,main_b1_execution,main_b2,main_b3,main_b3_execution,main_b4")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--allow-architecture-change", action="append", choices=ARCH_KEYS, default=[],
                   help="Allow an intentional architecture difference in an ablation")
    args = p.parse_args()
    result = audit(args.root, args.protocol, args.experiments.split(","), list(map(int, args.seeds.split(","))),
                   args.allow_architecture_change)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
