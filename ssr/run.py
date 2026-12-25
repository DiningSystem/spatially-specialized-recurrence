"""Launch reproducible experiment configurations through the upstream trainer."""
import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from .matching import match_budget
from .models import SSRSpec
from .preflight import inspect_cuda

ROOT = Path(__file__).resolve().parents[1]


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiments.json")
    parser.add_argument("--preset", choices=["research", "upstream"], default="research",
                        help="upstream preserves the pinned launcher architecture, including kernel 3")
    parser.add_argument("--hardware-profile", choices=["generic", "l40s"], default="generic")
    parser.add_argument("--experiment", action="append", default=[], help="Name, group, or all; repeatable")
    parser.add_argument("--protocol", choices=["scratch", "finetune"], required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--final", action="store_true", help="Use five seeds 0..4")
    parser.add_argument("--baseline", help="Trusted baseline path, optionally with {experiment}, {seed}, {kernel}")
    parser.add_argument("--allow-lossy-init", action="store_true")
    parser.add_argument("--nproc", type=int, default=1)
    parser.add_argument("--batch", type=int, default=None, help="Per-process batch size, default 32 on L40S or 128 otherwise")
    parser.add_argument("--global-batch", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--precision", choices=["bfloat16", "float16", "fp32"], default="bfloat16")
    parser.add_argument("--checkpoint-blocks", action="store_true", help="Recompute blocks to reduce activation memory")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume each selected run from its latest checkpoint")
    args = parser.parse_args()
    if args.batch is None:
        args.batch = 32 if args.hardware_profile == "l40s" else 128
    if args.resume and args.smoke:
        parser.error("Cannot resume a smoke run")
    if args.hardware_profile == "l40s" and args.device != "cuda":
        parser.error("The L40S profile requires --device cuda")
    if args.device == "cpu" and args.precision != "fp32":
        parser.error("Use --precision fp32 for CPU training")
    if args.protocol == "finetune" and not args.baseline and not args.resume:
        parser.error("finetune requires --baseline")
    if args.protocol == "scratch" and args.baseline:
        parser.error("scratch cannot use --baseline")
    if min(args.nproc, args.batch, args.global_batch) < 1 or args.global_batch % (args.nproc * args.batch):
        parser.error("global batch must be divisible by nproc * batch")
    config = json.loads(args.config.read_text())
    if args.preset == "upstream":
        preset = json.loads((ROOT / "configs/baseline_looped_convnext.json").read_text())
        config["base"] |= preset["architecture"]
        config["training"] = preset["training"]
    experiments = config["experiments"]
    selected = args.experiment or ["main"]
    names = [name for name, item in experiments.items()
             if "all" in selected or name in selected or item["group"] in selected]
    known = set(experiments) | {v["group"] for v in experiments.values()} | {"all"}
    if set(selected) - known:
        parser.error(f"Unknown selection {set(selected) - known}")
    seeds = list(range(5)) if args.final else list(map(int, args.seeds.split(",")))
    protocol = config["protocols"][args.protocol]
    training = config["training"]
    hardware = None
    if args.hardware_profile == "l40s" and not args.dry_run:
        hardware = inspect_cuda(args.nproc, args.precision, require_l40s=True)
    digests = {}
    for name in names:
        item = config["base"] | experiments[name]
        match = None
        if "match" in item:
            common = dict(convnext_version=2, conv_model=item["conv_model"], num_classes=1000,
                          kernel_size=item["kernel"])
            match = match_budget(item["arr1"], item["arr2"],
                                 SSRSpec("B1", tuple(item["stages"]), item.get("match_policy", "block")),
                                 common, args.size, item["match"])
            item["arr1"], item["arr2"] = match["arr1"], match["arr2"]
        for seed in seeds:
            run_dir = args.output.resolve() / args.protocol / name / f"seed{seed}"
            command = [sys.executable]
            if args.nproc > 1:
                command += ["-m", "torch.distributed.run", "--standalone",
                            f"--nproc_per_node={args.nproc}", "-m"]
            else:
                command += ["-m"]
            command += ["recognition.imagenet_recurrent_cnn_official",
                        "--data-root", args.data, "--output-dir", str(run_dir / "run"),
                        "--arr1", ",".join(map(str, item["arr1"])),
                        "--arr2", ",".join(map(str, item["arr2"])),
                        "--convnext-version", "2", "--conv-model", item["conv_model"],
                        "--kernel-size", str(item["kernel"]), "--ssr-variant", item["variant"],
                        "--ssr-stages", ",".join(map(str, item["stages"])), "--ssr-policy", item["policy"],
                        "--ssr-reduction", str(item["reduction"]), "--seed", str(seed),
                        "--epochs", str(protocol["epochs"]), "--warmup-epochs", str(protocol["warmup"]),
                        "--batch-size", str(args.batch), "--grad-accum-steps",
                        str(args.global_batch // (args.nproc * args.batch)), "--workers", str(args.workers),
                        "--image-size", str(args.size), "--device", args.device, "--wandb-mode", "disabled",
                        "--amp-dtype", args.precision if args.precision != "fp32" else "bfloat16",
                        "--no-amp" if args.precision == "fp32" else "--amp"]
            for key, value in training.items():
                command += ["--" + key.replace("_", "-"), str(value)]
            if args.checkpoint_blocks:
                command += ["--checkpoint-blocks"]
            exact = (args.protocol == "scratch" and args.size == 224 and args.global_batch == 4096
                     and protocol == {"epochs": 300, "warmup": 20})
            command += ["--strict-official-recipe" if exact else "--no-strict-official-recipe"]
            signature = {"training": training, "protocol": protocol, "preset": args.preset,
                         "size": args.size, "precision": args.precision, "batch": args.batch,
                         "global_batch": args.global_batch, "nproc": args.nproc, "workers": args.workers,
                         "checkpoint_blocks": args.checkpoint_blocks,
                         "allow_lossy_init": args.allow_lossy_init, "smoke": args.smoke,
                         "data": str(Path(args.data).resolve())}
            init_sha256 = None
            if args.protocol == "finetune" and not args.resume:
                baseline = args.baseline.format(experiment=name, seed=seed, kernel=item["kernel"])
                command += ["--init-baseline", baseline]
                if not args.dry_run:
                    if baseline not in digests:
                        digests[baseline] = file_digest(baseline)
                    init_sha256 = digests[baseline]
            if args.allow_lossy_init:
                command += ["--allow-lossy-init"]
            if args.smoke:
                command += ["--smoke"]
            if args.resume:
                plan_path = run_dir / "plan.json"
                if not plan_path.exists():
                    raise FileNotFoundError(plan_path)
                old = json.loads(plan_path.read_text())
                if old["configuration"] != item or old.get("training_signature") != signature:
                    raise ValueError(f"Resume configuration differs from {plan_path}")
                checkpoints = list(run_dir.glob("*/checkpoint_latest.pt"))
                if len(checkpoints) != 1:
                    raise ValueError(f"Expected one latest checkpoint under {run_dir}")
                command += ["--resume", str(checkpoints[0])]
            print(shlex.join(command), flush=True)
            if match:
                print(json.dumps({"experiment": name, "match": match}), flush=True)
            if args.dry_run:
                continue
            if args.resume:
                subprocess.run(command, cwd=ROOT, check=True, env=os.environ.copy())
                continue
            if (run_dir / "plan.json").exists():
                raise FileExistsError(f"{run_dir} already has a plan. Use --resume or a new output root.")
            run_dir.mkdir(parents=True, exist_ok=True)
            plan = {"experiment": name, "protocol": args.protocol, "seed": seed,
                    "configuration": item, "match": match, "command": command,
                    "training_signature": signature, "hardware": hardware, "init_sha256": init_sha256}
            (run_dir / "plan.json").write_text(json.dumps(plan, indent=2))
            subprocess.run(command, cwd=ROOT, check=True, env=os.environ.copy())


if __name__ == "__main__":
    main()
