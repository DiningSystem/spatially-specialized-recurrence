"""Launch reproducible experiment configurations through the upstream trainer."""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from .matching import match_budget
from .models import SSRSpec

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiments.json")
    parser.add_argument("--experiment", action="append", default=[], help="Name, group, or all; repeatable")
    parser.add_argument("--protocol", choices=["scratch", "finetune"], required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--final", action="store_true", help="Use five seeds 0..4")
    parser.add_argument("--baseline", help="Trusted baseline path, optionally with {experiment}, {seed}, {kernel}")
    parser.add_argument("--allow-lossy-init", action="store_true")
    parser.add_argument("--nproc", type=int, default=1)
    parser.add_argument("--batch", type=int, default=128, help="Per-process batch size")
    parser.add_argument("--global-batch", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.protocol == "finetune" and not args.baseline:
        parser.error("finetune requires --baseline")
    if args.protocol == "scratch" and args.baseline:
        parser.error("scratch cannot use --baseline")
    if min(args.nproc, args.batch, args.global_batch) < 1 or args.global_batch % (args.nproc * args.batch):
        parser.error("global batch must be divisible by nproc * batch")
    config = json.loads(args.config.read_text())
    experiments = config["experiments"]
    selected = args.experiment or ["main"]
    names = [name for name, item in experiments.items()
             if "all" in selected or name in selected or item["group"] in selected]
    known = set(experiments) | {v["group"] for v in experiments.values()} | {"all"}
    if set(selected) - known:
        parser.error(f"Unknown selection {set(selected) - known}")
    seeds = list(range(5)) if args.final else list(map(int, args.seeds.split(",")))
    protocol = config["protocols"][args.protocol]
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
                        "--image-size", str(args.size), "--device", args.device, "--wandb-mode", "disabled"]
            if args.protocol == "finetune":
                command += ["--init-baseline", args.baseline.format(experiment=name, seed=seed, kernel=item["kernel"])]
            if args.allow_lossy_init:
                command += ["--allow-lossy-init"]
            if args.smoke:
                command += ["--smoke"]
            print(shlex.join(command), flush=True)
            if match:
                print(json.dumps({"experiment": name, "match": match}), flush=True)
            if args.dry_run:
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            plan = {"experiment": name, "protocol": args.protocol, "seed": seed,
                    "configuration": item, "match": match, "command": command}
            (run_dir / "plan.json").write_text(json.dumps(plan, indent=2))
            subprocess.run(command, cwd=ROOT, check=True, env=os.environ.copy())


if __name__ == "__main__":
    main()
