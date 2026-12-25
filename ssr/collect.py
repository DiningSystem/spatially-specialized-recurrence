"""Collect observed training metrics into CSV, Markdown, LaTeX and plots."""
import argparse
import csv
import json
import statistics
from pathlib import Path


def collect(root):
    rows, signatures, seen = [], {}, set()
    for plan_path in sorted(root.rglob("plan.json")):
        plan = json.loads(plan_path.read_text())
        files = list(plan_path.parent.glob("*/metrics.jsonl"))
        if not files:
            continue
        if len(files) != 1:
            raise ValueError(f"Multiple metric files under {plan_path.parent}")
        metrics = [json.loads(line) for line in files[0].read_text().splitlines() if line.strip()]
        if not metrics:
            continue
        best = max(metrics, key=lambda r: r["ema"]["acc1"])
        config = json.loads((files[0].parent / "config.json").read_text())
        key = (plan["protocol"], plan["experiment"])
        run_key = (*key, plan["seed"])
        if run_key in seen:
            raise ValueError(f"Duplicate run {run_key}")
        seen.add(run_key)
        signature = plan.get("training_signature")
        if key in signatures and signatures[key] != signature:
            raise ValueError(f"Mixed training settings for {key}. Collect cohorts separately.")
        signatures[key] = signature
        reported_weights = "raw" if plan["protocol"] == "scratch" else "ema"
        reported = max(metrics, key=lambda r: r[reported_weights]["acc1"])
        rows.append({"protocol": plan["protocol"], "experiment": plan["experiment"], "seed": plan["seed"],
                     "reported_weights": reported_weights, "reported_acc1": reported[reported_weights]["acc1"],
                     "reported_epoch": reported["epoch"] + 1, "best_ema_acc1": best["ema"]["acc1"], "best_epoch": best["epoch"] + 1,
                     "ema_acc5_at_best": best["ema"]["acc5"],
                     "best_raw_acc1": max(r["raw"]["acc1"] for r in metrics),
                     "epochs_completed": len(metrics), "seconds": sum(r["epoch_sec"] for r in metrics),
                     "parameters": config["architecture"]["parameters"]})
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = collect(args.root)
    if not rows:
        parser.error("No observed metrics found")
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "runs.csv", rows)
    groups = {}
    for row in rows:
        groups.setdefault((row["protocol"], row["experiment"]), []).append(row)
    summary = []
    for (protocol, name), group in sorted(groups.items()):
        values = [r["reported_acc1"] for r in group]
        summary.append({"protocol": protocol, "experiment": name, "n": len(values),
                        "mean_acc1": statistics.mean(values),
                        "sd_acc1": statistics.stdev(values) if len(values) > 1 else None,
                        "parameters": group[0]["parameters"]})
    write_csv(args.output / "summary.csv", summary)
    md = ["| Protocol | Experiment | Seeds | Top-1 mean | SD | Parameters |",
          "|---|---|---:|---:|---:|---:|"]
    tex = [r"\begin{tabular}{llrrrr}", r"\hline",
           r"Protocol & Experiment & $n$ & Top-1 & SD & Parameters \\", r"\hline"]
    for r in summary:
        sd = "—" if r["sd_acc1"] is None else f'{r["sd_acc1"]:.2f}'
        md.append(f'| {r["protocol"]} | {r["experiment"]} | {r["n"]} | {r["mean_acc1"]:.2f} | {sd} | {r["parameters"]:,} |')
        name = r["experiment"].replace("_", r"\_")
        tex.append(f'{r["protocol"]} & {name} & {r["n"]} & {r["mean_acc1"]:.2f} & {sd} & {r["parameters"]} ' + r"\\")
    tex += [r"\hline", r"\end{tabular}"]
    (args.output / "table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (args.output / "table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(max(6, len(summary) * 0.7), 4))
    ax.bar(range(len(summary)), [r["mean_acc1"] for r in summary],
           yerr=[r["sd_acc1"] or 0 for r in summary], capsize=3)
    ax.set_xticks(range(len(summary)), [r["protocol"] + "/" + r["experiment"] for r in summary], rotation=60, ha="right")
    ax.set_ylabel("Best validation top-1 (%)")
    fig.tight_layout()
    fig.savefig(args.output / "accuracy.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
