# Spatially Specialized Recurrence

A research extension of [Looped ConvNeXt](https://github.com/LouisCroix/looped-convnext) for testing spatial specialization with shared pointwise projections. The recognition baseline is pinned to upstream commit `ea713e58f043c0b5ac30017171861e45ecc1a122`. See [architecture and provenance](docs/architecture.md).

**Important experimental distinction** — upstream already has a separate depthwise kernel for each distinct block. B1 with the requested `block` policy therefore has the same sharing pattern as B0. B3 with `block` adds modulation to B0. Use the included `execution` comparisons to test additional spatial specialization across repetitions. No accuracy or speed improvement is established.

## Models

| Model | Behavior |
|---|---|
| B0 | Original upstream `RecurrentCNN` |
| B1 | Selected stages use explicit spatial operator IDs, with pointwise weights shared across repetitions |
| B2 | Baseline spatial kernels plus state-dependent modulation |
| B3 | Spatial specialization and modulation |
| B4 | Each block application has independent block parameters |

The `block` policy shares each kernel across repetitions. `execution` assigns a kernel to every application. `shared` uses one kernel per stage and `repetition` uses one per stage pass. The latter two can merge distinct baseline kernels during conversion and may require explicit lossy initialization.

## Install

Use Python 3.10 or later in a fresh virtual environment. Install matching PyTorch and torchvision builds for your hardware first. The CPU test environment used Python 3.11, PyTorch 2.8.0 and torchvision 0.23.0.

```bash
python -m venv .venv
# Activate .venv using the command for your shell.
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[test]"
python -m ssr.test_report
```

For GPU runs, install the matching CUDA wheels using the [PyTorch installation selector](https://pytorch.org/get-started/locally/) before installing this project. The test suite needs no dataset or GPU. See [test report](docs/test-report.md) and [hardware limitations](docs/verification.md).

## Data

Obtain ImageNet-1K separately under its applicable terms. The trainer expects `train/<class>/*` and `val/<class>/*` below the data root. Use the same class mapping for both splits. ADE20K uses `images/{training,validation}/*.jpg` and `annotations/{training,validation}/*.png`. Datasets and checkpoints are excluded from the repository.

## Reproduce

Run commands from the repository root. Replace paths with your own. The default study uses Tiny, ARR1 `3,3,3,1`, ARR2 `6,6,6,6`, kernel 7, and stages 3+4. These settings remain fixed across primary comparisons. The scratch protocol uses the upstream 300-epoch recipe and effective batch size 4096. Fine-tuning uses a separately configured 30-epoch schedule and a trusted supervised baseline checkpoint.

```bash
python -m ssr.run --protocol scratch --data /path/to/imagenet --nproc 4 --experiment main --dry-run
python -m ssr.run --protocol scratch --data /path/to/imagenet --nproc 4 --experiment main
python -m ssr.run --protocol scratch --data /path/to/imagenet --nproc 4 --experiment operators --experiment stages --experiment stages_execution
python -m ssr.run --protocol scratch --data /path/to/imagenet --nproc 4 --experiment kernels --experiment modulation --experiment matched
```

Initial runs use seeds 0, 1 and 2. Add `--final` for seeds 0 through 4. Use `--seeds 7,8,9` to select other seeds. Change the base configuration or protocols in `configs/experiments.json` before launching if resources require it. Record those changes with the results. Each run saves its command and matching details in `plan.json`.

```bash
python -m ssr.run --protocol finetune --data /path/to/imagenet --nproc 4 --experiment main --baseline /path/to/baseline.pt
python -m ssr.collect outputs --output reports
```

Fine-tuning requires a B0 checkpoint with matching architecture, class count and kernel size. A path template such as `/checkpoints/{experiment}/seed{seed}/baseline.pt` is supported. Budget-matched controls may require different baseline architectures. Kernel ablations require matching kernel sizes. Policies that merge unequal kernels fail conversion unless `--allow-lossy-init` is supplied. Report such runs separately.

For Slurm, submit from the repository root with `DATA_ROOT` set in the job environment.

```bash
sbatch --export=ALL,DATA_ROOT=/path/to/imagenet scripts/slurm.sh --protocol scratch --experiment main
bash scripts/local.sh --protocol scratch --data /path/to/imagenet --nproc 4 --experiment main
```

The launcher calculates gradient accumulation from `--global-batch`, `--batch` and `--nproc`. Their divisibility is checked. It uses the upstream trainer, data transforms, AdamW, cosine schedule, EMA, AMP, DDP and checkpoint format. The runner disables external W&B logging. To enable it, invoke the trainer directly with `--wandb-mode`. See `python -m recognition.imagenet_recurrent_cnn_official --help`.

## Checkpoints and evaluation

Only load checkpoints from trusted sources. PyTorch checkpoints can contain pickled objects. Conversion copies the raw and EMA weights when available and creates a warm-start bundle. It does not transfer optimizer state into a changed architecture. Resume the same architecture with the trainer's `--resume` and the original training arguments to restore optimizer, scheduler, scaler and EMA.

```bash
python -m ssr.checkpoints /path/to/baseline.pt /path/to/b3-warmstart.pt --variant B3 --stages 3,4 --policy execution
python -m recognition.imagenet_recurrent_cnn_official --data-root /path/to/imagenet --arr1 3,3,3,1 --arr2 6,6,6,6 --ssr-variant B3 --ssr-stages 3,4 --ssr-policy execution --init-weights /path/to/b3-warmstart.pt
python -m ssr.evaluate --checkpoint /path/to/checkpoint_best.pt --val /path/to/imagenet/val --ema --device cuda
```

For a direct resume, supply the same architecture, batch, schedule, seed and world size used in the original run, plus `--resume /path/to/checkpoint_latest.pt`. Do not combine resume with initialization flags.

## Analysis

```bash
python -m ssr.describe --variant B1 --policy execution
python -m ssr.parameter_study
python -m ssr.analyze --checkpoint /path/to/checkpoint_best.pt --val /path/to/imagenet/val --device cuda --images 32 --output outputs/analysis --erf
python -m ssr.systems --checkpoint /path/to/checkpoint_best.pt --device cuda --batches 1,32 --warmup 10 --repeats 30 --output outputs/systems.json
python -m ssr.segmentation --checkpoint /path/to/checkpoint_best.pt --data /path/to/ADE20K --output outputs/ade_b1 --device cuda --epochs 40 --seed 0
```

Analysis uses deterministic validation ordering and center crops. Keep the same image count and preprocessing for every model. The system benchmark reports measured latency and a saved-tensor memory estimate. Convolution and linear MAC counts omit normalization, pooling, activation and modulation arithmetic. See [analysis details](docs/analysis.md).

## Experiment coverage

| Question | Configuration group |
|---|---|
| Main B0–B4 and execution specialization | `main` |
| Shared, block, repetition, execution operators | `operators` |
| Stages 1, 2, 3, 4, 3+4, all | `stages`, `stages_execution` |
| Kernel sizes 3, 5, 7 | `kernels` |
| Modulation and combined model | `modulation` |
| Parameter and MAC controls | `matched` |
| Dense prediction | `ssr.segmentation` |

Matched controls search a small neighborhood of B0 architectures and record the achieved mismatch. They are approximate controls. The MAC target uses Conv2d and Linear operations at the requested image size. See [experiment notes](docs/experiments.md) and [troubleshooting](docs/troubleshooting.md).

## Evidence and limits

[Parameter counts](docs/parameter-counts.json) are computed from model definitions. [Test results](docs/test-report.md) cover synthetic CPU behavior. No ImageNet or ADE20K accuracy, GPU timing, or scientific conclusions are supplied. Evaluate the hypothesis against task performance across seeds.

The upstream repository has no root license file at the pinned commit. Retain attribution and obtain any necessary permission before public redistribution. This repository is intended for private research use.
