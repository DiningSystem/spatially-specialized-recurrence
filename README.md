# Spatially Specialized Recurrence

This repository tests spatial specialization in [Looped ConvNeXt](https://github.com/LouisCroix/looped-convnext). The recognition baseline is pinned to `ea713e58f043c0b5ac30017171861e45ecc1a122`. See [architecture and provenance](docs/architecture.md).

## What is the contribution?

**B1 is the main contribution.** It assigns depthwise spatial operators explicitly while sharing the pointwise projections across recurrent executions. B2 adds state-dependent modulation, B3 combines modulation with B1, and B4 unties every block application as a control. B0 is the original upstream model.

The requested B1 `block` policy is the primary specified configuration. Upstream already has one depthwise kernel per distinct block, reused across repetitions. B1 `block` therefore has the same sharing pattern as B0. The **B1 `execution` versus B0 comparison** tests the additional specialization hypothesis. Both are included in the main study. No performance benefit has been established.

## Quick start on an NVIDIA L40S

The L40S profile checks the GPU model and native BF16 support, defaults to a per-GPU batch of 32, and keeps the effective batch at 4096 through gradient accumulation. The batch default is a starting point. Memory use depends on the model and available GPU memory. Use the same settings for every model in a comparison.

1. Clone the private repository with your GitHub account and enter it.

```bash
git clone https://github.com/DiningSystem/spatially-specialized-recurrence.git
cd spatially-specialized-recurrence
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[test,data]"
```

These CUDA wheels are a documented PyTorch 2.8 installation option. Your NVIDIA driver must support the selected CUDA runtime. Check the [PyTorch installation table](https://pytorch.org/get-started/previous-versions/) and [NVIDIA compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/latest/) with your cluster administrator. For Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

2. Check the GPU and run a synthetic forward, backward, EMA and checkpoint test.

```bash
nvidia-smi
python -m ssr.preflight --require-l40s
python -m ssr.gpu_smoke --require-l40s --model t --variant B1 --policy execution
python -m ssr.gpu_smoke --require-l40s --model t --variant B4 --full-architecture --size 224 --batch 32
```

If the full B4 smoke test runs out of memory, lower the batch and use that same batch for every study model. For multiple L40S GPUs, also test distributed execution.

```bash
python -m ssr.preflight --require-l40s --nproc 2
python -m torch.distributed.run --standalone --nproc_per_node=2 -m ssr.gpu_smoke --require-l40s --variant B3 --policy execution
```

3. Obtain ImageNet under its terms and prepare the folder layout. Follow [dataset preparation](docs/datasets.md), then check the data.

```bash
python -m ssr.check_data --kind imagenet --root /data/imagenet --count-images
```

4. Preview the commands, then start the main comparison. Replace `/data/imagenet` with your data directory.

```bash
python -m ssr.run --protocol scratch --data /data/imagenet --hardware-profile l40s --nproc 1 --preset upstream --experiment main --dry-run
python -m ssr.run --protocol scratch --data /data/imagenet --hardware-profile l40s --nproc 1 --preset upstream --experiment main
```

The default study runs seeds 0, 1 and 2 sequentially. Add `--final` for seeds 0–4. Use `--seeds 0` for a single initial run. With multiple GPUs, set `--nproc` to the number allocated. If memory is insufficient, use a smaller `--batch` or add `--checkpoint-blocks` to the entire comparison. The launcher adjusts accumulation to preserve the requested global batch. It never automatically retries with a different precision or batch.

5. Audit completed runs and collect the results.

```bash
python -m ssr.audit outputs --protocol scratch
python -m ssr.collect outputs --output reports
```

The audit checks the selected runs, completed epochs, seeds, recorded training settings, baseline architecture settings, dataset sizes and recorded hardware. It exits with an error if the cohort differs. For five seeds use `--seeds 0,1,2,3,4`. Audit before reporting results. For intentional ablations, select the experiments with `--experiments` and allow only the architecture fields being varied, for example `--allow-architecture-change kernel_size`.

## Baseline presets

| Preset | Architecture | Use |
|---|---|---|
| `upstream` | V2 Tiny, ARR1 `3,3,3,1`, ARR2 `6,6,6,6`, kernel 3, MIDLOOP 0 | Preserves the pinned upstream launcher defaults |
| `research` | Same ARR1 and ARR2, kernel 7 | Default research study, matching the upstream model constructor kernel default |

The upstream preset and original launcher defaults are recorded in [baseline_looped_convnext.json](configs/baseline_looped_convnext.json). The upstream preset uses its recorded training recipe. The research preset uses the recipe in [experiments.json](configs/experiments.json). Both recipes match by default. The launcher applies the selected preset to every model in a comparison. Do not compare a kernel-3 B0 with a kernel-7 B1 as the main result.

```bash
python -m ssr.run --protocol scratch --data /data/imagenet --hardware-profile l40s --preset upstream --experiment main_b0 --output outputs_upstream
python -m ssr.run --protocol scratch --data /data/imagenet --hardware-profile l40s --preset research --experiment main --output outputs_research
```

Use separate output roots when running both presets, such as `--output outputs_upstream` and `--output outputs_research`. The original upstream launcher uses four GPUs with a per-GPU batch of 128. To reproduce that microbatch configuration on four L40S GPUs, add `--nproc 4 --batch 128` after checking memory. Different microbatch settings can change the training trajectory.

## Fair comparisons

Keep ARR1, ARR2, kernel, stage selection, data split and preprocessing, optimizer, schedule, augmentation, EMA, precision, effective batch, microbatch, world size and seed list fixed for the primary study. The common recipe is in [experiments.json](configs/experiments.json). The launcher records its command, configuration and hardware in each `plan.json`. The trainer records the resolved settings in `config.json`. Check these files when reviewing a run.

The main group includes B0, B1 block, B1 execution, B2, B3 block, B3 execution and B4. Parameter and MAC controls intentionally vary architecture and record the achieved mismatch. Fine-tuning uses a separate 30-epoch protocol and requires a trusted B0 checkpoint with matching architecture and kernel. The launcher hashes the source checkpoint to verify common initialization within a seed.

```bash
python -m ssr.run --protocol finetune --data /data/imagenet --hardware-profile l40s --preset upstream --experiment main --baseline /checkpoints/baseline.pt --output outputs_finetune
python -m ssr.audit outputs_finetune --protocol finetune
python -m ssr.collect outputs_finetune --output reports_finetune
```

Use `--baseline '/checkpoints/seed{seed}/baseline.pt'` for seed-specific starting checkpoints. Shared and repetition policies can merge unequal kernels. Conversion rejects this by default. Use `--allow-lossy-init` only for a separately documented experiment. Kernel and matched controls may need different baseline checkpoints.

## Ablations and resume

```bash
python -m ssr.run --protocol scratch --data /data/imagenet --hardware-profile l40s --preset upstream --experiment operators --experiment stages --experiment stages_execution
python -m ssr.run --protocol scratch --data /data/imagenet --hardware-profile l40s --preset upstream --experiment kernels --experiment modulation --experiment matched
python -m ssr.run --protocol scratch --data /data/imagenet --hardware-profile l40s --preset upstream --experiment main --resume
```

Resume requires the same run settings and `checkpoint_latest.pt` for every selected run. Select a single experiment and seed if only that run needs resuming. Checkpoints restore model, optimizer, scheduler, scaler, EMA and epoch-boundary RNG state. Warm-start conversion resets optimizer and schedule.

```bash
python -m ssr.checkpoints /checkpoints/baseline.pt /checkpoints/b3.pt --variant B3 --stages 3,4 --policy execution
python -m ssr.evaluate --checkpoint /checkpoints/b3.pt --val /data/imagenet/val --ema --device cuda
```

Only load trusted PyTorch checkpoints. Use the trainer help for direct invocation and all options.

## Analysis and dense prediction

```bash
python -m ssr.describe --variant B1 --policy execution
python -m ssr.analyze --checkpoint /checkpoints/best.pt --val /data/imagenet/val --device cuda --images 32 --output outputs/analysis --erf
python -m ssr.systems --checkpoint /checkpoints/best.pt --device cuda --precision bfloat16 --batches 1,32 --warmup 10 --repeats 30 --output outputs/systems.json
python -m ssr.check_data --kind ade20k --root /data/ADEChallengeData2016
python -m ssr.segmentation --checkpoint /checkpoints/best.pt --data /data/ADEChallengeData2016 --output outputs/ade_b1 --device cuda --epochs 40 --seed 0
```

For ADE20K, use the same decoder, seed, image size and budget for each encoder. See [analysis methods](docs/analysis.md) and [experiment design](docs/experiments.md).

## Slurm

Submit from the repository root. The included launcher requests four GPUs by default. Adjust the Slurm resource directives for your site and set `NPROC` to match the allocation.

```bash
sbatch --export=ALL,DATA_ROOT=/data/imagenet,NPROC=4 scripts/slurm.sh --protocol scratch --hardware-profile l40s --preset upstream --experiment main
```

## Verification and limits

Run the CPU test suite without datasets.

```bash
python -m pip install -e ".[test]"
python -m ssr.test_report
```

See the [test report](docs/test-report.md), [hardware limitations](docs/verification.md), [dataset guide](docs/datasets.md) and [troubleshooting](docs/troubleshooting.md). L40S execution, full ImageNet and ADE20K training, and multi-GPU performance still require hardware validation. The [parameter counts](docs/parameter-counts.json) are derived from model definitions. No benchmark accuracy or speed results are supplied.

The upstream root has no license file at the pinned commit. Retain attribution and obtain any necessary permission before public redistribution. This repository is intended for private research use.
