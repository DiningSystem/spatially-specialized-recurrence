# Spatially Specialized Recurrence

This repository tests spatial specialization in [Looped ConvNeXt](https://github.com/LouisCroix/looped-convnext). The recognition baseline is pinned to `ea713e58f043c0b5ac30017171861e45ecc1a122`. See [architecture and provenance](docs/architecture.md).

## What is the contribution?

**B1 is the main contribution.** It assigns depthwise spatial operators explicitly while sharing the pointwise projections across recurrent executions. B2 adds state-dependent modulation, B3 combines modulation with B1, and B4 unties every block application as a control. B0 is the original upstream model.

The requested B1 `block` policy is the primary specified configuration. Upstream already has one depthwise kernel per distinct block, reused across repetitions. B1 `block` therefore has the same sharing pattern as B0. The **B1 `execution` versus B0 comparison** tests the additional specialization hypothesis. Both are included in the main study. No performance benefit has been established.

## Quick start on an NVIDIA L40S

The L40S profile checks the GPU model and native BF16 support, defaults to a per-GPU batch of 32, and keeps the effective batch at 4096 through gradient accumulation. The batch default is a starting point. Memory use depends on the model and available GPU memory. Use the same settings for every model in a comparison.

1. Clone the repository and enter it.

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

3. Download ImageNet-1K from Hugging Face. First sign in on the [dataset page](https://huggingface.co/datasets/ILSVRC/imagenet-1k) and accept its access terms. Then log in from your training machine.

```bash
python -m pip install -e ".[hf,data]"
hf auth login
python -m ssr.prepare_hf --root /data/imagenet
python -m ssr.check_data --kind imagenet --root /data/imagenet --count-images
```

The downloader streams the training and validation splits into the folder layout used by all models. Allow substantial disk space for roughly 1.3 million images. Rerun the same command after an interruption to reuse completed files. See [dataset preparation](docs/datasets.md) for access, storage and recovery details.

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

The main group includes B0, B1 block, B1 execution, B2, B3 block, B3 execution and B4. Parameter and MAC controls intentionally vary architecture and record the achieved mismatch. Compare all variants within one protocol, scale and repetition schedule. The audit checks the recorded settings and, for pretrained runs, the source checkpoint hash.

```bash
python -m ssr.run --protocol finetune --data /data/imagenet --hardware-profile l40s --preset upstream --experiment main --baseline /checkpoints/baseline.pt --output outputs_finetune
python -m ssr.audit outputs_finetune --protocol finetune
python -m ssr.collect outputs_finetune --output reports_finetune
```

Use `--baseline '/checkpoints/seed{seed}/baseline.pt'` for seed-specific starting checkpoints. Shared and repetition policies can merge unequal kernels. Conversion rejects this by default. Use `--allow-lossy-init` only for a separately documented experiment. Kernel and matched controls may need different baseline checkpoints.

## FCMAE pretrained comparisons

The [paper](https://arxiv.org/html/2612.37755) fine-tunes ConvNeXt V2 FCMAE encoders on ImageNet-1K. Its Appendix B gives separate recipes for Atto, Nano and Tiny. Use the new `fcmae` protocol to initialize every model from the same encoder, with a fresh seeded classifier and the same training loop. The existing `finetune` protocol above is a separate supervised B0 warm-start experiment.

Download one encoder for the chosen scale. This command contacts the timm model host and may require network access. Review the model card and its terms first. Keep the file outside Git.

```bash
python -m ssr.fetch_fcmae --scale tiny --output /checkpoints/convnextv2_tiny_fcmae.pt
python -m ssr.run --protocol fcmae --fcmae-scale tiny --fcmae-repeats late --fcmae-weights /checkpoints/convnextv2_tiny_fcmae.pt --data /data/imagenet --hardware-profile l40s --experiment main --output outputs_fcmae_tiny_late --dry-run
python -m ssr.run --protocol fcmae --fcmae-scale tiny --fcmae-repeats late --fcmae-weights /checkpoints/convnextv2_tiny_fcmae.pt --data /data/imagenet --hardware-profile l40s --experiment main --output outputs_fcmae_tiny_late
python -m ssr.audit outputs_fcmae_tiny_late --protocol fcmae
python -m ssr.collect outputs_fcmae_tiny_late --output reports_fcmae_tiny_late
```

The defaults are three seeds and an effective batch of 1024. Add `--final` for five seeds. Use the same GPU count, per-GPU batch, precision and data directory for every variant. If memory is tight, use `--batch 16` or `--checkpoint-blocks` for the entire cohort. The launcher records the encoder SHA-256 and all resolved settings. FCMAE uses native kernel 7 and scale-specific block depths. Kernel and budget-matching ablations that change these are rejected.

Choose `--fcmae-scale atto|nano|tiny` and `--fcmae-repeats none|late|uniform`. These repeat schedules are `1,1,1,1`, `1,1,2,2` and `2,2,2,2`. To reproduce the paper's uniform setting, select `uniform` for the entire comparison. For a standard non-looped reference, run B0 with `none` in a separate output directory and identify the repetition difference in the report.

```bash
python -m ssr.run --protocol fcmae --fcmae-scale tiny --fcmae-repeats none --fcmae-weights /checkpoints/convnextv2_tiny_fcmae.pt --data /data/imagenet --hardware-profile l40s --experiment main_b0 --output outputs_fcmae_tiny_standard
```

| Scale | Epochs | Warmup | Peak LR at batch 1024 | Weight decay | Mixup / CutMix | DropPath |
|---|---:|---:|---:|---:|---|---:|
| Atto | 600 | 0 | 0.0008 | 0.3 | 0 / 0 | 0.1 |
| Nano | 600 | 0 | 0.0008 | 0.3 | 0.5 / 0.5 | 0.1 |
| Tiny | 300 | 40 | 0.0032 | 0.05 | 0.8 / 1.0 | 0.2 |

All use AdamW, layer decay 0.9, cosine scheduling and EMA 0.9999. Atto and Nano use label smoothing 0.2, Tiny 0.1. The collector reports EMA top-1 for FCMAE and raw top-1 for scratch. It selects the best validation epoch for each seed, so disclose that selection when reporting results. See [dataset and weight setup](docs/datasets.md) and [experiment design](docs/experiments.md).

Resume using the same protocol, scale, repeats and settings with `--resume`. The original encoder file is not needed for resume. Use a separate output root for each scale and repeat schedule.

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
```

ADE20K is an optional extension. The paper does not report ADE20K experiments. To compare encoders, give every run the same B0 checkpoint and use the same decoder, seed, data, image size, batch, learning rate and epoch budget. The command converts the encoder for each variant and seeds the decoder identically.

```bash
B0_CHECKPOINT=$(find outputs_fcmae_tiny_late/fcmae/main_b0/seed0 -name checkpoint_best.pt -print -quit)
test -f "$B0_CHECKPOINT" || { echo "B0 checkpoint not found"; exit 1; }
for variant in B0 B1 B2 B3 B4; do
  python -m ssr.segmentation --checkpoint "$B0_CHECKPOINT" --ema --variant "$variant" --policy execution --data /data/ADEChallengeData2016 --output "outputs/ade_$variant" --device cuda --epochs 40 --seed 0
done
```

For a scratch-trained B0, omit `--ema` to follow the paper's raw-weight reporting convention. See [analysis methods](docs/analysis.md) and [experiment design](docs/experiments.md).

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
