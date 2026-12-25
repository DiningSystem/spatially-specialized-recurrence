# Verification and hardware limitations

The [test report](test-report.md) lists the exact test cases and outcomes. Synthetic CPU tests cover FP32 equivalence, parameter identity, independent kernels, gradients, activation checkpointing, optimizer and EMA state, CPU bfloat16 autocast, FLOP counting, upstream evaluation, analysis, segmentation shapes and a synthetic upstream training/conversion/resume cycle.

The FP32 fixture used an Atto-width model, 64-pixel inputs and converted baseline weights. B0 through B4 each reported maximum absolute and relative output errors of zero. This is a fixture result, and numerical equivalence should be checked on the intended checkpoint and hardware.

Additional synthetic tests compare the mapped Atto encoder against timm, verify equivalent initial outputs for B0–B4, check layer-decay parameter groups, and exercise the FCMAE launcher and shared ADE20K decoder initialization. These tests use randomly initialized timm weights and small synthetic datasets. The timm Atto, Nano and Tiny FCMAE encoders were also downloaded and checked on CPU. For 64-pixel inputs, the maximum absolute encoder differences from timm were 2.87e-6, 2.03e-6 and 0 respectively. The initialized B1–B4 outputs matched B0 with maximum absolute error 0 for the tested late-repeat schedule. Use `python -m ssr.verify_fcmae` to repeat the checks. Full training remains unverified here.

The Windows PyTorch build could not initialize Gloo and the CPU DDP test was skipped. Run it on a Linux host with a working Gloo backend. The L40S profile and CUDA smoke commands are provided, but L40S execution, NCCL multi-GPU execution, GPU AMP, Slurm, full ImageNet training and full ADE20K training remain unverified in this environment.

GPU smoke commands require a CUDA-enabled PyTorch build.

```bash
python -m ssr.preflight --require-l40s
python -m ssr.gpu_smoke --require-l40s --model t --variant B1 --policy execution
python -m torch.distributed.run --standalone --nproc_per_node=2 -m ssr.gpu_smoke --require-l40s
```

## Hugging Face dataset preparation

The downloader has offline tests for class indexing, encoded image handling, restart behavior and access checks. The full gated ImageNet download requires an authorized Hugging Face account and has not been run in this environment.
