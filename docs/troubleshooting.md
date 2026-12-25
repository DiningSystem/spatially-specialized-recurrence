# Troubleshooting

## Checkpoint mismatch

Check ARR1, ARR2, MIDLOOP, kernel size, width, class count and SSR specification. A warm-start bundle is specific to its architecture. A resume also requires matching batch, schedule, seed and world size. Use a new output directory for a new run.

## Merged spatial kernels

Shared and repetition policies can merge different baseline kernels. Conversion refuses to discard that distinction by default. Train from scratch or explicitly enable `--allow-lossy-init` and record the resulting initialization.

## CUDA and distributed runs

Install matching torch and torchvision builds for the machine. Run `python -m ssr.gpu_smoke` before training. For DDP, use a working NCCL or Gloo installation and ensure the process count matches available devices. The CPU Gloo test can skip on Windows builds that cannot initialize Gloo.

## Data and memory

Check that ImageNet class folders agree across splits. Reduce per-process batch size and increase accumulation to preserve effective batch size. Activation checkpointing is available with `--checkpoint-blocks`. Record its use for systems comparisons. ImageNet and ADE20K files are never downloaded by these scripts.

## Output collection

The runner writes a plan before starting training. The collector reads completed `metrics.jsonl` files below each plan. Check epoch counts and seeds in `runs.csv` before using the generated tables.
