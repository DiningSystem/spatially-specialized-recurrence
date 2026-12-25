#!/usr/bin/env bash
#SBATCH --job-name=ssr
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --signal=B:TERM@120
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
: "${DATA_ROOT:?Set DATA_ROOT to ImageNet root}"
exec python -m ssr.run --data "$DATA_ROOT" --nproc "${NPROC:-4}" "$@"
