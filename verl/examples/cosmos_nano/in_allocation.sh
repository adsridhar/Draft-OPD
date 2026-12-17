#!/usr/bin/env bash
# Execute a validation/setup command inside an existing allocation. Never submits a job.
set -euo pipefail
: "${COSMOS_JOB_ID:?Set the existing allocation ID}"
[[ $COSMOS_JOB_ID =~ ^[0-9]+$ ]] || { echo 'Expected a numeric allocation ID' >&2; exit 2; }
[[ $# -gt 0 ]] || { echo 'Supply a command to execute' >&2; exit 2; }
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)
export DRAFT_OPD_ROOT=$root
export D3D_ROOT=$(readlink -f "${D3D_ROOT:-$(dirname "$root")/D3D}")
image=${COSMOS_CONTAINER_IMAGE:-${COSMOS_CONTAINER:-}}
: "${image:?Set COSMOS_CONTAINER_IMAGE or COSMOS_CONTAINER to your container image path}"
: "${COSMOS_MOUNTS:?Set the container mounts, including your model and media locations}"
export COSMOS_ENV=${COSMOS_ENV:-$root/.venv-cosmos-opd}
export PYTHONPATH="$root/verl:$root/sglang-dflash/python:$D3D_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
cache="${COSMOS_CACHE_ROOT:-/tmp/cosmos-cache-$USER}/$COSMOS_JOB_ID/$(hostname -s)"
export XDG_CACHE_HOME="$cache/xdg"
export HF_MODULES_CACHE="$cache/hf_modules"
export CUDA_CACHE_PATH="$cache/cuda"
export FLASHINFER_WORKSPACE_BASE="$cache"
export TRITON_CACHE_DIR="$cache/triton"
export TMPDIR="/tmp/cosmos-opd-$COSMOS_JOB_ID"
mkdir -p "$HF_MODULES_CACHE" "$CUDA_CACHE_PATH" "$TMPDIR"
mounts=$COSMOS_MOUNTS
exec srun --account="${COSMOS_ACCOUNT:?Set the Slurm account for this allocation}" --jobid="$COSMOS_JOB_ID" \
  --overlap --nodes=1 --ntasks=1 --cpus-per-task="${COSMOS_VALIDATION_CPUS:-16}" --kill-on-bad-exit=1 \
  --container-image="$image" --container-name="cosmos-opd-$COSMOS_JOB_ID" \
  --container-remap-root --container-writable \
  --container-mounts="$mounts" \
  --container-workdir="$root" bash --noprofile --norc -c '
    set -euo pipefail
    if [[ -n ${COSMOS_RUNTIME_SETUP:-} ]]; then source "$COSMOS_RUNTIME_SETUP"; fi
    export PATH="$COSMOS_ENV/bin:$PATH"
    # The container exports its own Torch libraries ahead of wheel RUNPATHs.
    # Keep the isolated CUDA 12.9 wheel and its libraries together.
    site="$COSMOS_ENV/lib/python3.12/site-packages"
    export LD_LIBRARY_PATH="$site/torch/lib:$(find "$site/nvidia" -type d -name lib -printf "%p:" 2>/dev/null)${LD_LIBRARY_PATH:-}"
    exec "$@"
  ' bash "$@"
