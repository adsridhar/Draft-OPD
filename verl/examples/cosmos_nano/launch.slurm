#!/usr/bin/env bash
#SBATCH --job-name=cosmos-nano-opd
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --output=cosmos-nano-%j.out

# Supply the confirmed wall time to sbatch --time=...; this file never submits itself.
set -euo pipefail
: "${COSMOS_ENV:?Set a NEW isolated ARM environment path available inside every container}"
: "${COSMOS_MOUNTS:?Set the validated container mounts, including the media locations referenced by your manifests}"
: "${DRAFT_OPD_ROOT:?Set the absolute Draft-OPD checkout path inside the container}"
: "${D3D_ROOT:?Set the absolute sibling D3D checkout path inside the container}"
case "$SLURM_JOB_NUM_NODES" in
  4|6|8) ;;
  *) echo 'Allocate exactly four, six or eight nodes' >&2; exit 2 ;;
esac
[[ ${SLURM_GPUS_PER_NODE:-4} == 4 ]] || { echo 'Allocate four GPUs per node' >&2; exit 2; }
: "${COSMOS_CONTAINER:?Set the container image path available on all allocated nodes}"
mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
[[ ${#nodes[@]} == "$SLURM_JOB_NUM_NODES" ]]
head_node=${nodes[0]}
container_args=(--container-image="$COSMOS_CONTAINER" --container-name="cosmos-nano-$SLURM_JOB_ID"
                --container-remap-root --container-writable --container-mounts="$COSMOS_MOUNTS"
                --container-workdir="$DRAFT_OPD_ROOT" --no-container-mount-home)
export PATH="$COSMOS_ENV/bin:$PATH"
export PYTHONPATH="$D3D_ROOT:$DRAFT_OPD_ROOT/verl:$DRAFT_OPD_ROOT/sglang-dflash/python${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export RAY_TMPDIR="/tmp/cosmos-ray-$SLURM_JOB_ID"
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
# Cluster-specific FFmpeg libraries may be supplied by an existing node-local setup hook.
if [[ -n ${COSMOS_RUNTIME_SETUP:-} ]]; then
  [[ -f $COSMOS_RUNTIME_SETUP ]]
fi
run_on_node() {
  local node=$1
  shift
  srun --account="${SLURM_JOB_ACCOUNT:?Submit with your Slurm account}" \
    --overlap --nodes=1 --ntasks=1 --nodelist="$node" "${container_args[@]}" \
    bash --noprofile --norc -c '
      set -euo pipefail
      if [[ -n ${COSMOS_RUNTIME_SETUP:-} ]]; then source "$COSMOS_RUNTIME_SETUP"; fi
      export PATH="$COSMOS_ENV/bin:$PATH"
      cache="${COSMOS_CACHE_ROOT:-/tmp/cosmos-cache-$USER}/$SLURM_JOB_ID/$(hostname -s)"
      export XDG_CACHE_HOME="$cache/xdg"
      export HF_MODULES_CACHE="$cache/hf_modules" CUDA_CACHE_PATH="$cache/cuda"
      export FLASHINFER_WORKSPACE_BASE="$cache" TMPDIR="/tmp/cosmos-opd-$SLURM_JOB_ID"
      export TRITON_CACHE_DIR="$cache/triton"
      mkdir -p "$HF_MODULES_CACHE" "$CUDA_CACHE_PATH" "$TMPDIR"
      site="$COSMOS_ENV/lib/python3.12/site-packages"
      export LD_LIBRARY_PATH="$site/torch/lib:$(find "$site/nvidia" -type d -name lib -printf "%p:" 2>/dev/null)${LD_LIBRARY_PATH:-}"
      exec "$@"
    ' bash "$@"
}
read -r head_ip _ < <(run_on_node "$head_node" hostname -I)
port=$((10000 + (SLURM_JOB_ID % 100) * 500))
export RAY_ADDRESS="$head_ip:$port"
ray_steps=()
cleanup() {
  # Terminate only srun steps started by this launcher; Slurm owns their child cgroups.
  for pid in "${ray_steps[@]}"; do kill "$pid" 2>/dev/null || true; done
  wait || true
}
trap cleanup EXIT INT TERM
run_on_node "$head_node" ray start --head --node-ip-address="$head_ip" --port="$port" \
  --node-manager-port="$((port + 1))" --object-manager-port="$((port + 2))" \
  --dashboard-agent-listen-port="$((port + 4))" --dashboard-agent-grpc-port="$((port + 5))" \
  --metrics-export-port="$((port + 6))" --runtime-env-agent-port="$((port + 7))" \
  --ray-client-server-port="$((port + 3))" --min-worker-port="$((port + 100))" --max-worker-port="$((port + 299))" \
  --include-dashboard=false --num-gpus=4 --num-cpus="$SLURM_CPUS_PER_TASK" --block &
ray_steps+=("$!")
run_on_node "$head_node" python -c '
import os, socket, time
host, port = os.environ["RAY_ADDRESS"].rsplit(":", 1)
deadline = time.monotonic() + 90
while True:
    try:
        with socket.create_connection((host, int(port)), timeout=1):
            break
    except OSError:
        if time.monotonic() >= deadline:
            raise RuntimeError("Ray head did not start")
        time.sleep(1)
'
for node in "${nodes[@]:1}"; do
  run_on_node "$node" ray start --address="$RAY_ADDRESS" --num-gpus=4 \
    --num-cpus="$SLURM_CPUS_PER_TASK" --node-manager-port="$((port + 1))" \
    --object-manager-port="$((port + 2))" --min-worker-port="$((port + 100))" \
    --dashboard-agent-listen-port="$((port + 4))" --dashboard-agent-grpc-port="$((port + 5))" \
    --metrics-export-port="$((port + 6))" --runtime-env-agent-port="$((port + 7))" \
    --max-worker-port="$((port + 299))" --block &
  ray_steps+=("$!")
done
run_on_node "$head_node" python -c '
import os, time, ray
ray.init(address=os.environ["RAY_ADDRESS"])
expected = int(os.environ["SLURM_JOB_NUM_NODES"]) * 4
deadline = time.monotonic() + 180
while ray.cluster_resources().get("GPU", 0) != expected:
    if time.monotonic() >= deadline:
        raise RuntimeError(f"Ray did not register all {expected} allocated GPUs")
    time.sleep(2)
print(f"Ray ready: {expected} GPUs")
'
# Exactly one driver, attached to the allocation's existing Ray cluster.
run_on_node "$head_node" python -m verl.experimental.d3d_opd.main "$@" "cosmos.nodes=$SLURM_JOB_NUM_NODES"
