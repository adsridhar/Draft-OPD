# Nano multimodal OPD

This recipe trains a native denoising draft against a frozen autoregressive target.
It supports text, images and video, greedy B16 speculative serving, packed replay,
synchronous FSDP2 updates, draft weight synchronization and draft-only export.
The separate compatible D3D runtime, checkpoints and data must be supplied locally.

## Environment and launch

Set these variables to your own locations:

- `DRAFT_OPD_ROOT`: this repository inside the container.
- `D3D_ROOT`: the compatible native D3D checkout inside the container.
- `COSMOS_ENV`: a fresh ARM Python environment visible to all workers.
- `COSMOS_CONTAINER`: the container image available on all allocated nodes.
- `COSMOS_MOUNTS`: explicit container mounts for code, checkpoints and media.

Run `bash verl/examples/cosmos_nano/setup.sh` inside the selected ARM container.
It installs this checkout's serving and training packages into the fresh environment.
An optional `COSMOS_RUNTIME_SETUP` shell hook can configure local runtime libraries.

The Slurm launcher requires explicit account, partition and wall time. It supports
4, 6 or 8 nodes with four GPUs per node. It starts one Ray cluster and one driver
within the allocation. `COSMOS_CACHE_ROOT` optionally selects a per-node cache
location; launchers otherwise use node-local temporary storage.

For validation in an existing allocation, set `COSMOS_JOB_ID`, `COSMOS_ACCOUNT`
and the variables above, then invoke `in_allocation.sh` followed by the command.
`COSMOS_CONTAINER_IMAGE` can override `COSMOS_CONTAINER` for that helper.
Media mounts are never inferred from a historical filesystem layout.

## Data and checkpoints

Supply a compatible plain converted B16 draft checkpoint and frozen target.
Selector, prediction-injection and quantized draft variants are unsupported.
Token IDs, special tokens, vocabulary sizes and chat templates must match the
integration's compatibility checks. The runtime's existing checkpoint fields and
callable names are retained.

The split directory contains `train.jsonl`, `evaluation.jsonl` and `report.json`.
The data module prepares prompt-only splits with source-row provenance, hashes,
initialization-overlap exclusion and train/evaluation separation. For example:

```bash
python -m verl.experimental.d3d_opd.data \
  --source "$SOURCE_JSONL" \
  --initialization-prompts "$INITIALIZATION_PROMPTS" \
  --output "$SPLIT_DIRECTORY" \
  --train-size "$TRAIN_SIZE" --evaluation-size "$EVALUATION_SIZE" --seed 42
```

Repeat `--initialization-prompts` for every initialization stage. An optional
`--source-row-ids` file preserves original row IDs when reading a preselected subset.
The multimodal trial profile also accepts an existing user-validated manifest;
review its provenance and split assumptions before enabling trusted-data mode.

Records supply image and video paths. Container mounts must make those paths
available. The context filter leaves them unchanged by default. If a preprocessing
host uses another root, explicitly select a prefix to resolve beneath that root:

```bash
python -m verl.experimental.d3d_opd.filter_context \
  --config "$RESOLVED_CONFIG" --output "$FILTERED_SPLIT" \
  --media-root "$MEDIA_ROOT" --media-path-prefix "$MEDIA_PATH_PREFIX"
```

A matching absolute record path is joined beneath `MEDIA_ROOT` with its leading
slash removed. Other absolute paths, relative paths and URLs remain unchanged.
Overlength prompts are excluded with provenance rather than silently truncated.

## Training configuration

`cosmos_nano.yaml` requires explicit checkpoint, split, optimizer, batch and output
settings. `cosmos_nano_8node_trial.yaml` supplies an illustrative multimodal profile:
LR `1e-6`, constant schedule, 10 warmup steps, equal accepted/rejected KL weights,
rejected decay `0.9`, seed 42, 128 prompts per batch and up to 100 updates.
These are example settings to review for your allocation. The full profile requires
an explicit update count for your supplied training manifest.

After setting the variables above, a trial can be launched with:

```bash
sbatch --account="$SLURM_ACCOUNT" --partition="$SLURM_PARTITION" \
  --time="$WALL_TIME" --nodes=8 verl/examples/cosmos_nano/launch.slurm \
  --config-name cosmos_nano_8node_trial \
  cosmos.nano_checkpoint="$DRAFT_CHECKPOINT" \
  cosmos.target_checkpoint="$TARGET_CHECKPOINT" \
  cosmos.split_directory="$SPLIT_DIRECTORY" \
  cosmos.run_directory="$RUN_DIRECTORY"
```

Use Hydra's `--cfg job --resolve` to inspect the resolved recipe before launch.

## Loss and synchronization

The default `accepted_rejected` objective applies exact full-vocabulary forward KL
on accepted proposals and reverse KL on rejected proposals. Stream weights and
rejected-position decay are configurable. The frozen target is scored on the draft
branch. Batch-wide denominators preserve weighting across uneven ranks, empty
streams and gradient accumulation.

The optional `hard_ce_rkl` mode combines hard teacher cross entropy with reverse KL
contributions clipped per vocabulary entry before summation. Configure it through
`cosmos.loss_mode`, `cosmos.hard_ce_weight`, `cosmos.reverse_clip` and
`cosmos.post_rejection_weight`. This clipped penalty is not an exact KL divergence.

Training uses synchronous updates and versioned traces; serving receives draft
weights after updates. Target and vision weights remain frozen. Export trained
draft tensors with `verl.experimental.d3d_opd.export_nano` and a caller-supplied
template checkpoint.

## Validation

CPU contract tests live under `verl/tests/experimental/d3d_opd`; native replay tests
require the separate D3D package. The `validate_*_gpu.py` scripts cover native and
packed replay, multimodal conditioning, FSDP gradients and serving. Supply your own
checkpoints and allocation. No internal run results or artifact locations are
included in this recipe.
