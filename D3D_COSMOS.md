# Native denoising draft OPD integration

The implementation combines upstream Draft-OPD orchestration with a separately
installed native D3D denoising runtime. It retains multimodal speculative serving,
frozen-target branch scoring, draft-only FSDP2 updates and checkpoint export.

Start with the [setup and training recipe](verl/examples/cosmos_nano/README.md).
Model checkpoints, processor assets, data manifests, container images, media mounts
and output directories are supplied by the caller. No internal experiment paths,
checkpoint identifiers, dataset identities or run records are included here.

The integration lives under `verl/verl/experimental/d3d_opd`. The serving worker
and draft weight-update logic live under `sglang-dflash/python/sglang/srt/speculative`.
The external runtime must provide compatible native model loading, clean-prefix
cache construction, packed denoising and target scoring functions. Its checkout
location is selected through `D3D_ROOT`.

The default objective is full-vocabulary forward KL on accepted positions and
reverse KL on rejected positions, with configurable stream weights and decay.
The optional `hard_ce_rkl` objective uses hard teacher cross entropy and clipped
reverse contributions. Both preserve batch-wide normalization across ranks and
microbatches. No FReDraft objective is enabled.

Training and evaluation manifests retain prompt hashes and source-row provenance.
The context filter excludes overlength prompts instead of truncating them. Media
paths are read from records; optional directory-prefix remapping is explicit.

CPU contracts and optional native-runtime tests are under
`verl/tests/experimental/d3d_opd`. GPU validation scripts accompany the recipe.
Run validation with your own compatible checkpoints, environment and allocation.
