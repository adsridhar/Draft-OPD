#!/usr/bin/env bash
# Run inside the selected ARM container. Never allocates GPUs or submits jobs.
set -euo pipefail
: "${COSMOS_ENV:?Set a new, empty environment path; existing D3D environments are forbidden}"
: "${DRAFT_OPD_ROOT:?Set the absolute Draft-OPD checkout path inside the container}"
[[ $(uname -m) == aarch64 ]] || { echo 'Use the ARM container' >&2; exit 2; }
[[ ! -e $COSMOS_ENV ]] || { echo 'Environment path already exists; choose a fresh path' >&2; exit 2; }
if [[ -n ${COSMOS_RUNTIME_SETUP:-} ]]; then source "$COSMOS_RUNTIME_SETUP"; fi
# Container Torch 2.15 is ABI-incompatible with this fork's published kernel.
# Isolate Python packages as well as Torch/CUDA shared libraries.
python3 -m venv "$COSMOS_ENV"
export PATH="$COSMOS_ENV/bin:$PATH"
export XDG_CACHE_HOME="$COSMOS_ENV/cache/xdg"
export PIP_CACHE_DIR="$COSMOS_ENV/cache/pip"
export HF_MODULES_CACHE="$COSMOS_ENV/cache/hf_modules"
export CUDA_CACHE_PATH="$COSMOS_ENV/cache/cuda"
export FLASHINFER_WORKSPACE_BASE="$COSMOS_ENV/cache"
export TRITON_CACHE_DIR="$COSMOS_ENV/cache/triton"
mkdir -p "$PIP_CACHE_DIR" "$HF_MODULES_CACHE" "$CUDA_CACHE_PATH"
python -m pip install --index-url https://download.pytorch.org/whl/cu129 \
  torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1
site="$COSMOS_ENV/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="$site/torch/lib:$(find "$site/nvidia" -type d -name lib -printf '%p:')${LD_LIBRARY_PATH:-}"
# FlashInfer route: omit alternate attention kernels. Qwen-VL still imports decord
# when processing text-only inputs.
python - "$DRAFT_OPD_ROOT" "$COSMOS_ENV/cosmos-serving-requirements.txt" <<'PY'
import re
import sys
import tomllib
from pathlib import Path
root, output = map(Path, sys.argv[1:])
deps = tomllib.loads((root / "sglang-dflash/python/pyproject.toml").read_text())["project"]["dependencies"]
omit = {"torchcodec", "sgl-fa4", "quack-kernels", "nvidia-cutlass-dsl", "compressed-tensors", "sgl-kernel"}
selected = [dep for dep in deps if re.split(r"[<>=!~;\s\[]", dep, maxsplit=1)[0].replace("_", "-") not in omit]
selected += ["compressed-tensors==0.12.2", "scipy==1.15.3", "scikit-learn==1.7.2", "pyarrow==21.0.0", "cuda-pathfinder"]
output.write_text("\n".join(selected) + "\n")
PY
python -m pip install -e "$DRAFT_OPD_ROOT/verl" -r "$COSMOS_ENV/cosmos-serving-requirements.txt" \
  'peft>=0.17,<0.19' pytest pytest-asyncio cachetools 'qwen-vl-utils>=0.0.14,<0.1' av
# The default PyPI ARM wheel lacks SM103 kernels. Use the official CUDA 13 build
# of the same version; its metadata still says 0.3.21, so retain direct_url.json.
python -m pip install --no-deps \
  'https://github.com/sgl-project/whl/releases/download/v0.3.21/sgl_kernel-0.3.21%2Bcu130-cp312-abi3-manylinux2014_aarch64.whl'
python -m pip install --no-deps -e "$DRAFT_OPD_ROOT/sglang-dflash/python"
# The fork explicitly rejects Torch 2.9.1's default cuDNN 9.10 (Conv3d bug).
# Install after dependency resolution because Torch's wheel pins that older build.
python -m pip install --no-compile nvidia-cudnn-cu12==9.16.0.29
python -m pip freeze > "$COSMOS_ENV/cosmos-freeze.txt"
python - "$DRAFT_OPD_ROOT" "$COSMOS_ENV/cosmos-environment.json" <<'PY'
import importlib.metadata
import json
import platform
import sys
from pathlib import Path
import torch, sglang, sgl_kernel, verl
root = Path(sys.argv[1]).resolve()
assert platform.machine() == "aarch64"
assert torch.version.cuda == "12.9", "Use the fork's CUDA 12.9 PyTorch wheel"
assert Path(sglang.__file__).resolve().is_relative_to(root / "sglang-dflash/python")
assert Path(verl.__file__).resolve().is_relative_to(root / "verl")
packages = ["torch", "transformers", "ray", "sglang", "sgl-kernel", "flashinfer-python"]
report = {"python": sys.executable, "architecture": platform.machine(), "cuda": torch.version.cuda,
          "sglang_path": sglang.__file__, "verl_path": verl.__file__,
          "sgl_kernel_source": json.loads(importlib.metadata.distribution("sgl-kernel").read_text("direct_url.json")),
          "versions": {name: importlib.metadata.version(name) for name in packages}}
if torch.cuda.is_available():
    x = torch.randn(1, 5120, device="cuda", dtype=torch.bfloat16)
    y = sgl_kernel.rmsnorm(x, torch.ones_like(x[0]), 1e-6)
    assert torch.isfinite(y).all(), "SGLang kernel failed GPU execution"
    report["gpu_probe"] = {"device": torch.cuda.get_device_name(), "rmsnorm_finite": True}
Path(sys.argv[2]).write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
PY
