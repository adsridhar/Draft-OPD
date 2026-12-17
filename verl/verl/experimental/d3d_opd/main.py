"""Cosmos entrypoint: validate the fully resolved recipe before creating workers."""

import importlib.metadata
import json
import math
import platform
from pathlib import Path
from types import SimpleNamespace

import hydra
from omegaconf import OmegaConf

from .data import canonical_prompt, file_hash, prompt_hash
from .loss import KLSettings
from .replay import validate_plain_nano
from .tokenizer import load_nano_tokenizer


def validate_run(config):
    resolved = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    cosmos = config.cosmos
    if cosmos.nodes not in (4, 6, 8) or config.trainer.n_gpus_per_node != 4:
        raise ValueError("pilot budget is 4, 6 or 8 nodes, four GPUs each")
    if not math.isfinite(cosmos.learning_rate) or not 0 < cosmos.learning_rate:
        raise ValueError("full Nano LR must be selected explicitly")
    KLSettings.from_model_config(config.actor_rollout_ref.model.override_config)
    if cosmos.blocks_per_prompt <= 0 or cosmos.prompt_batch_size <= 0 or cosmos.prompt_batch_size % (4 * cosmos.nodes):
        raise ValueError("positive block limit and a prompt batch divisible by training ranks are required")
    actor = config.actor_rollout_ref.actor
    if type(cosmos.max_draft_rounds) is not int or cosmos.max_draft_rounds <= 0:
        raise ValueError("max_draft_rounds must be a positive integer")
    if actor.ppo_micro_batch_size_per_gpu != 1:
        raise ValueError("packed Nano replay requires one prompt per training microbatch")
    rollout = config.actor_rollout_ref.rollout
    if rollout.agent.num_workers <= 0 or cosmos.prompt_batch_size % rollout.agent.num_workers:
        raise ValueError("prompt batch must divide evenly across positive rollout agent worker count")
    loss = config.distillation.distillation_loss
    if not loss.use_nano_kl or loss.use_policy_gradient or loss.use_task_rewards or loss.use_tv_loss:
        raise ValueError("Nano requires direct exact full-vocabulary KL without task rewards")
    if config.critic.enable or config.distillation.teacher_logprob_source != "composed_main":
        raise ValueError("Nano pilot requires a frozen composed Super and no critic")
    if (
        actor.strategy != "fsdp2"
        or actor.ppo_epochs != 1
        or config.trainer.update_accumulation_steps != 1
        or actor.ppo_mini_batch_size != cosmos.prompt_batch_size
        or rollout.n != 1
    ):
        raise ValueError("Nano pilot requires one synchronous FSDP2 update per complete prompt batch")
    if (
        rollout.checkpoint_engine.backend != "naive"
        or rollout.tensor_model_parallel_size != 1
        or rollout.data_parallel_size != 1
        or rollout.pipeline_model_parallel_size != 1
        or config.distillation.nnodes != 0
    ):
        raise ValueError("pilot uses colocated, full-tensor TP1 rollout; no external teacher pool")
    split = Path(cosmos.split_directory)
    report = json.loads((split / "report.json").read_text())
    trusted_data = cosmos.get("assume_validated_data", False)
    if trusted_data and not report.get("user_validated"):
        raise ValueError("trusted data mode requires the user-validated manifest format")
    if not trusted_data and not report.get("initialization"):
        raise ValueError("split audit must include all initialization stages, including LLaVA")
    hashes = []
    for name in ("train", "evaluation"):
        path = split / f"{name}.jsonl"
        if file_hash(path) != report["outputs"][path.name]:
            raise ValueError(f"{name} manifest does not match its provenance report")
        with path.open() as stream:
            values = []
            for line in stream:
                row = json.loads(line)
                prompt, reason = canonical_prompt(row, allow_media=cosmos.get("multimodal", False))
                if reason or prompt_hash(prompt) != row["prompt_hash"] or "source_row_id" not in row:
                    raise ValueError(f"invalid prompt/hash/provenance in {name}")
                values.append(row["prompt_hash"])
        if (not trusted_data and len(set(values)) != len(values)) or len(values) != report["counts"][name]:
            raise ValueError(f"duplicate prompts or incorrect count in {name}")
        hashes.append(set(values))
    if not trusted_data and hashes[0] & hashes[1]:
        raise ValueError("OPD training and evaluation prompts overlap")
    import sglang
    import torch
    import training
    from training.train.model_utils import load_draft_checkpoint
    from transformers import AutoTokenizer

    import verl

    # Validate vocabulary/template identity without loading model weights.
    target_tokenizer = AutoTokenizer.from_pretrained(cosmos.target_checkpoint, trust_remote_code=True)
    draft_tokenizer = load_nano_tokenizer(cosmos.nano_checkpoint)
    target_vocab, draft_vocab = target_tokenizer.get_vocab(), draft_tokenizer.get_vocab()
    if any(draft_vocab.get(token) != token_id for token, token_id in target_vocab.items()):
        raise ValueError("Super and Nano token IDs differ")
    if set(target_tokenizer.all_special_ids) != set(draft_tokenizer.all_special_ids):
        raise ValueError("Super and Nano special-token IDs differ")
    nano_config = json.loads((Path(cosmos.nano_checkpoint) / "config.json").read_text())
    validate_plain_nano(SimpleNamespace(**nano_config))
    if cosmos.get("multimodal", False):
        from training.train.teacher import validate_cosmos_teacher

        validate_cosmos_teacher(nano_config["cosmos3_source"], cosmos.target_checkpoint, draft_tokenizer)
    target_config = json.loads((Path(cosmos.target_checkpoint) / "config.json").read_text())
    target_vocab_size = target_config.get("text_config", target_config)["vocab_size"]
    if nano_config["vocab_size"] != target_vocab_size or not 0 <= nano_config["mask_token_id"] < target_vocab_size:
        raise ValueError("Nano/Super model vocabularies or mask token are incompatible")
    extra_ids = {draft_vocab[token] for token in draft_vocab.keys() - target_vocab.keys()}
    if extra_ids - {nano_config["mask_token_id"]}:
        raise ValueError("Nano has unsupported extra tokens")
    if target_tokenizer.chat_template != draft_tokenizer.chat_template:
        raise ValueError("Super/Nano chat templates differ; reconcile explicitly before launch")
    paths = {
        "verl": verl.__file__,
        "sglang": sglang.__file__,
        "training": training.__file__,
        "native_model_utils": load_draft_checkpoint.__code__.co_filename,
    }
    checkout = Path(__file__).resolve().parents[4]
    if not Path(paths["sglang"]).resolve().is_relative_to(checkout / "sglang-dflash" / "python"):
        raise ValueError("SGLang must import from this fork, not the separate D3D serving fork")
    if not Path(paths["verl"]).resolve().is_relative_to(checkout / "verl"):
        raise ValueError("verl must import from this checkout")
    versions = {}
    for package in ("torch", "transformers", "ray", "sglang", "sgl-kernel", "flash-attn", "flashinfer-python"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "config": resolved,
        "split_report_sha256": file_hash(split / "report.json"),
        "nano_config_sha256": file_hash(Path(cosmos.nano_checkpoint) / "config.json"),
        "package_paths": paths,
        "versions": versions,
        "sgl_kernel_source": json.loads(
            importlib.metadata.distribution("sgl-kernel").read_text("direct_url.json") or "null"
        ),
        "cuda": torch.version.cuda,
        "architecture": platform.machine(),
        "physical_gpus": 4 * cosmos.nodes,
        "batch_unit": "prompts; sampled complete B16 blocks scored with exact full-vocabulary KL",
        "policy_version": "upstream completed global_step; checkpoints only at round boundaries",
    }


@hydra.main(config_path="../../trainer/config", config_name="cosmos_nano", version_base=None)
def main(config):
    manifest = validate_run(config)
    output = Path(config.cosmos.run_directory)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "cosmos_manifest.json"
    if path.exists():
        old = json.loads(path.read_text())
        for key in ("split_report_sha256", "nano_config_sha256"):
            if old[key] != manifest[key]:
                raise ValueError(f"resume manifest identity mismatch: {key}")
        if old["config"] != manifest["config"]:
            raise ValueError("resolved run settings changed; use a new run directory to preserve the original manifest")
    else:
        path.write_text(json.dumps(manifest, indent=2) + "\n")
    from verl.trainer.main_ppo import run_ppo

    run_ppo(config)


if __name__ == "__main__":
    main()
