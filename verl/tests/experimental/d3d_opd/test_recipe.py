from pathlib import Path

import pytest
from d3d_opd.main import validate_run
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


def recipe(**changes):
    # Synthetic values only; these do not select or authorize production settings.
    values = dict(
        nano_checkpoint="/tmp/test-draft",
        target_checkpoint="/tmp/test-target",
        split_directory="/tmp/test-split",
        seed=42,
        learning_rate=1e-6,
        schedule="constant",
        warmup_steps=0,
        accepted_weight=1,
        rejected_weight=1,
        rejected_decay=0.9,
        blocks_per_prompt=2,
        prompt_batch_size=16,
        training_rounds=1,
        nodes=4,
        run_directory="/tmp/test-run",
        save_frequency=1,
        evaluation_frequency=1,
        rollout_memory_fraction=0.85,
    )
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[3] / "verl/trainer/config"), version_base=None
    ):
        return compose(config_name="cosmos_nano", overrides=[f"cosmos.{k}={v}" for k, v in (values | changes).items()])


def test_recipe_composes_without_upstream_training_defaults():
    config = recipe()
    OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    assert config.actor_rollout_ref.actor.strategy == "fsdp2"
    assert config.actor_rollout_ref.rollout.tensor_model_parallel_size == 1
    assert config.actor_rollout_ref.model.override_config.verl_composed_nano_student
    assert config.distillation.distillation_loss.use_nano_kl
    assert config.distillation.teacher_logprob_source == "composed_main"
    assert config.trainer.max_actor_ckpt_to_keep == 5
    assert not config.critic.enable
    assert not config.data.validation_shuffle


def test_total_node_budget_is_enforced():
    with pytest.raises(ValueError, match="4, 6 or 8"):
        validate_run(recipe(nodes=5))


@pytest.mark.parametrize("value", [0, -16])
def test_empty_or_negative_prompt_batch_fails_preflight(value):
    with pytest.raises(ValueError, match="positive block limit"):
        validate_run(recipe(prompt_batch_size=value))
