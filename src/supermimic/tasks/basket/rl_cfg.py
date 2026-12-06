"""RSL-RL PPO configuration for G1 + Dex3-1 V1 fruit basket grasp-and-lift."""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def g1_basket_v1_rl_cfg() -> RslRlOnPolicyRunnerCfg:
  """PPO hyperparameters for SuperMimic-Basket-V1 (supports single & multi-GPU)."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 0.8,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.005,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="g1_basket_v1",
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=10_000,
  )


def g1_basket_copilot_v1_rl_cfg() -> RslRlOnPolicyRunnerCfg:
  """PPO hyperparameters for SuperMimic-Basket-Copilot-V1 (residual copilot)."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 0.4,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.003,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=5.0e-4,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="g1_basket_copilot_v1",
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=5_000,
  )


def g1_basket_place_copilot_v1_rl_cfg() -> RslRlOnPolicyRunnerCfg:
  """PPO hyperparameters for SuperMimic-Basket-Place-Copilot-V1 (Skill 2)."""
  cfg = g1_basket_copilot_v1_rl_cfg()
  cfg.experiment_name = "g1_basket_place_copilot_v1"
  return cfg
