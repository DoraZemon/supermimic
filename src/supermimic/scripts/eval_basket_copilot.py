"""Headless ablation evaluation: Base Only (Delta a = 0) vs. Base + Copilot.

Examples:
  # 1. Inspect Base Only before training Copilot:
  uv run python src/supermimic/scripts/eval_basket_copilot.py \\
    --stage1-checkpoint-dir checkpoints/stage1_bimanual_teleop --num-envs 64

  # 2. Compare Base Only vs. trained Base + Copilot on identical seeds:
  uv run python src/supermimic/scripts/eval_basket_copilot.py \\
    --stage1-checkpoint-dir checkpoints/stage1_bimanual_teleop \\
    --copilot-checkpoint logs/rsl_rl/g1_basket_copilot_v1/<run>/model_2000.pt \\
    --num-envs 64
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import mjlab.tasks  # noqa: F401
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

import supermimic.tasks  # noqa: F401
from supermimic.tasks.basket.copilot import ResidualTeleopBodyAction
from supermimic.tasks.basket.copilot_env_cfg import g1_basket_copilot_v1_env_cfg

TASK_ID = "SuperMimic-Basket-Copilot-V1"


@dataclass
class EvalCopilotConfig:
  stage1_checkpoint_dir: str | None = None
  """Path to Stage 1 checkpoint directory containing ``actor.pt``."""
  copilot_checkpoint: str | None = None
  """Optional RSL-RL PPO checkpoint (``model_*.pt``). If omitted, runs Base Only."""
  num_envs: int = 32
  """Number of parallel evaluation environments."""
  human_noise_scale: float = 1.0
  """Scale factor for synthetic human teleop noise (0.0 = clean, 1.0 = default)."""
  seed: int = 42
  device: str | None = None


def _run_rollout(
  stage1_checkpoint_dir: str | None,
  copilot_enabled: bool,
  copilot_checkpoint: str | None,
  num_envs: int,
  human_noise_scale: float,
  seed: int,
  device: str,
) -> dict[str, float]:
  torch.manual_seed(seed)
  env_cfg = g1_basket_copilot_v1_env_cfg(
    play=False,
    stage1_checkpoint_dir=stage1_checkpoint_dir,
    copilot_enabled=copilot_enabled,
    human_noise_scale=human_noise_scale,
  )
  env_cfg.scene.num_envs = num_envs
  env_cfg.observations["actor"].enable_corruption = False

  rl_cfg = load_rl_cfg(TASK_ID)
  raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  vec_env = RslRlVecEnvWrapper(raw_env, clip_actions=rl_cfg.clip_actions)

  policy_fn: Callable[[object], torch.Tensor]
  if copilot_enabled and copilot_checkpoint is not None:
    runner_cls = load_runner_cls(TASK_ID) or MjlabOnPolicyRunner
    runner = runner_cls(vec_env, asdict(rl_cfg), device=device)
    runner.load(
      str(Path(copilot_checkpoint).expanduser()),
      load_cfg={"actor": True},
      strict=True,
      map_location=device,
    )
    policy_fn = runner.get_inference_policy(device=device)
  else:

    def policy_fn(_obs: object) -> torch.Tensor:
      return torch.zeros(num_envs, 29, device=device)

  obs, _ = vec_env.reset()
  max_steps = raw_env.max_episode_length

  action_term = raw_env.action_manager.get_term("body_residual")
  assert isinstance(action_term, ResidualTeleopBodyAction)

  # Track per-env episode statistics across one full horizon
  done_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
  fell_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
  min_dist = torch.full((num_envs,), float("inf"), device=device)
  max_lift = torch.zeros(num_envs, device=device)
  lift_succ = torch.zeros(num_envs, dtype=torch.bool, device=device)
  contact_steps = torch.zeros(num_envs, device=device)
  res_norm_sum = torch.zeros(num_envs, device=device)
  step_counts = torch.zeros(num_envs, device=device)

  palm_id = raw_env.scene["robot"].site_names.index("right_palm_grasp")
  handle_id = raw_env.scene["basket"].site_names.index("basket_handle_center")
  sensor = raw_env.scene.sensors["robot_table_a_contact"]

  with torch.no_grad():
    for _ in range(max_steps):
      actions = policy_fn(obs)
      obs, _rew, dones, _extras = vec_env.step(actions)

      active = ~done_mask
      if not active.any():
        break

      palm_pos = raw_env.scene["robot"].data.site_pos_w[:, palm_id]
      handle_pos = raw_env.scene["basket"].data.site_pos_w[:, handle_id]
      dist = torch.norm(handle_pos - palm_pos, dim=-1)
      lift_h = torch.clamp(
        raw_env.scene["basket"].data.root_link_pos_w[:, 2] - 0.74, min=0.0
      )
      succ = (lift_h >= 0.08) & (dist < 0.08)
      in_contact = (sensor.data.found > 0).any(dim=-1).float()
      r_norm = torch.norm(action_term.residual_action, dim=-1)

      min_dist = torch.where(active, torch.minimum(min_dist, dist), min_dist)
      max_lift = torch.where(active, torch.maximum(max_lift, lift_h), max_lift)
      lift_succ = lift_succ | (active & succ)
      contact_steps = contact_steps + active.float() * in_contact
      res_norm_sum = res_norm_sum + active.float() * r_norm
      step_counts = step_counts + active.float()

      # Record non-timeout falls
      fell_now = active & raw_env.termination_manager.get_term("fell_over")
      fell_mask = fell_mask | fell_now
      done_mask = done_mask | dones.bool()

  vec_env.close()
  safe_steps = step_counts.clamp(min=1.0)
  return {
    "lift_success_rate": float(lift_succ.float().mean().item()),
    "mean_max_lift_m": float(max_lift.mean().item()),
    "mean_min_palm_dist_m": float(min_dist.mean().item()),
    "table_contact_rate": float((contact_steps / safe_steps).mean().item()),
    "mean_residual_norm": float((res_norm_sum / safe_steps).mean().item()),
    "fell_over_rate": float(fell_mask.float().mean().item()),
  }


def main() -> None:
  cfg = tyro.cli(EvalCopilotConfig)
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  results: list[tuple[str, dict[str, float]]] = []
  print(f"[INFO] Evaluating Base Only (Delta a = 0) on {cfg.num_envs} envs ({device})...")
  base_stats = _run_rollout(
    stage1_checkpoint_dir=cfg.stage1_checkpoint_dir,
    copilot_enabled=False,
    copilot_checkpoint=None,
    num_envs=cfg.num_envs,
    human_noise_scale=cfg.human_noise_scale,
    seed=cfg.seed,
    device=device,
  )
  results.append(("Base Only (Delta a = 0)", base_stats))

  if cfg.copilot_checkpoint is not None:
    print(
      f"[INFO] Evaluating Base + Copilot ({cfg.copilot_checkpoint}) on {cfg.num_envs} envs..."
    )
    cop_stats = _run_rollout(
      stage1_checkpoint_dir=cfg.stage1_checkpoint_dir,
      copilot_enabled=True,
      copilot_checkpoint=cfg.copilot_checkpoint,
      num_envs=cfg.num_envs,
      human_noise_scale=cfg.human_noise_scale,
      seed=cfg.seed,
      device=device,
    )
    results.append(("Base + Copilot", cop_stats))

  header = (
    f"{'Mode':<26} | {'LiftSucc':>8} | {'MaxLift(m)':>10} | "
    f"{'MinDist(m)':>10} | {'TableCnt':>8} | {'ResNorm':>8} | {'FellRate':>8}"
  )
  print("\n" + header)
  print("-" * len(header))
  for label, s in results:
    print(
      f"{label:<26} | {s['lift_success_rate']:>8.3f} | {s['mean_max_lift_m']:>10.4f} | "
      f"{s['mean_min_palm_dist_m']:>10.4f} | {s['table_contact_rate']:>8.3f} | "
      f"{s['mean_residual_norm']:>8.4f} | {s['fell_over_rate']:>8.3f}"
    )


if __name__ == "__main__":
  main()
