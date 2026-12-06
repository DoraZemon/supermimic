"""Headless ablation evaluation for Skill 2: Base Only vs. Base + Place Copilot."""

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
from supermimic.tasks.basket.mdp import TABLE_B_CENTER_XY, TABLE_B_TOP_Z
from supermimic.tasks.basket.place_copilot import ResidualTeleopPlaceBodyAction
from supermimic.tasks.basket.place_copilot_env_cfg import (
  g1_basket_place_copilot_v1_env_cfg,
)

TASK_ID = "SuperMimic-Basket-Place-Copilot-V1"


@dataclass
class EvalPlaceCopilotConfig:
  stage1_checkpoint_dir: str | None = None
  """Path to Stage 1 checkpoint directory containing ``actor.pt``."""
  copilot_checkpoint: str | None = None
  """Optional RSL-RL PPO checkpoint (``model_*.pt``). If omitted, runs Base Only."""
  num_envs: int = 32
  human_noise_scale: float = 1.0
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
  env_cfg = g1_basket_place_copilot_v1_env_cfg(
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
  assert isinstance(action_term, ResidualTeleopPlaceBodyAction)

  done_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
  fell_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
  min_xy_err = torch.full((num_envs,), float("inf"), device=device)
  place_succ = torch.zeros(num_envs, dtype=torch.bool, device=device)
  retreat_succ = torch.zeros(num_envs, dtype=torch.bool, device=device)
  contact_steps = torch.zeros(num_envs, device=device)
  res_norm_sum = torch.zeros(num_envs, device=device)
  step_counts = torch.zeros(num_envs, device=device)

  palm_id = raw_env.scene["robot"].site_names.index("right_palm_grasp")
  sensor = raw_env.scene.sensors["robot_table_b_contact"]
  target_xy = torch.tensor(TABLE_B_CENTER_XY, device=device, dtype=torch.float32)

  with torch.no_grad():
    for _ in range(max_steps):
      actions = policy_fn(obs)
      obs, _rew, dones, _extras = vec_env.step(actions)

      active = ~done_mask
      if not active.any():
        break

      basket = raw_env.scene["basket"]
      b_pos = basket.data.root_link_pos_w
      b_quat = basket.data.root_link_quat_w
      xy_err = torch.norm(b_pos[:, :2] - target_xy.unsqueeze(0), dim=-1)
      dz = b_pos[:, 2] - TABLE_B_TOP_Z

      z_local = torch.zeros_like(b_pos)
      z_local[:, 2] = 1.0
      from mjlab.utils.lab_api.math import quat_apply

      upright = quat_apply(b_quat, z_local)[:, 2]
      placed_now = (
        action_term.released
        & (xy_err < 0.08)
        & (dz >= -0.015)
        & (dz <= 0.03)
        & (upright > 0.94)
      )

      palm_pos = raw_env.scene["robot"].data.site_pos_w[:, palm_id]
      horiz_withdraw = torch.sum(
        (palm_pos - action_term.release_palm_pos_w) * action_term.retreat_dir_w, dim=-1
      )
      retreat_now = placed_now & (horiz_withdraw >= 0.08)

      in_contact = (sensor.data.found > 0).any(dim=-1).float()
      r_norm = torch.norm(action_term.residual_action, dim=-1)

      min_xy_err = torch.where(active, torch.minimum(min_xy_err, xy_err), min_xy_err)
      place_succ = place_succ | (active & placed_now)
      retreat_succ = retreat_succ | (active & retreat_now)
      contact_steps = contact_steps + active.float() * in_contact
      res_norm_sum = res_norm_sum + active.float() * r_norm
      step_counts = step_counts + active.float()

      fell_now = active & raw_env.termination_manager.get_term("fell_over")
      fell_mask = fell_mask | fell_now
      done_mask = done_mask | dones.bool()

  vec_env.close()
  safe_steps = step_counts.clamp(min=1.0)
  return {
    "place_success_rate": float(place_succ.float().mean().item()),
    "retreat_success_rate": float(retreat_succ.float().mean().item()),
    "mean_min_xy_err_m": float(min_xy_err.mean().item()),
    "table_b_contact_rate": float((contact_steps / safe_steps).mean().item()),
    "mean_residual_norm": float((res_norm_sum / safe_steps).mean().item()),
    "fell_over_rate": float(fell_mask.float().mean().item()),
  }


def main() -> None:
  cfg = tyro.cli(EvalPlaceCopilotConfig)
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
      f"[INFO] Evaluating Base + Place Copilot ({cfg.copilot_checkpoint}) "
      f"on {cfg.num_envs} envs ({device})..."
    )
    copilot_stats = _run_rollout(
      stage1_checkpoint_dir=cfg.stage1_checkpoint_dir,
      copilot_enabled=True,
      copilot_checkpoint=cfg.copilot_checkpoint,
      num_envs=cfg.num_envs,
      human_noise_scale=cfg.human_noise_scale,
      seed=cfg.seed,
      device=device,
    )
    results.append(("Base + Place Copilot", copilot_stats))

  print()
  header = (
    f"{'Mode':26s} | {'PlaceSuc':>8s} | {'RetrSuc':>7s} | {'MinXY(m)':>8s} | "
    f"{'TblBCnt':>8s} | {'ResNorm':>8s} | {'FellRate':>8s}"
  )
  print(header)
  print("-" * len(header))
  for label, s in results:
    print(
      f"{label:26s} | {s['place_success_rate']:8.3f} | "
      f"{s['retreat_success_rate']:7.3f} | {s['mean_min_xy_err_m']:8.4f} | "
      f"{s['table_b_contact_rate']:8.3f} | {s['mean_residual_norm']:8.4f} | "
      f"{s['fell_over_rate']:8.3f}"
    )


if __name__ == "__main__":
  main()
