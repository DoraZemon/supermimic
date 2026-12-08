"""End-to-end (Skill 1 -> Transit -> Skill 2) evaluation & video script for MorphMimic v0.1."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mediapy as media
import mjlab.tasks  # noqa: F401
import numpy as np
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply
from mjlab.viewer import ViewerConfig

import supermimic.tasks  # noqa: F401
from supermimic.scripts.eval_basket_e2e_copilot import _load_rsl_rl_actor
from supermimic.tasks.basket.e2e_morphmimic_copilot import (
  ResidualMorphMimicE2EBodyAction,
  g1_basket_morphmimic_e2e_copilot_v1_env_cfg,
)
from supermimic.tasks.basket.mdp import TABLE_A_TOP_Z, TABLE_B_CENTER_XY, TABLE_B_TOP_Z


@dataclass
class EvalMorphMimicE2EConfig:
  morphmimic_pt_path: str = "checkpoints/morphmimic_v01/morphmimic_g1_motion.pt"
  skill1_checkpoint: str | None = None
  skill2_checkpoint: str | None = None
  num_envs: int = 32
  human_noise_scale: float = 1.0
  episode_length_s: float = 30.0
  seed: int = 42
  device: str = "cuda:0"
  skill1_alpha_upper: float = 0.60
  handoff_min_lift_m: float = 0.045
  speed_scale_min: float = 1.0
  speed_scale_max: float = 1.0
  transit_upper_scale: float = 0.50
  skip_base_only: bool = False

  record_video: bool = False
  video_dir: str = "videos/morphmimic_e2e"
  video_prefix: str = "morphmimic_e2e"
  video_fps: int = 25
  video_camera_mode: str = "overview"


@torch.no_grad()
def _run_rollout(
  cfg: EvalMorphMimicE2EConfig,
  *,
  copilot_enabled: bool,
  video_path: Path | None = None,
) -> dict[str, float]:
  torch.manual_seed(cfg.seed)
  env_cfg = g1_basket_morphmimic_e2e_copilot_v1_env_cfg(
    morphmimic_pt_path=cfg.morphmimic_pt_path,
    copilot_enabled=copilot_enabled,
    human_noise_scale=cfg.human_noise_scale,
    episode_length_s=cfg.episode_length_s,
    handoff_min_lift_m=cfg.handoff_min_lift_m,
    transit_upper_scale=cfg.transit_upper_scale,
    skill1_alpha_upper=cfg.skill1_alpha_upper,
    speed_scale_range=(cfg.speed_scale_min, cfg.speed_scale_max),
  )
  env_cfg.scene.num_envs = cfg.num_envs

  if video_path is not None:
    env_cfg.viewer.width = 960
    env_cfg.viewer.height = 540
    if cfg.video_camera_mode == "overview":
      env_cfg.viewer.origin_type = ViewerConfig.OriginType.WORLD
      env_cfg.viewer.lookat = (0.95, 0.05, 0.85)
      env_cfg.viewer.distance = 3.2
      env_cfg.viewer.elevation = -24.0
      env_cfg.viewer.azimuth = 110.0
    else:
      env_cfg.viewer.origin_type = ViewerConfig.OriginType.ASSET_BODY
      env_cfg.viewer.entity_name = "robot"
      env_cfg.viewer.body_name = "torso_link"
      env_cfg.viewer.distance = 2.6
      env_cfg.viewer.elevation = -20.0
      env_cfg.viewer.azimuth = 130.0

  render_mode = "rgb_array" if video_path is not None else None
  env = ManagerBasedRlEnv(cfg=env_cfg, device=cfg.device, render_mode=render_mode)
  obs_dict, _ = env.reset(seed=cfg.seed)
  obs_s1 = obs_dict["skill1_actor"]
  obs_s2 = obs_dict["skill2_actor"]
  assert isinstance(obs_s1, torch.Tensor) and isinstance(obs_s2, torch.Tensor)

  if copilot_enabled and cfg.skill1_checkpoint and cfg.skill2_checkpoint:
    policy_s1 = _load_rsl_rl_actor(
      cfg.skill1_checkpoint, obs_dim=obs_s1.shape[-1], action_dim=29, device=cfg.device
    )
    policy_s2 = _load_rsl_rl_actor(
      cfg.skill2_checkpoint, obs_dim=obs_s2.shape[-1], action_dim=29, device=cfg.device
    )
  else:
    policy_s1 = lambda x: torch.zeros(x.shape[0], 29, device=cfg.device)  # noqa: E731
    policy_s2 = lambda x: torch.zeros(x.shape[0], 29, device=cfg.device)  # noqa: E731

  action_term = env.action_manager.get_term("body_residual")
  assert isinstance(action_term, ResidualMorphMimicE2EBodyAction)

  n = cfg.num_envs
  dev = cfg.device
  done_mask = torch.zeros(n, dtype=torch.bool, device=dev)
  fell_mask = torch.zeros(n, dtype=torch.bool, device=dev)
  drop_mask = torch.zeros(n, dtype=torch.bool, device=dev)
  lift_succ = torch.zeros(n, dtype=torch.bool, device=dev)
  handoff_succ = torch.zeros(n, dtype=torch.bool, device=dev)
  enter_s2_succ = torch.zeros(n, dtype=torch.bool, device=dev)
  place_succ = torch.zeros(n, dtype=torch.bool, device=dev)
  retreat_succ = torch.zeros(n, dtype=torch.bool, device=dev)
  min_xy = torch.full((n,), float("inf"), device=dev)
  tbl_a_cnt = torch.zeros(n, device=dev)
  tbl_b_cnt = torch.zeros(n, device=dev)
  res_norm_sum = torch.zeros(n, device=dev)
  act_jerk_sum = torch.zeros(n, device=dev)
  jnt_vel_sum = torch.zeros(n, device=dev)
  prev_total_act: torch.Tensor | None = None
  step_counts = torch.zeros(n, device=dev)

  palm_id = env.scene["robot"].site_names.index("right_palm_grasp")
  handle_id = env.scene["basket"].site_names.index("basket_handle_center")
  sensor_a = env.scene.sensors["robot_table_a_contact"]
  sensor_b = env.scene.sensors["robot_table_b_contact"]
  target_xy = torch.tensor(TABLE_B_CENTER_XY, device=dev, dtype=torch.float32)

  frames: list[np.ndarray] = []
  stride = max(1, round(50 / max(cfg.video_fps, 1)))

  for step_idx in range(env.max_episode_length):
    is_post = action_term.is_post_handoff
    actions = torch.where(is_post.unsqueeze(-1), policy_s2(obs_s2), policy_s1(obs_s1))
    obs_dict, _rew, term, trunc, _extras = env.step(actions)
    obs_s1 = obs_dict["skill1_actor"]
    obs_s2 = obs_dict["skill2_actor"]
    dones = term | trunc

    active = ~done_mask
    if not active.any():
      break

    if video_path is not None and bool(active[0].item()) and (step_idx % stride == 0):
      fr = env.render()
      if fr is not None:
        frames.append(fr)

    palm_pos = env.scene["robot"].data.site_pos_w[:, palm_id]
    handle_pos = env.scene["basket"].data.site_pos_w[:, handle_id]
    b_pos = env.scene["basket"].data.root_link_pos_w
    b_quat = env.scene["basket"].data.root_link_quat_w

    dist_h = torch.norm(handle_pos - palm_pos, dim=-1)
    lift_h_a = torch.clamp(b_pos[:, 2] - TABLE_A_TOP_Z, min=0.0)
    lift_succ = lift_succ | (active & (lift_h_a >= 0.08) & (dist_h < 0.08))
    handoff_succ = handoff_succ | (active & action_term.is_post_handoff)
    enter_s2_succ = enter_s2_succ | (active & action_term.is_skill2)

    xy_err = torch.norm(b_pos[:, :2] - target_xy.unsqueeze(0), dim=-1)
    dz_b = b_pos[:, 2] - TABLE_B_TOP_Z
    z_local = torch.zeros_like(b_pos)
    z_local[:, 2] = 1.0
    upright = quat_apply(b_quat, z_local)[:, 2]
    placed_now = action_term.released & (xy_err < 0.15) & (dz_b.abs() < 0.06) & (upright > 0.85)
    retreat_horiz = torch.norm((palm_pos - action_term.release_palm_pos_w)[:, :2], dim=-1)
    retreated_now = placed_now & (retreat_horiz >= 0.10)

    min_xy = torch.where(active & action_term.is_skill2, torch.minimum(min_xy, xy_err), min_xy)
    place_succ = place_succ | (active & placed_now)
    retreat_succ = retreat_succ | (active & retreated_now)
    tbl_a_cnt = tbl_a_cnt + active.float() * (sensor_a.data.found > 0).any(dim=-1).float()
    tbl_b_cnt = tbl_b_cnt + active.float() * (sensor_b.data.found > 0).any(dim=-1).float()
    res_norm_sum = res_norm_sum + active.float() * torch.norm(action_term.residual_action, dim=-1)
    tot_act = action_term.total_action
    if prev_total_act is not None:
      act_jerk_sum = act_jerk_sum + active.float() * torch.norm(tot_act - prev_total_act, dim=-1)
    prev_total_act = tot_act.clone()
    body_qd = env.scene["robot"].data.joint_vel[:, action_term._body_joint_ids]
    jnt_vel_sum = jnt_vel_sum + active.float() * torch.norm(body_qd, dim=-1)
    step_counts = step_counts + active.float()
    fell_mask = fell_mask | (active & env.termination_manager.get_term("fell_over"))
    drop_mask = drop_mask | (active & env.termination_manager.get_term("basket_dropped"))
    done_mask = done_mask | dones

  if video_path is not None and frames:
    video_path.parent.mkdir(parents=True, exist_ok=True)
    media.write_video(str(video_path), frames, fps=cfg.video_fps)
    print(f"[INFO] Saved MorphMimic E2E video ({len(frames)} frames): {video_path}")

  env.close()
  safe = step_counts.clamp(min=1.0)
  valid_xy = torch.isfinite(min_xy)
  return {
    "lift": float(lift_succ.float().mean().item()),
    "ho": float(handoff_succ.float().mean().item()),
    "s2": float(enter_s2_succ.float().mean().item()),
    "place": float(place_succ.float().mean().item()),
    "retr": float(retreat_succ.float().mean().item()),
    "xy": float(min_xy[valid_xy].mean().item()) if valid_xy.any() else float("nan"),
    "ta": float((tbl_a_cnt / safe).mean().item()),
    "tb": float((tbl_b_cnt / safe).mean().item()),
    "fell": float(fell_mask.float().mean().item()),
    "drop": float(drop_mask.float().mean().item()),
    "res_norm": float((res_norm_sum / safe).mean().item()),
    "act_jerk": float((act_jerk_sum / safe).mean().item()),
    "jnt_vel": float((jnt_vel_sum / safe).mean().item()),
  }


def main(cfg: EvalMorphMimicE2EConfig) -> None:
  header = (
    f"{'Mode':<26} | {'LiftSuc':>7} | {'Handoff':>7} | {'EnterS2':>7} | "
    f"{'PlaceSuc':>8} | {'RetrSuc':>7} | {'MinXY(m)':>8} | {'TblACnt':>7} | "
    f"{'TblBCnt':>7} | {'Fell':>5} | {'Drop':>5} | {'ResNorm':>7} | {'ActJerk':>7} | {'JntVel':>6}"
  )
  print(
    f"\n=== MorphMimic v0.1 E2E Evaluation (num_envs={cfg.num_envs}, noise={cfg.human_noise_scale}, "
    f"speed=[{cfg.speed_scale_min:.2f},{cfg.speed_scale_max:.2f}], seed={cfg.seed}) ==="
  )
  print(header)
  print("-" * len(header))

  runs: list[tuple[str, bool, str]] = []
  if not cfg.skip_base_only:
    runs.append(("MorphMimic Base Only", False, "base_only"))
  if cfg.skill1_checkpoint and cfg.skill2_checkpoint:
    runs.append(("MorphMimic + E2E Copilot", True, "copilot"))

  for label, enabled, slug in runs:
    vpath = (
      Path(cfg.video_dir) / f"{cfg.video_prefix}_{slug}_s{cfg.seed}.mp4"
      if cfg.record_video
      else None
    )
    r = _run_rollout(cfg, copilot_enabled=enabled, video_path=vpath)
    xy_s = f"{r['xy']:8.4f}" if r["xy"] == r["xy"] else "     nan"
    print(
      f"{label:<26} | {r['lift']*100:6.1f}% | {r['ho']*100:6.1f}% | "
      f"{r['s2']*100:6.1f}% | {r['place']*100:7.1f}% | {r['retr']*100:6.1f}% | "
      f"{xy_s} | {r['ta']*100:6.2f}% | {r['tb']*100:6.2f}% | "
      f"{r['fell']*100:4.1f}% | {r['drop']*100:4.1f}% | {r['res_norm']:7.3f} | "
      f"{r['act_jerk']:7.3f} | {r['jnt_vel']:6.2f}"
    )


if __name__ == "__main__":
  main(tyro.cli(EvalMorphMimicE2EConfig))
