"""End-to-end Skill 1 -> Skill 2 ablation evaluation & video recording script.

Runs a single continuous physics rollout from Table A to Table B without resetting
robot or basket state:
  - Phase 0 (Skill 1): walk in to Table A -> through-arch grasp -> upright lift.
  - Handoff: zero-reset transition once lift is stable.
  - Phase 1 (Skill 2): carry & turn -> clear Table B lip -> centered soft place ->
    auto-release -> two-step safe retreat.

Examples:
  # 1. Headless 64-env ablation (Base Only vs. Base + E2E Copilot):
  uv run python src/supermimic/scripts/eval_basket_e2e_copilot.py \\
    --stage1-checkpoint-dir checkpoints/stage1_bimanual_teleop \\
    --skill1-checkpoint logs/rsl_rl/g1_basket_copilot_v1/<run>/model_1598.pt \\
    --skill2-checkpoint logs/rsl_rl/g1_basket_place_copilot_v1/<run>/model_1498.pt \\
    --num-envs 64 --human-noise-scale 1.0

  # 2. Record side-by-side comparison videos (Base Only & Base + E2E Copilot):
  uv run python src/supermimic/scripts/eval_basket_e2e_copilot.py \\
    --stage1-checkpoint-dir checkpoints/stage1_bimanual_teleop \\
    --skill1-checkpoint logs/rsl_rl/g1_basket_copilot_v1/<run>/model_1598.pt \\
    --skill2-checkpoint logs/rsl_rl/g1_basket_place_copilot_v1/<run>/model_1498.pt \\
    --num-envs 1 --record-video --video-dir videos/basket_e2e
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import mediapy as media
import mjlab.tasks  # noqa: F401
import numpy as np
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply
from mjlab.viewer import ViewerConfig
from rsl_rl.models.mlp_model import MLPModel
from tensordict import TensorDict

import supermimic.tasks  # noqa: F401
from supermimic.tasks.basket.e2e_copilot import (
  ResidualTeleopE2EBodyAction,
  g1_basket_e2e_copilot_v1_env_cfg,
)
from supermimic.tasks.basket.mdp import TABLE_A_TOP_Z, TABLE_B_CENTER_XY, TABLE_B_TOP_Z
from supermimic.tasks.basket.rl_cfg import g1_basket_copilot_v1_rl_cfg


@dataclass
class EvalE2ECopilotConfig:
  stage1_checkpoint_dir: str | None = None
  """Path to Stage 1 checkpoint directory containing ``actor.pt``."""
  skill1_checkpoint: str | None = None
  """Path to trained Skill 1 RSL-RL PPO checkpoint (``model_*.pt``)."""
  skill2_checkpoint: str | None = None
  """Path to trained Skill 2 RSL-RL PPO checkpoint (``model_*.pt``)."""
  num_envs: int = 32
  """Number of parallel evaluation environments."""
  human_noise_scale: float = 1.0
  """Scale factor for synthetic human teleop noise (0.0 = clean, 1.0 = default)."""
  seed: int = 42
  device: str | None = None
  episode_length_s: float = 36.0
  """Total E2E episode horizon in seconds."""

  # Handoff & carry parameters
  handoff_min_lift_m: float = 0.06
  handoff_max_dist_m: float = 0.08
  handoff_dwell_s: float = 0.30
  handoff_goal_blend_s: float = 0.60
  handoff_residual_blend_s: float = 0.30
  transit_upper_scale: float = 1.0
  transit_lower_scale: float = 0.0
  max_carry_s: float = 4.5
  skill1_alpha_upper: float | None = None
  """Optional Skill 1 upper-body residual bound override (e.g. 0.60 for Stage 1 v2)."""
  skill1_standoff_y: float | None = None
  """Optional Skill 1 Table A standoff Y offset override (e.g. 0.42)."""
  human_walk_kp_xy: float | None = None
  """Optional synthetic human walk-in Kp override for both Skill 1 & Skill 2."""
  human_max_vx: float | None = None
  """Optional synthetic human max forward velocity override."""
  human_max_wz: float | None = None
  """Optional synthetic human max yaw rate override."""

  skip_base_only: bool = False
  """Skip Base Only baseline rollout when only evaluating/recording Copilot."""

  # Video recording options
  record_video: bool = False
  """Record mp4 rollout videos (records env 0 via mjlab rgb_array renderer)."""
  video_dir: str = "videos/basket_e2e"
  video_prefix: str = "basket_e2e"
  video_fps: int = 50
  video_width: int = 960
  video_height: int = 540
  video_camera_mode: str = "follow"
  """Camera framing: 'follow' (tracks torso_link) or 'overview' (fixed wide shot)."""


def _load_rsl_rl_actor(
  checkpoint_path: str,
  obs_dim: int,
  action_dim: int,
  device: str,
) -> Callable[[torch.Tensor], torch.Tensor]:
  """Load deterministic inference actor directly from an RSL-RL ``model_*.pt`` file."""
  ckpt = Path(checkpoint_path).expanduser()
  if not ckpt.exists():
    raise FileNotFoundError(f"Copilot checkpoint not found: {ckpt}")

  loaded = torch.load(str(ckpt), map_location=device, weights_only=False)
  if "actor_state_dict" in loaded:
    actor_sd = dict(loaded["actor_state_dict"])
  elif "model_state_dict" in loaded:
    actor_sd = {}
    for k, v in loaded["model_state_dict"].items():
      if k.startswith("actor."):
        actor_sd[k.replace("actor.", "mlp.")] = v
      elif k.startswith("actor_obs_normalizer."):
        actor_sd[k.replace("actor_obs_normalizer.", "obs_normalizer.")] = v
      elif k in ("std", "log_std"):
        actor_sd[k] = v
  else:
    raise KeyError(f"Checkpoint {ckpt} has neither 'actor_state_dict' nor 'model_state_dict'")

  if "std" in actor_sd:
    actor_sd["distribution.std_param"] = actor_sd.pop("std")
  if "log_std" in actor_sd:
    actor_sd["distribution.log_std_param"] = actor_sd.pop("log_std")

  rl_cfg = g1_basket_copilot_v1_rl_cfg()
  dummy_obs = TensorDict(
    {"actor": torch.zeros(1, obs_dim, device=device, dtype=torch.float32)},
    batch_size=[1],
  )
  actor = MLPModel(
    obs=dummy_obs,
    obs_groups={"actor": ["actor"]},
    obs_set="actor",
    output_dim=action_dim,
    hidden_dims=rl_cfg.actor.hidden_dims,
    activation=rl_cfg.actor.activation,
    obs_normalization=rl_cfg.actor.obs_normalization,
    distribution_cfg=rl_cfg.actor.distribution_cfg,
  ).to(device)
  actor.load_state_dict(actor_sd, strict=True)
  actor.eval()

  @torch.no_grad()
  def _infer(obs_tensor: torch.Tensor) -> torch.Tensor:
    td = TensorDict({"actor": obs_tensor}, batch_size=[obs_tensor.shape[0]])
    return actor(td)

  return _infer


def _nanmean(x: torch.Tensor) -> float:
  valid = ~torch.isnan(x)
  if not valid.any():
    return float("nan")
  return float(x[valid].mean().item())


def _nanstd(x: torch.Tensor) -> float:
  valid = ~torch.isnan(x)
  if int(valid.sum().item()) <= 1:
    return 0.0 if valid.any() else float("nan")
  return float(x[valid].std().item())


def _run_e2e_rollout(
  *,
  cfg: EvalE2ECopilotConfig,
  copilot_enabled: bool,
  device: str,
  video_path: Path | None = None,
) -> dict[str, float]:
  torch.manual_seed(cfg.seed)
  env_cfg = g1_basket_e2e_copilot_v1_env_cfg(
    stage1_checkpoint_dir=cfg.stage1_checkpoint_dir,
    copilot_enabled=copilot_enabled,
    human_noise_scale=cfg.human_noise_scale,
    episode_length_s=cfg.episode_length_s,
    handoff_min_lift_m=cfg.handoff_min_lift_m,
    handoff_max_dist_m=cfg.handoff_max_dist_m,
    handoff_dwell_s=cfg.handoff_dwell_s,
    handoff_goal_blend_s=cfg.handoff_goal_blend_s,
    handoff_residual_blend_s=cfg.handoff_residual_blend_s,
    transit_upper_scale=cfg.transit_upper_scale,
    transit_lower_scale=cfg.transit_lower_scale,
    max_carry_s=cfg.max_carry_s,
  )
  env_cfg.scene.num_envs = cfg.num_envs
  act_cfg = env_cfg.actions["body_residual"]
  if cfg.skill1_alpha_upper is not None:
    act_cfg.skill1_alpha_upper = cfg.skill1_alpha_upper
  if cfg.skill1_standoff_y is not None:
    act_cfg.skill1_human_cfg.standoff_offset_y = cfg.skill1_standoff_y
  if cfg.human_walk_kp_xy is not None:
    act_cfg.skill1_human_cfg.walk_kp_xy = cfg.human_walk_kp_xy
    act_cfg.skill2_human_cfg.walk_kp_xy = cfg.human_walk_kp_xy
  if cfg.human_max_vx is not None:
    act_cfg.skill1_human_cfg.max_vx = cfg.human_max_vx
    act_cfg.skill2_human_cfg.max_vx = cfg.human_max_vx
  if cfg.human_max_wz is not None:
    act_cfg.skill1_human_cfg.max_wz = cfg.human_max_wz
    act_cfg.skill2_human_cfg.max_wz = cfg.human_max_wz

  if video_path is not None:
    env_cfg.viewer.width = cfg.video_width
    env_cfg.viewer.height = cfg.video_height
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
  raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)

  obs_dict, _ = raw_env.reset(seed=cfg.seed)
  obs_s1 = obs_dict["skill1_actor"]
  obs_s2 = obs_dict["skill2_actor"]
  assert isinstance(obs_s1, torch.Tensor) and isinstance(obs_s2, torch.Tensor)

  if copilot_enabled and cfg.skill1_checkpoint and cfg.skill2_checkpoint:
    policy_s1 = _load_rsl_rl_actor(
      cfg.skill1_checkpoint, obs_dim=obs_s1.shape[-1], action_dim=29, device=device
    )
    policy_s2 = _load_rsl_rl_actor(
      cfg.skill2_checkpoint, obs_dim=obs_s2.shape[-1], action_dim=29, device=device
    )
  else:

    def policy_s1(x: torch.Tensor) -> torch.Tensor:
      return torch.zeros(x.shape[0], 29, device=device)

    def policy_s2(x: torch.Tensor) -> torch.Tensor:
      return torch.zeros(x.shape[0], 29, device=device)

  action_term = raw_env.action_manager.get_term("body_residual")
  assert isinstance(action_term, ResidualTeleopE2EBodyAction)

  num_envs = cfg.num_envs
  max_steps = raw_env.max_episode_length

  done_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
  fell_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
  dropped_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)

  lift_succ = torch.zeros(num_envs, dtype=torch.bool, device=device)
  handoff_succ = torch.zeros(num_envs, dtype=torch.bool, device=device)
  enter_s2_succ = torch.zeros(num_envs, dtype=torch.bool, device=device)
  place_succ = torch.zeros(num_envs, dtype=torch.bool, device=device)
  retreat_succ = torch.zeros(num_envs, dtype=torch.bool, device=device)

  min_xy_err = torch.full((num_envs,), float("inf"), device=device)
  max_lift_a = torch.zeros(num_envs, device=device)
  min_retreat_dz = torch.full((num_envs,), float("nan"), device=device)
  max_retreat_horiz = torch.full((num_envs,), float("nan"), device=device)
  final_placed_upright = torch.full((num_envs,), float("nan"), device=device)

  tbl_a_contact_steps = torch.zeros(num_envs, device=device)
  tbl_b_contact_steps = torch.zeros(num_envs, device=device)
  res_norm_sum = torch.zeros(num_envs, device=device)
  step_counts = torch.zeros(num_envs, device=device)

  # Snapshot handoff diagnostics before any auto-reset clears ActionTerm buffers
  rec_handoff_time = torch.full((num_envs,), float("nan"), device=device)
  rec_s2_enter_time = torch.full((num_envs,), float("nan"), device=device)
  rec_handoff_wrist_roll = torch.full((num_envs,), float("nan"), device=device)
  rec_handoff_lift_h = torch.full((num_envs,), float("nan"), device=device)
  rec_handoff_upright = torch.full((num_envs,), float("nan"), device=device)

  palm_id = raw_env.scene["robot"].site_names.index("right_palm_grasp")
  handle_id = raw_env.scene["basket"].site_names.index("basket_handle_center")
  sensor_a = raw_env.scene.sensors["robot_table_a_contact"]
  sensor_b = raw_env.scene.sensors["robot_table_b_contact"]
  target_xy = torch.tensor(TABLE_B_CENTER_XY, device=device, dtype=torch.float32)

  frames: list[np.ndarray] = []
  if video_path is not None:
    frame0 = raw_env.render()
    if frame0 is not None:
      frames.append(frame0)

  with torch.no_grad():
    for _ in range(max_steps):
      is_post = action_term.is_post_handoff
      a1 = policy_s1(obs_s1)
      a2 = policy_s2(obs_s2)
      actions = torch.where(is_post.unsqueeze(-1), a2, a1)

      obs_dict, _rew, terminated, truncated, _extras = raw_env.step(actions)
      obs_s1 = obs_dict["skill1_actor"]
      obs_s2 = obs_dict["skill2_actor"]
      dones = terminated | truncated

      active = ~done_mask
      if not active.any():
        break

      if video_path is not None and bool(active[0].item()):
        frame = raw_env.render()
        if frame is not None:
          frames.append(frame)

      robot = raw_env.scene["robot"]
      basket = raw_env.scene["basket"]
      palm_pos = robot.data.site_pos_w[:, palm_id]
      handle_pos = basket.data.site_pos_w[:, handle_id]
      b_pos = basket.data.root_link_pos_w
      b_quat = basket.data.root_link_quat_w

      # Phase 0 metrics
      dist_h = torch.norm(handle_pos - palm_pos, dim=-1)
      lift_h_a = torch.clamp(b_pos[:, 2] - TABLE_A_TOP_Z, min=0.0)
      lift_now = (lift_h_a >= 0.08) & (dist_h < 0.08)
      max_lift_a = torch.where(
        active & (~action_term.is_post_handoff),
        torch.maximum(max_lift_a, lift_h_a),
        max_lift_a,
      )
      lift_succ = lift_succ | (active & lift_now)

      # Handoff recording (Phase 0 -> Phase 1 transit, and Phase 1 -> Phase 2 Skill 2)
      newly_ho = active & action_term.is_post_handoff & (~handoff_succ)
      if newly_ho.any():
        handoff_succ = handoff_succ | newly_ho
        rec_handoff_time[newly_ho] = action_term.handoff_time_s[newly_ho]
        rec_handoff_wrist_roll[newly_ho] = action_term.handoff_wrist_roll[newly_ho]
        rec_handoff_lift_h[newly_ho] = action_term.handoff_lift_h[newly_ho]
        rec_handoff_upright[newly_ho] = action_term.handoff_upright[newly_ho]

      newly_s2 = active & action_term.is_skill2 & (~enter_s2_succ)
      if newly_s2.any():
        enter_s2_succ = enter_s2_succ | newly_s2
        rec_s2_enter_time[newly_s2] = action_term.s2_enter_time_s[newly_s2]

      # Phase 1/2 placement & two-step retreat metrics
      xy_err = torch.norm(b_pos[:, :2] - target_xy.unsqueeze(0), dim=-1)
      dz_b = b_pos[:, 2] - TABLE_B_TOP_Z
      z_local = torch.zeros_like(b_pos)
      z_local[:, 2] = 1.0
      upright = quat_apply(b_quat, z_local)[:, 2]

      placed_now = (
        action_term.released
        & (xy_err < 0.08)
        & (dz_b >= -0.015)
        & (dz_b <= 0.03)
        & (upright > 0.94)
      )
      rel_palm = palm_pos - action_term.release_palm_pos_w
      horiz_withdraw = torch.sum(rel_palm * action_term.retreat_dir_w, dim=-1)
      retreat_now = placed_now & (horiz_withdraw >= 0.08)

      min_xy_err = torch.where(
        active & action_term.is_post_handoff, torch.minimum(min_xy_err, xy_err), min_xy_err
      )
      place_succ = place_succ | (active & placed_now)
      retreat_succ = retreat_succ | (active & retreat_now)

      rel_active = active & action_term.released
      if rel_active.any():
        cur_dz = rel_palm[:, 2]
        prev_dz = min_retreat_dz
        min_retreat_dz = torch.where(
          rel_active,
          torch.where(torch.isnan(prev_dz), cur_dz, torch.minimum(prev_dz, cur_dz)),
          prev_dz,
        )
        prev_hw = max_retreat_horiz
        max_retreat_horiz = torch.where(
          rel_active,
          torch.where(
            torch.isnan(prev_hw), horiz_withdraw, torch.maximum(prev_hw, horiz_withdraw)
          ),
          prev_hw,
        )
        final_placed_upright = torch.where(rel_active, upright, final_placed_upright)

      in_cnt_a = (sensor_a.data.found > 0).any(dim=-1).float()
      in_cnt_b = (sensor_b.data.found > 0).any(dim=-1).float()
      r_norm = torch.norm(action_term.residual_action, dim=-1)

      tbl_a_contact_steps = tbl_a_contact_steps + active.float() * in_cnt_a
      tbl_b_contact_steps = tbl_b_contact_steps + active.float() * in_cnt_b
      res_norm_sum = res_norm_sum + active.float() * r_norm
      step_counts = step_counts + active.float()

      fell_now = active & raw_env.termination_manager.get_term("fell_over")
      drop_now = active & raw_env.termination_manager.get_term("basket_dropped")
      fell_mask = fell_mask | fell_now
      dropped_mask = dropped_mask | drop_now
      done_mask = done_mask | dones.bool()

  raw_env.close()

  if video_path is not None and frames:
    video_path.parent.mkdir(parents=True, exist_ok=True)
    media.write_video(str(video_path), frames, fps=cfg.video_fps)
    print(f"[VIDEO] Saved {len(frames)} frames ({len(frames) / cfg.video_fps:.1f}s) -> {video_path}")

  safe_steps = step_counts.clamp(min=1.0)
  ho_xy = torch.where(handoff_succ, min_xy_err, torch.full_like(min_xy_err, float("nan")))

  return {
    "lift_success_rate": float(lift_succ.float().mean().item()),
    "handoff_rate": float(handoff_succ.float().mean().item()),
    "enter_s2_rate": float(enter_s2_succ.float().mean().item()),
    "place_success_rate": float(place_succ.float().mean().item()),
    "retreat_success_rate": float(retreat_succ.float().mean().item()),
    "mean_min_xy_err_m": _nanmean(ho_xy),
    "table_a_contact_rate": float((tbl_a_contact_steps / safe_steps).mean().item()),
    "table_b_contact_rate": float((tbl_b_contact_steps / safe_steps).mean().item()),
    "mean_residual_norm": float((res_norm_sum / safe_steps).mean().item()),
    "fell_over_rate": float(fell_mask.float().mean().item()),
    "dropped_rate": float(dropped_mask.float().mean().item()),
    "handoff_time_mean_s": _nanmean(rec_handoff_time),
    "s2_enter_time_mean_s": _nanmean(rec_s2_enter_time),
    "handoff_wrist_roll_mean": _nanmean(rec_handoff_wrist_roll),
    "handoff_wrist_roll_std": _nanstd(rec_handoff_wrist_roll),
    "handoff_lift_h_mean_m": _nanmean(rec_handoff_lift_h),
    "handoff_upright_mean": _nanmean(rec_handoff_upright),
    "retreat_min_dz_mean_m": _nanmean(min_retreat_dz),
    "retreat_max_horiz_mean_m": _nanmean(max_retreat_horiz),
    "placed_upright_mean": _nanmean(final_placed_upright),
  }


def main() -> None:
  cfg = tyro.cli(EvalE2ECopilotConfig)
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  results: list[tuple[str, dict[str, float]]] = []
  video_dir = Path(cfg.video_dir)

  if not cfg.skip_base_only:
    print(
      f"[INFO] Evaluating E2E Base Only (Delta a = 0) on {cfg.num_envs} envs "
      f"(noise={cfg.human_noise_scale}, {device})..."
    )
    base_vid = (
      video_dir / f"{cfg.video_prefix}_base_only_n{cfg.human_noise_scale:.1f}.mp4"
      if cfg.record_video
      else None
    )
    base_stats = _run_e2e_rollout(
      cfg=cfg, copilot_enabled=False, device=device, video_path=base_vid
    )
    results.append(("Base Only (Delta a = 0)", base_stats))

  if cfg.skill1_checkpoint and cfg.skill2_checkpoint:
    print(
      f"[INFO] Evaluating Base + E2E Copilot (Skill 1 -> Skill 2) on {cfg.num_envs} envs "
      f"(noise={cfg.human_noise_scale}, {device})..."
    )
    cop_vid = (
      video_dir / f"{cfg.video_prefix}_copilot_n{cfg.human_noise_scale:.1f}.mp4"
      if cfg.record_video
      else None
    )
    cop_stats = _run_e2e_rollout(
      cfg=cfg, copilot_enabled=True, device=device, video_path=cop_vid
    )
    results.append(("Base + E2E Copilot", cop_stats))

  print()
  header = (
    f"{'Mode':24s} | {'LiftSuc':>7s} | {'Handoff':>7s} | {'EnterS2':>7s} | {'PlaceSuc':>8s} | "
    f"{'RetrSuc':>7s} | {'MinXY(m)':>8s} | {'TblACnt':>7s} | {'TblBCnt':>7s} | "
    f"{'Fell':>6s} | {'Drop':>6s}"
  )
  print(header)
  print("-" * len(header))
  for label, s in results:
    print(
      f"{label:24s} | {s['lift_success_rate']:7.3f} | {s['handoff_rate']:7.3f} | "
      f"{s['enter_s2_rate']:7.3f} | {s['place_success_rate']:8.3f} | "
      f"{s['retreat_success_rate']:7.3f} | {s['mean_min_xy_err_m']:8.4f} | "
      f"{s['table_a_contact_rate']:7.3f} | {s['table_b_contact_rate']:7.3f} | "
      f"{s['fell_over_rate']:6.3f} | {s['dropped_rate']:6.3f}"
    )

  for label, s in results:
    if s["handoff_rate"] > 0.0:
      print(
        f"\n[Handoff Diagnostics - {label}]\n"
        f"  handoff_time      = {s['handoff_time_mean_s']:.2f} s\n"
        f"  s2_enter_time     = {s['s2_enter_time_mean_s']:.2f} s\n"
        f"  wrist_roll        = {s['handoff_wrist_roll_mean']:.3f} ± {s['handoff_wrist_roll_std']:.3f} rad "
        f"(Skill 2 nominal ≈ 1.50 rad)\n"
        f"  basket_lift_h     = {s['handoff_lift_h_mean_m'] * 100.0:.2f} cm\n"
        f"  basket_upright    = {s['handoff_upright_mean']:.4f}\n"
        f"  retreat_min_dz    = {s['retreat_min_dz_mean_m'] * 100.0:.2f} cm\n"
        f"  retreat_max_horiz = {s['retreat_max_horiz_mean_m'] * 100.0:.2f} cm\n"
        f"  placed_upright    = {s['placed_upright_mean']:.4f}"
      )


if __name__ == "__main__":
  main()
