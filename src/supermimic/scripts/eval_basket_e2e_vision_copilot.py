"""End-to-end (Skill 1 -> Transit -> Skill 2) Egocentric Vision Copilot evaluator.

Compares on identical seeds:
  1. Base Only (Delta a = 0)
  2. State Teacher E2E (privileged 182D Skill 1 + 190D Skill 2)
  3. Vision Student E2E (head D435i 64x64 egocentric images + 172D proprio/teleop)
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import mediapy as media
import mjlab.tasks  # noqa: F401
import numpy as np
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.sensor import CameraSensor
from mjlab.utils.lab_api.math import quat_apply
from mjlab.viewer import ViewerConfig
from PIL import Image, ImageDraw

import supermimic.tasks  # noqa: F401
from supermimic.scripts.eval_basket_e2e_copilot import _load_rsl_rl_actor
from supermimic.tasks.basket.e2e_copilot import (
  ResidualTeleopE2EBodyAction,
  g1_basket_e2e_copilot_v1_env_cfg,
)
from supermimic.tasks.basket.e2e_morphmimic_copilot import (
  g1_basket_morphmimic_e2e_copilot_v1_env_cfg,
)
from supermimic.tasks.basket.egocentric import (
  G1_HEAD_CAM_FOVY_DEG,
  G1_HEAD_CAM_NAME,
  G1_HEAD_CAM_PITCH_DEG,
  add_mount_jitter,
  make_g1_head_camera_cfg,
)
from supermimic.tasks.basket.mdp import (
  TABLE_A_TOP_Z,
  TABLE_B_CENTER_XY,
  TABLE_B_TOP_Z,
  add_basket_scene_variation,
)
from supermimic.tasks.basket.vision_student import (
  SKILL1_PRIV_DIM,
  SKILL1_STUDENT_PROPRIO_DIM,
  SKILL2_PRIV_DIM,
  SKILL2_STUDENT_PROPRIO_DIM,
  DepthNoiseCfg,
  DepthStream,
  Skill1VisionStudent,
  VisionModality,
  build_vision_input,
  split_skill1_teacher_obs,
  split_skill2_teacher_obs,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass
class EvalE2EVisionConfig:
  stage1_checkpoint_dir: str = "checkpoints/stage1_bimanual_teleop_v2"
  morphmimic_pt_path: str | None = None
  """If set, evaluate on frozen MorphMimic v0.1 (`motion`) base instead of Stage 1 v2."""
  handoff_min_lift_m: float = 0.06
  """Handoff minimum lift threshold (m); set 0.045 for MorphMimic Skill 1 v3."""
  skill1_teacher: str = "checkpoints/skill1_stage1v2_a060/model_1399.pt"
  skill2_teacher: str = "checkpoints/skill2_stage1v2/model_1399.pt"
  skill1_vision: str = "logs/vision_student/e2e_joint_depth_64px_s42/skill1_best.pt"
  skill2_vision: str = "logs/vision_student/e2e_joint_depth_64px_s42/skill2_best.pt"

  num_envs: int = 32
  human_noise_scale: float = 1.0
  speed_scale_min: float = 1.0
  speed_scale_max: float = 1.0
  episode_length_s: float = 30.0
  seed: int = 42
  device: str = "cuda:0"
  vision_only: bool = False
  include_hybrid_s2_teacher: bool = False
  """Also evaluate S1 Vision + S2 State Teacher to isolate Skill 2 vision gap."""
  zero_privilege: bool = False
  """Enable all 4 zero-privilege vision control switches for Vision Student E2E."""
  use_vision_spatial_gate: bool = False
  use_vision_phase_handoff: bool = False
  use_vision_grasp_latch: bool = False
  vision_grasp_dwell_s: float = 0.060
  grasp_ramp_s: float = 0.200
  use_vision_release_latch: bool = False
  upper_ema: float = 1.0
  lower_ema: float = 1.0
  upper_max_vel_rad_s: float = 0.0
  lower_max_vel_rad_s: float = 0.0
  residual_ema: float = 1.0
  depth_noise: DepthNoiseCfg = DepthNoiseCfg()
  mount_position_m: float = 0.0
  mount_angle_deg: float = 0.0
  scene_variation: bool = False
  diagnostics_dir: Path | None = None
  replay_path: Path | None = None
  """Save first-world depth, network inputs and reference outputs to .npz."""
  record_video: bool = False
  video_dir: str = "videos/vision_e2e"
  video_prefix: str = "basket_e2e_vision_depth"
  video_fps: int = 25
  video_camera_mode: str = "overview"


def _load_vision_student(
  ckpt_path: str, *, proprio_dim: int, priv_dim: int, device: str
) -> tuple[Skill1VisionStudent, VisionModality, int, float, float]:
  ckpt = torch.load(str(Path(ckpt_path)), map_location=device, weights_only=False)
  c = ckpt["config"]
  modality: VisionModality = c["modality"]
  image_size = int(c["image_size"])
  min_d = float(c["min_depth_m"])
  max_d = float(c["max_depth_m"])
  in_ch = 1 if modality in ("depth", "blind") else 3 if modality == "rgb" else 4
  net = Skill1VisionStudent(
    in_channels=in_ch,
    image_size=image_size,
    proprio_dim=proprio_dim,
    action_dim=29,
    priv_dim=priv_dim,
  ).to(device)
  net.load_state_dict(ckpt["model_state_dict"], strict=True)
  net.eval()
  return net, modality, image_size, min_d, max_d


def _compose_side_by_side(
  *,
  third_person: np.ndarray,
  depth_hw: np.ndarray,
  cutoff_m: float,
  left_title: str,
  right_title: str,
) -> np.ndarray:
  h, w = 480, 640
  tp = Image.fromarray(third_person).resize((w, h), resample=Image.Resampling.BILINEAR)
  d_draw = ImageDraw.Draw(tp)
  d_draw.rectangle([(0, 0), (w, 26)], fill=(0, 0, 0))
  d_draw.text((8, 6), left_title, fill=(255, 255, 255))

  valid = np.isfinite(depth_hw) & (depth_hw > 1e-4)
  clipped = np.where(valid, np.clip(depth_hw, 0.15, cutoff_m), cutoff_m)
  norm = np.clip((clipped - 0.15) / max(cutoff_m - 0.15, 1e-6), 0.0, 1.0)
  rgb_d = (plt.get_cmap("turbo")(1.0 - norm)[:, :, :3] * 255.0).astype(np.uint8)
  dp = Image.fromarray(rgb_d).resize((h, h), resample=Image.Resampling.NEAREST)
  r_draw = ImageDraw.Draw(dp)
  r_draw.rectangle([(0, 0), (h, 26)], fill=(0, 0, 0))
  r_draw.text((8, 6), right_title, fill=(255, 255, 255))

  return np.concatenate([np.asarray(tp), np.asarray(dp)], axis=1)


def _make_e2e_vision_env(
  cfg: EvalE2EVisionConfig,
  *,
  copilot_enabled: bool,
  image_size: int,
  need_rgb: bool,
  record_video: bool = False,
) -> ManagerBasedRlEnv:
  if cfg.morphmimic_pt_path:
    env_cfg = g1_basket_morphmimic_e2e_copilot_v1_env_cfg(
      morphmimic_pt_path=cfg.morphmimic_pt_path,
      copilot_enabled=copilot_enabled,
      human_noise_scale=cfg.human_noise_scale,
      episode_length_s=cfg.episode_length_s,
      handoff_min_lift_m=cfg.handoff_min_lift_m,
      transit_upper_scale=0.50,
      skill1_alpha_upper=0.60,
      speed_scale_range=(cfg.speed_scale_min, cfg.speed_scale_max),
    )
    env_cfg.scene.num_envs = cfg.num_envs
  else:
    env_cfg = g1_basket_e2e_copilot_v1_env_cfg(
      stage1_checkpoint_dir=cfg.stage1_checkpoint_dir,
      copilot_enabled=copilot_enabled,
      human_noise_scale=cfg.human_noise_scale,
      episode_length_s=cfg.episode_length_s,
      handoff_min_lift_m=cfg.handoff_min_lift_m,
      transit_upper_scale=0.50,
    )
    env_cfg.scene.num_envs = cfg.num_envs
    act_cfg = env_cfg.actions["body_residual"]
    act_cfg.skill1_alpha_upper = 0.60
    act_cfg.skill1_human_cfg.standoff_offset_y = 0.42
    act_cfg.skill1_human_cfg.walk_kp_xy = 1.9
    act_cfg.skill2_human_cfg.walk_kp_xy = 1.9
    act_cfg.skill1_human_cfg.max_vx = 0.65
    act_cfg.skill2_human_cfg.max_vx = 0.65
    act_cfg.skill1_human_cfg.max_wz = 0.80
    act_cfg.skill2_human_cfg.max_wz = 0.80

  grasp_action = env_cfg.actions["body_residual"]
  if not all(math.isfinite(t) and t > 0 for t in (cfg.vision_grasp_dwell_s, cfg.grasp_ramp_s)):
    raise ValueError("Grasp dwell and ramp must be finite and positive (seconds)")
  grasp_action.vision_grasp_dwell_s = cfg.vision_grasp_dwell_s
  grasp_action.grasp_cfg.ramp_time_s = cfg.grasp_ramp_s
  data_types = ("rgb", "depth") if need_rgb else ("depth",)
  cam_cfg = make_g1_head_camera_cfg(
    name=G1_HEAD_CAM_NAME,
    width=image_size,
    height=image_size,
    data_types=data_types,
    pitch_deg=G1_HEAD_CAM_PITCH_DEG,
    fovy=G1_HEAD_CAM_FOVY_DEG,
  )
  env_cfg.scene.sensors = tuple(env_cfg.scene.sensors or ()) + (cam_cfg,)
  add_mount_jitter(env_cfg, cfg.mount_position_m, cfg.mount_angle_deg)
  if cfg.scene_variation:
    add_basket_scene_variation(env_cfg)

  if record_video:
    env_cfg.viewer.width = 640
    env_cfg.viewer.height = 480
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
      env_cfg.viewer.distance = 2.4
      env_cfg.viewer.elevation = -20.0
      env_cfg.viewer.azimuth = 130.0

  render_mode = "rgb_array" if record_video else None
  return ManagerBasedRlEnv(cfg=env_cfg, device=cfg.device, render_mode=render_mode)


@torch.no_grad()
def _eval_mode(
  *,
  env: ManagerBasedRlEnv,
  cam_sensor: CameraSensor,
  mode: str,
  t_s1,
  t_s2,
  v_s1: tuple[Skill1VisionStudent, VisionModality, int, float, float],
  v_s2: tuple[Skill1VisionStudent, VisionModality, int, float, float],
  seed: int,
  device: str,
  video_path: Path | None = None,
  video_fps: int = 25,
  depth_noise: DepthNoiseCfg | None = None,
  diagnostics_dir: Path | None = None,
  replay_path: Path | None = None,
) -> dict[str, float]:
  obs_dict, _ = env.reset(seed=seed)
  obs_s1 = obs_dict["skill1_actor"]
  obs_s2 = obs_dict["skill2_actor"]
  assert isinstance(obs_s1, torch.Tensor) and isinstance(obs_s2, torch.Tensor)

  action_term = env.action_manager.get_term("body_residual")
  assert isinstance(action_term, ResidualTeleopE2EBodyAction)

  num_envs = obs_s1.shape[0]
  done_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
  fell_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
  drop_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)

  lift_succ = torch.zeros(num_envs, dtype=torch.bool, device=device)
  handoff_succ = torch.zeros(num_envs, dtype=torch.bool, device=device)
  enter_s2_succ = torch.zeros(num_envs, dtype=torch.bool, device=device)
  place_succ = torch.zeros(num_envs, dtype=torch.bool, device=device)
  retreat_succ = torch.zeros(num_envs, dtype=torch.bool, device=device)

  min_xy_err = torch.full((num_envs,), float("inf"), device=device)
  tbl_a_cnt = torch.zeros(num_envs, device=device)
  tbl_b_cnt = torch.zeros(num_envs, device=device)
  step_counts = torch.zeros(num_envs, device=device)

  # Joint motion vigor metrics (upper-body joints)
  import re

  from supermimic.tasks.basket.copilot import _LOWER_BODY_PATTERNS

  upper_idx_local = torch.tensor(
    [
      i
      for i, n in enumerate(action_term._body_joint_names)
      if not any(re.fullmatch(pat, n) for pat in _LOWER_BODY_PATTERNS)
    ],
    device=device,
    dtype=torch.long,
  )
  upper_joint_ids = action_term._body_joint_ids[upper_idx_local]
  upper_qd_sq_sum = torch.zeros(num_envs, device=device)
  upper_qd_peak = torch.zeros(num_envs, device=device)
  upper_qdd_sq_sum = torch.zeros(num_envs, device=device)
  upper_dq_tgt_sum = torch.zeros(num_envs, device=device)
  prev_upper_qd: torch.Tensor | None = None
  prev_upper_q_tgt: torch.Tensor | None = None

  palm_id = env.scene["robot"].site_names.index("right_palm_grasp")
  handle_id = env.scene["basket"].site_names.index("basket_handle_center")
  sensor_a = env.scene.sensors["robot_table_a_contact"]
  sensor_b = env.scene.sensors["robot_table_b_contact"]
  target_xy = torch.tensor(TABLE_B_CENTER_XY, device=device, dtype=torch.float32)

  s1_net, s1_mod, _, s1_min_d, s1_max_d = v_s1
  s2_net, s2_mod, _, s2_min_d, s2_max_d = v_s2
  replay: list[dict[str, torch.Tensor]] = []
  frames: list[np.ndarray] = []
  video_stride = max(1, round(50 / max(video_fps, 1)))
  stream = DepthStream(depth_noise, device, seed) if depth_noise and depth_noise != DepthNoiseCfg() else None
  dones = None
  fields = ('entry_s', 'entry_dx_m', 'entry_dy_m', 'entry_dz_m', 'contact_s', 'release_s', 'release_xy_m')
  events = {k: torch.full((num_envs,), float('nan'), device=device) for k in fields} if diagnostics_dir else {}
  if events:
    events['max_retreat_xy_m'] = torch.full_like(events['release_s'], float('nan'))
    events['retreat_s'] = torch.full_like(events['release_s'], float('nan'))
    events['min_s2_xy_m'] = torch.full_like(events['release_s'], float('nan'))
    events['at_min_xy_dz_m'] = torch.full_like(events['release_s'], float('nan'))
    events['at_min_xy_upright'] = torch.full_like(events['release_s'], float('nan'))
    events['min_centered_dz_m'] = torch.full_like(events['release_s'], float('nan'))
    events['max_centered_upright'] = torch.full_like(events['release_s'], float('nan'))
    events['max_stable_s'] = torch.zeros_like(events['release_s'])
    for key in (
      'centered',
      'centered_z_ok',
      'centered_upright_ok',
      'touchdown_pose',
      'pose_slow_linear',
      'pose_slow_angular',
      'latch_fired',
    ):
      events[key] = torch.zeros_like(done_mask)
    s2_diag_steps = torch.zeros(num_envs, device=device)
    s2_tbl_err_sum = torch.zeros(num_envs, device=device)
    s2_b2t_xy_err_sum = torch.zeros(num_envs, device=device)
    s2_dz_err_sum = torch.zeros(num_envs, device=device)
    s2_act_mse_sum = torch.zeros(num_envs, device=device)
    step_min_xy = torch.full((num_envs,), float('inf'), device=device)
    events['at_min_xy_b2t_xy_err_m'] = torch.full_like(events['release_s'], float('nan'))
    events['at_min_xy_dz_err_m'] = torch.full_like(events['release_s'], float('nan'))
    events['at_min_xy_act_mse'] = torch.full_like(events['release_s'], float('nan'))

    def observe_touchdown(
      xy_err, dz, upright, pose, centered, slow_linear, slow_angular, dwell, fired
    ):
      active_s2 = ~done_mask & action_term.is_skill2 & ~action_term.released
      closer = active_s2 & (events['min_s2_xy_m'].isnan() | (xy_err < events['min_s2_xy_m']))
      events['min_s2_xy_m'] = torch.where(closer, xy_err, events['min_s2_xy_m'])
      events['at_min_xy_dz_m'] = torch.where(closer, dz, events['at_min_xy_dz_m'])
      events['at_min_xy_upright'] = torch.where(closer, upright, events['at_min_xy_upright'])
      in_c = active_s2 & centered
      events['min_centered_dz_m'] = torch.where(
        in_c, torch.fmin(events['min_centered_dz_m'], dz), events['min_centered_dz_m']
      )
      events['max_centered_upright'] = torch.where(
        in_c,
        torch.fmax(events['max_centered_upright'], upright),
        events['max_centered_upright'],
      )
      events['max_stable_s'] = torch.where(
        active_s2, torch.maximum(events['max_stable_s'], dwell), events['max_stable_s']
      )
      z_ok = (dz >= -0.015) & (dz <= action_term._release.cfg.release_z_tol)
      u_ok = upright > action_term._release.cfg.release_min_upright
      for key, mask in (
        ('centered', centered),
        ('centered_z_ok', centered & z_ok),
        ('centered_upright_ok', centered & u_ok),
        ('touchdown_pose', pose),
        ('pose_slow_linear', pose & slow_linear),
        ('pose_slow_angular', pose & slow_angular),
        ('latch_fired', fired),
      ):
        events[key] |= active_s2 & mask

    action_term._release.observe_touchdown = observe_touchdown

  for step_idx in range(env.max_episode_length):
    is_post = action_term.is_post_handoff
    if mode == "base":
      actions = torch.zeros(num_envs, 29, device=device)
    elif mode == "teacher":
      a1 = t_s1(obs_s1)
      a2 = t_s2(obs_s2)
      actions = torch.where(is_post.unsqueeze(-1), a2, a1)
    elif mode == "s1_vision_s2_teacher":
      cam_data = cam_sensor.data
      depth = stream.frame(cam_data.depth, dones) if stream and cam_data.depth is not None else cam_data.depth
      p1, _ = split_skill1_teacher_obs(obs_s1)
      img1 = build_vision_input(
        modality=s1_mod,
        rgb_bhw3=cam_data.rgb,
        depth_bhw1=depth,
        min_depth_m=s1_min_d,
        max_depth_m=s1_max_d,
      )
      a1 = s1_net.act(img1, p1)
      a2 = t_s2(obs_s2)
      actions = torch.where(is_post.unsqueeze(-1), a2, a1)
    else:
      cam_data = cam_sensor.data
      depth = stream.frame(cam_data.depth, dones) if stream and cam_data.depth is not None else cam_data.depth
      p1, _ = split_skill1_teacher_obs(obs_s1)
      p2, priv2_gt = split_skill2_teacher_obs(obs_s2)
      img1 = build_vision_input(
        modality=s1_mod,
        rgb_bhw3=cam_data.rgb,
        depth_bhw1=depth,
        min_depth_m=s1_min_d,
        max_depth_m=s1_max_d,
      )
      img2 = build_vision_input(
        modality=s2_mod,
        rgb_bhw3=cam_data.rgb,
        depth_bhw1=depth,
        min_depth_m=s2_min_d,
        max_depth_m=s2_max_d,
      )
      a1, priv1_pred = s1_net(img1, p1)
      a2, priv2_pred = s2_net(img2, p2)
      action_term.set_vision_estimates(priv1_pred, priv2_pred)
      if events:
        in_s2_pre = (~done_mask) & action_term.is_skill2 & (~action_term.released)
        if in_s2_pre.any():
          a2_teacher = t_s2(obs_s2)
          tbl_err = torch.norm(priv2_pred[:, 6:9] - priv2_gt[:, 6:9], dim=-1)
          b2t_xy_err = torch.norm(priv2_pred[:, 9:11] - priv2_gt[:, 9:11], dim=-1)
          dz_err = (priv2_pred[:, 12] - priv2_gt[:, 12]).abs()
          act_mse = ((a2 - a2_teacher) ** 2).mean(dim=-1)
          s2_diag_steps = s2_diag_steps + in_s2_pre.float()
          s2_tbl_err_sum = s2_tbl_err_sum + in_s2_pre.float() * tbl_err
          s2_b2t_xy_err_sum = s2_b2t_xy_err_sum + in_s2_pre.float() * b2t_xy_err
          s2_dz_err_sum = s2_dz_err_sum + in_s2_pre.float() * dz_err
          s2_act_mse_sum = s2_act_mse_sum + in_s2_pre.float() * act_mse
          cur_xy = torch.norm(
            env.scene["basket"].data.root_link_pos_w[:, :2] - target_xy.unsqueeze(0),
            dim=-1,
          )
          closer_step = in_s2_pre & (cur_xy < step_min_xy)
          step_min_xy = torch.where(closer_step, cur_xy, step_min_xy)
          events['at_min_xy_b2t_xy_err_m'] = torch.where(
            closer_step, b2t_xy_err, events['at_min_xy_b2t_xy_err_m']
          )
          events['at_min_xy_dz_err_m'] = torch.where(
            closer_step, dz_err, events['at_min_xy_dz_err_m']
          )
          events['at_min_xy_act_mse'] = torch.where(
            closer_step, act_mse, events['at_min_xy_act_mse']
          )
      actions = torch.where(is_post.unsqueeze(-1), a2, a1)

    capture = replay_path is not None and not done_mask[0].item()
    if capture:
      # Camera buffers are reused by env.step. Copy before advancing physics.
      inputs = {"depth_m": depth[0].clone(), "obs1": p1[0].clone(), "obs2": p2[0].clone()}
    obs_dict, _rew, terminated, truncated, _extras = env.step(actions)
    # An auto-reset clears the saved base action on the terminal step.
    if capture and not (terminated[0] | truncated[0]).item():
      replay.append({
        **inputs,
        "history": action_term._mm_obs_hist[0].clone(),
        "goal": action_term._mm_goal[0].clone(),
        "base": action_term.base_action[0].clone(),
        "raw1": a1[0].clone(), "aux1": priv1_pred[0].clone(),
        "raw2": a2[0].clone(), "aux2": priv2_pred[0].clone(),
        "phase": action_term.phase[0].clone(),
      })
    obs_s1 = obs_dict["skill1_actor"]
    obs_s2 = obs_dict["skill2_actor"]
    assert isinstance(obs_s1, torch.Tensor) and isinstance(obs_s2, torch.Tensor)
    dones = terminated | truncated

    active = ~done_mask
    if not active.any():
      break

    robot = env.scene["robot"]
    basket = env.scene["basket"]
    palm_pos = robot.data.site_pos_w[:, palm_id]
    handle_pos = basket.data.site_pos_w[:, handle_id]
    b_pos = basket.data.root_link_pos_w
    b_quat = basket.data.root_link_quat_w

    dist_h = torch.norm(handle_pos - palm_pos, dim=-1)
    lift_h_a = torch.clamp(b_pos[:, 2] - TABLE_A_TOP_Z, min=0.0)
    lift_succ = lift_succ | (active & (lift_h_a >= 0.08) & (dist_h < 0.08))
    handoff_succ = handoff_succ | (active & action_term.is_post_handoff)
    enter_s2_succ = enter_s2_succ | (active & action_term.is_skill2)

    xy_err = torch.norm(b_pos[:, :2] - target_xy.unsqueeze(0), dim=-1)
    dz_b = b_pos[:, 2] - TABLE_B_TOP_Z
    if events:
      valid = active & ~dones  # auto-reset worlds already contain next-episode poses
      entry = valid & action_term.is_skill2 & events['entry_s'].isnan()
      contact = valid & (sensor_b.data.found > 0).any(dim=-1) & events['contact_s'].isnan()
      release = valid & action_term.released & events['release_s'].isnan()
      t = (step_idx + 1) * env.step_dt
      for key, mask, value in (
        ('entry_s', entry, t), ('entry_dx_m', entry, b_pos[:, 0] - target_xy[0]),
        ('entry_dy_m', entry, b_pos[:, 1] - target_xy[1]), ('entry_dz_m', entry, dz_b),
        ('contact_s', contact, t), ('release_s', release, t), ('release_xy_m', release, xy_err),
      ):
        events[key] = torch.where(mask, value, events[key])
    z_local = torch.zeros_like(b_pos)
    z_local[:, 2] = 1.0
    upright = quat_apply(b_quat, z_local)[:, 2]

    placed_now = action_term.released & (xy_err < 0.15) & (dz_b.abs() < 0.06) & (upright > 0.85)
    retreat_horiz = torch.norm((palm_pos - action_term.release_palm_pos_w)[:, :2], dim=-1)
    retreated_now = placed_now & (retreat_horiz >= 0.10)
    if events:
      events['max_retreat_xy_m'] = torch.where(
        valid & action_term.released, torch.fmax(events['max_retreat_xy_m'], retreat_horiz), events['max_retreat_xy_m']
      )
      events['retreat_s'] = torch.where(valid & retreated_now & events['retreat_s'].isnan(), t, events['retreat_s'])

    min_xy_err = torch.where(
      active & action_term.is_skill2, torch.minimum(min_xy_err, xy_err), min_xy_err
    )
    place_succ = place_succ | (active & placed_now)
    retreat_succ = retreat_succ | (active & retreated_now)

    tbl_a_cnt = tbl_a_cnt + active.float() * (sensor_a.data.found > 0).any(dim=-1).float()
    tbl_b_cnt = tbl_b_cnt + active.float() * (sensor_b.data.found > 0).any(dim=-1).float()
    step_counts = step_counts + active.float()

    upper_qd = robot.data.joint_vel[:, upper_joint_ids]
    upper_q_tgt = action_term._last_q_target[:, upper_idx_local]
    upper_qd_sq_sum = upper_qd_sq_sum + active.float() * (upper_qd ** 2).mean(dim=-1)
    upper_qd_peak = torch.where(
      active, torch.maximum(upper_qd_peak, upper_qd.abs().max(dim=-1).values), upper_qd_peak
    )
    if prev_upper_qd is not None:
      qdd = (upper_qd - prev_upper_qd) / env.step_dt
      upper_qdd_sq_sum = upper_qdd_sq_sum + active.float() * (qdd ** 2).mean(dim=-1)
    if prev_upper_q_tgt is not None:
      dq_tgt = (upper_q_tgt - prev_upper_q_tgt).abs().mean(dim=-1)
      upper_dq_tgt_sum = upper_dq_tgt_sum + active.float() * dq_tgt
    prev_upper_qd = upper_qd.clone()
    prev_upper_q_tgt = upper_q_tgt.clone()

    fell_mask = fell_mask | (active & env.termination_manager.get_term("fell_over"))
    drop_mask = drop_mask | (active & env.termination_manager.get_term("basket_dropped"))

    if video_path is not None and bool(active[0].item()) and (step_idx % video_stride == 0):
      tp_frame = env.render()
      if tp_frame is not None and cam_sensor.data.depth is not None:
        phase = (
          "P0 Skill 1 (Depth)"
          if not bool(action_term.is_post_handoff[0].item())
          else "P1 Transit"
          if not bool(action_term.is_skill2[0].item())
          else "P2 Skill 2 (Depth)"
        )
        displayed_depth = depth if mode == 'vision' else cam_sensor.data.depth
        d0 = displayed_depth[0, :, :, 0].detach().cpu().numpy()
        cutoff = s2_max_d if bool(action_term.is_post_handoff[0].item()) else s1_max_d
        spd_tag = (
          f" | spd={float(action_term._env_speed_scale[0].item()):.2f}x"
          if hasattr(action_term, "_env_speed_scale")
          else ""
        )
        frames.append(
          _compose_side_by_side(
            third_person=tp_frame,
            depth_hw=d0,
            cutoff_m=cutoff,
            left_title=f"{mode.upper()}{spd_tag} | t={step_idx*0.02:5.2f}s | {phase} | xy={xy_err[0].item():.3f}m",
            right_title=f"Policy Input: Head D435i Depth 64x64 (0.15-{cutoff:.1f}m)",
          )
        )

    done_mask = done_mask | dones

  if replay_path is not None:
    if not replay:
      raise ValueError("No non-terminal reference frames captured")
    replay_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(replay_path, **{
      key: torch.stack([frame[key] for frame in replay]).cpu().numpy() for key in replay[0]
    })
  if video_path is not None and frames:
    video_path.parent.mkdir(parents=True, exist_ok=True)
    media.write_video(str(video_path), frames, fps=video_fps)
    print(f"[INFO] Saved E2E Vision video ({len(frames)} frames): {video_path}")

  safe_steps = step_counts.clamp(min=1.0)
  if diagnostics_dir:
    action_term._release.observe_touchdown = None
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    has_s2_diag = s2_diag_steps > 0
    nan_vec = torch.full((num_envs,), float('nan'), device=device)
    events['s2_steps'] = s2_diag_steps
    events['s2_tbl_err_m'] = torch.where(has_s2_diag, s2_tbl_err_sum / s2_diag_steps.clamp(min=1.0), nan_vec)
    events['s2_b2t_xy_err_m'] = torch.where(
      has_s2_diag, s2_b2t_xy_err_sum / s2_diag_steps.clamp(min=1.0), nan_vec
    )
    events['s2_dz_err_m'] = torch.where(has_s2_diag, s2_dz_err_sum / s2_diag_steps.clamp(min=1.0), nan_vec)
    events['s2_act_mse'] = torch.where(has_s2_diag, s2_act_mse_sum / s2_diag_steps.clamp(min=1.0), nan_vec)
    events.update(placed=place_succ, retreated=retreat_succ, dropped=drop_mask)
    with (diagnostics_dir / f'{mode}_s{seed}.csv').open('w', newline='') as f:
      writer = csv.writer(f)
      writer.writerow(['env', *events])
      for i, row in enumerate(zip(*(v.tolist() for v in events.values()), strict=True)):
        writer.writerow([i, *row])
  valid_xy = torch.isfinite(min_xy_err)
  mean_xy = float(min_xy_err[valid_xy].mean().item()) if valid_xy.any() else float("nan")
  return {
    "lift_succ": float(lift_succ.float().mean().item()),
    "handoff_succ": float(handoff_succ.float().mean().item()),
    "enter_s2_succ": float(enter_s2_succ.float().mean().item()),
    "place_succ": float(place_succ.float().mean().item()),
    "retreat_succ": float(retreat_succ.float().mean().item()),
    "min_xy": mean_xy,
    "tbl_a_cnt": float((tbl_a_cnt / safe_steps).mean().item()),
    "tbl_b_cnt": float((tbl_b_cnt / safe_steps).mean().item()),
    "fell": float(fell_mask.float().mean().item()),
    "drop": float(drop_mask.float().mean().item()),
    "upper_qd_rms": float(torch.sqrt(upper_qd_sq_sum / safe_steps).mean().item()),
    "upper_qd_peak": float(upper_qd_peak.mean().item()),
    "upper_qdd_rms": float(torch.sqrt(upper_qdd_sq_sum / safe_steps).mean().item()),
    "upper_dq_tgt": float((upper_dq_tgt_sum / safe_steps).mean().item()),
  }


def main(cfg: EvalE2EVisionConfig) -> None:
  if cfg.morphmimic_pt_path is not None and not Path(cfg.morphmimic_pt_path).expanduser().is_file():
    raise FileNotFoundError(cfg.morphmimic_pt_path)
  if cfg.replay_path is not None and (
    not cfg.morphmimic_pt_path or cfg.replay_path.suffix != ".npz" or cfg.replay_path.exists()
  ):
    raise ValueError("Replay requires a MorphMimic base and a new .npz file")
  if cfg.replay_path is not None:
    # CPU/ONNX parity needs IEEE FP32 convolution references, not cuDNN TF32.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
  t_s1 = _load_rsl_rl_actor(cfg.skill1_teacher, obs_dim=182, action_dim=29, device=cfg.device)
  t_s2 = _load_rsl_rl_actor(cfg.skill2_teacher, obs_dim=190, action_dim=29, device=cfg.device)
  v_s1 = _load_vision_student(
    cfg.skill1_vision,
    proprio_dim=SKILL1_STUDENT_PROPRIO_DIM,
    priv_dim=SKILL1_PRIV_DIM,
    device=cfg.device,
  )
  v_s2 = _load_vision_student(
    cfg.skill2_vision,
    proprio_dim=SKILL2_STUDENT_PROPRIO_DIM,
    priv_dim=SKILL2_PRIV_DIM,
    device=cfg.device,
  )

  if cfg.replay_path is not None and any(v[1:3] != ("depth", 64) for v in (v_s1, v_s2)):
    raise ValueError("Capture expects two 64x64 depth Students")
  need_rgb = v_s1[1] in ("rgb", "rgbd") or v_s2[1] in ("rgb", "rgbd")
  image_size = v_s1[2]

  print(
    f"\n=== E2E Vision Copilot Evaluation "
    f"(num_envs={cfg.num_envs}, noise={cfg.human_noise_scale}, "
    f"speed=[{cfg.speed_scale_min:.2f},{cfg.speed_scale_max:.2f}], seed={cfg.seed}, "
    f"S1={v_s1[1]}, S2={v_s2[1]}) ==="
  )
  print(
    f"grasp_dwell_s={cfg.vision_grasp_dwell_s}, grasp_ramp_s={cfg.grasp_ramp_s}, "
    f"zero_privilege={cfg.zero_privilege}, handoff_m={cfg.handoff_min_lift_m}, "
    f"replay={cfg.replay_path}, "
    f"episode_s={cfg.episode_length_s}, depth={cfg.depth_noise}, "
    f"mount_m={cfg.mount_position_m}, mount_deg={cfg.mount_angle_deg}, "
    f"scene_variation={cfg.scene_variation}"
  )
  header = (
    f"{'Mode':<26} | {'LiftSuc':>7} | {'Handoff':>7} | {'EnterS2':>7} | "
    f"{'PlaceSuc':>8} | {'RetrSuc':>7} | {'MinXY(m)':>8} | {'TblACnt':>7} | "
    f"{'TblBCnt':>7} | {'Fell':>5} | {'Drop':>5}"
  )
  print(header)
  print("-" * len(header))

  modes: list[tuple[str, str, bool]] = (
    [("Vision Student E2E", "vision", True)]
    if cfg.vision_only
    else [
      ("Base Only (Delta a = 0)", "base", False),
      ("State Teacher E2E", "teacher", True),
      ("Vision Student E2E", "vision", True),
    ]
  )
  if cfg.include_hybrid_s2_teacher:
    modes.append(("S1 Vision + S2 Teacher", "s1_vision_s2_teacher", True))
  for label, mode, enabled in modes:
    vpath = (
      Path(cfg.video_dir) / f"{cfg.video_prefix}_{mode}_s{cfg.seed}.mp4"
      if cfg.record_video
      else None
    )
    env = _make_e2e_vision_env(
      cfg,
      copilot_enabled=enabled,
      image_size=image_size,
      need_rgb=need_rgb,
      record_video=cfg.record_video,
    )
    act_term = env.action_manager.get_term("body_residual")
    assert isinstance(act_term, ResidualTeleopE2EBodyAction)
    act_term.cfg.upper_ema = cfg.upper_ema
    act_term.cfg.lower_ema = cfg.lower_ema
    act_term.cfg.upper_max_vel_rad_s = cfg.upper_max_vel_rad_s
    act_term.cfg.lower_max_vel_rad_s = cfg.lower_max_vel_rad_s
    act_term.cfg.residual_ema = cfg.residual_ema
    if mode == "vision":
      act_term.cfg.use_vision_spatial_gate = cfg.zero_privilege or cfg.use_vision_spatial_gate
      act_term.cfg.use_vision_phase_handoff = cfg.zero_privilege or cfg.use_vision_phase_handoff
      act_term.cfg.use_vision_grasp_latch = cfg.zero_privilege or cfg.use_vision_grasp_latch
      act_term.cfg.use_vision_release_latch = cfg.zero_privilege or cfg.use_vision_release_latch
    cam = env.scene.sensors[G1_HEAD_CAM_NAME]
    assert isinstance(cam, CameraSensor)
    r = _eval_mode(
      env=env,
      cam_sensor=cam,
      mode=mode,
      t_s1=t_s1,
      t_s2=t_s2,
      v_s1=v_s1,
      v_s2=v_s2,
      seed=cfg.seed,
      device=cfg.device,
      video_path=vpath,
      video_fps=cfg.video_fps,
      depth_noise=cfg.depth_noise,
      diagnostics_dir=cfg.diagnostics_dir,
      replay_path=cfg.replay_path if mode == "vision" else None,
    )
    xy_s = f"{r['min_xy']:8.4f}" if r["min_xy"] == r["min_xy"] else "     nan"
    print(
      f"{label:<26} | {r['lift_succ']*100:6.1f}% | {r['handoff_succ']*100:6.1f}% | "
      f"{r['enter_s2_succ']*100:6.1f}% | {r['place_succ']*100:7.1f}% | "
      f"{r['retreat_succ']*100:6.1f}% | {xy_s} | {r['tbl_a_cnt']*100:6.2f}% | "
      f"{r['tbl_b_cnt']*100:6.2f}% | {r['fell']*100:4.1f}% | {r['drop']*100:4.1f}%"
    )
    print(
      f"  [VIGOR {mode}] upper_qd_rms={r['upper_qd_rms']:.3f} rad/s | "
      f"upper_qd_peak={r['upper_qd_peak']:.2f} rad/s | "
      f"upper_qdd_rms={r['upper_qdd_rms']:.2f} rad/s^2 | "
      f"mean_|dq_tgt|={r['upper_dq_tgt']:.4f} rad"
    )
    env.close()


if __name__ == "__main__":
  main(tyro.cli(EvalE2EVisionConfig))
