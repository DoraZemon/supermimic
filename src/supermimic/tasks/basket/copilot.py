"""Stage 2 Humanoid Residual Copilot components for G1 + Dex3-1 basket manipulation.

Implements:
  - ``FrozenStage1TeleopBase``: loads & freezes Stage 1 ``MultiEncoderAE`` (teleop slot)
    without requiring ``world_model.pt`` or ``MotionLoader``.
  - ``SyntheticHumanTeleopOperator``: 3-stage basket grasp-and-lift 21D teleop command
    generator with configurable position/orientation bias and low-frequency drift.
  - ``AutoGraspLatchController``: geometry-aligned + hysteresis-latched 1D Dex3-1
    right-hand grasp controller (left hand kept naturally open).
  - ``ResidualTeleopBodyAction`` / ``ResidualTeleopBodyActionCfg``: mjlab ActionTerm
    combining frozen Stage 1 base actions with bounded asymmetric Copilot residuals.
  - Stage 2 observations, spatial-gated minimal-intervention penalty, and diagnostics.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.nn as nn
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import KNEES_BENT_KEYFRAME
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  quat_from_angle_axis,
  quat_from_matrix,
  quat_inv,
  quat_mul,
)

from supermimic.models import _CudaGraphNormalization, build_mlp
from supermimic.tasks.task_spec import TeleopTaskCfg, build_teleop_goal_from_poses
from supermimic.utils.gencoord_helpers import rep_state_dim_from_num_joints

from .assets import (
  BODY_29_ACTUATOR_EXPRS,
  G1_BODY_ACTION_SCALE,
  RIGHT_HAND_CLOSED_TARGETS,
)
from .mdp import (
  TABLE_A_TOP_Z,
  _palm_and_handle_pose,
  lift_basket_reward,
  lift_hold_bonus,
)

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.sensor import ContactSensor

# Offset of ``right_palm_grasp`` site in ``right_wrist_yaw_link`` local frame (m).
RIGHT_PALM_OFFSET_IN_WRIST: tuple[float, float, float] = (0.125, 0.035, 0.0)

# Nominal left-wrist ready pose in pelvis frame (matches Stage 1 GOAL_MEAN).
DEFAULT_LEFT_WRIST_POS_B: tuple[float, float, float] = (0.071, 0.196, -0.046)
DEFAULT_LEFT_WRIST_QUAT_B: tuple[float, float, float, float] = (
  0.91635,
  0.10020,
  0.38571,
  0.03853,
)

# Nominal walk-in right-wrist pre-raise pose in pelvis frame (matches Stage 1
# GOAL_MEAN so the robot walks forward smoothly while raising the hand above Table A).
WALKIN_RIGHT_WRIST_START_POS_B: tuple[float, float, float] = (0.18, -0.22, 0.10)
WALKIN_RIGHT_WRIST_POS_B: tuple[float, float, float] = (0.28, -0.22, 0.32)
WALKIN_RIGHT_WRIST_QUAT_B: tuple[float, float, float, float] = (
  0.94106,
  0.32379,
  -0.02581,
  0.09427,
)

_LOWER_BODY_PATTERNS: tuple[str, ...] = (
  r".*_hip_.*_joint",
  r".*_knee_joint",
  r".*_ankle_.*_joint",
)


# ---------------------------------------------------------------------------
# 1. Frozen Stage 1 Teleop Base Loader
# ---------------------------------------------------------------------------


def _infer_mlp_hidden_dims(state_dict: dict[str, torch.Tensor], prefix: str) -> tuple[int, ...]:
  """Infer hidden layer widths of ``build_mlp`` from a saved ``state_dict``."""
  linear_weights: list[tuple[int, torch.Tensor]] = []
  pat = re.compile(rf"^{re.escape(prefix)}\.(\d+)\.weight$")
  for key, val in state_dict.items():
    m = pat.match(key)
    if m and val.ndim == 2:
      linear_weights.append((int(m.group(1)), val))
  if not linear_weights:
    raise ValueError(f"No linear weights found with prefix {prefix!r} in actor state_dict")
  linear_weights.sort(key=lambda item: item[0])
  return tuple(int(w.shape[0]) for _, w in linear_weights[:-1])


class FrozenStage1TeleopBase(nn.Module):
  """Frozen inference wrapper for Stage 1 ``MultiEncoderAE`` (teleop slot only).

  Loads ``obs_normalizer``, ``goal_normalizers.teleop``, ``encoders.teleop``, and
  ``decoder`` directly from ``actor.pt`` (+ optional ``runner_cfg.json``).
  Supports both ``proprio`` (93D) and ``rep_state`` (68D) Stage 1 actor_obs modes.
  """

  def __init__(
    self,
    obs_dim: int,
    goal_dim: int,
    action_dim: int,
    latent_dim: int,
    hidden_dims: tuple[int, ...],
    history_length: int,
    actor_obs_mode: Literal["proprio", "rep_state"],
    is_dummy: bool = False,
  ) -> None:
    super().__init__()
    self.obs_dim = obs_dim
    self.goal_dim = goal_dim
    self.action_dim = action_dim
    self.latent_dim = latent_dim
    self.history_length = history_length
    self.actor_obs_mode = actor_obs_mode
    self.is_dummy = is_dummy

    self.obs_normalizer = _CudaGraphNormalization(obs_dim)
    self.goal_normalizer = _CudaGraphNormalization(goal_dim)
    self.encoder = build_mlp(goal_dim, hidden_dims, output_dim=latent_dim)
    self.decoder = build_mlp(
      latent_dim + history_length * obs_dim,
      hidden_dims,
      output_dim=action_dim,
    )
    self.eval()
    for p in self.parameters():
      p.requires_grad_(False)

  @classmethod
  def make_dummy(
    cls,
    action_dim: int = 29,
    goal_dim: int = 21,
    history_length: int = 1,
    actor_obs_mode: Literal["proprio", "rep_state"] = "proprio",
    device: str | torch.device = "cpu",
  ) -> FrozenStage1TeleopBase:
    """Create a zero-output dummy base for CPU tests when no checkpoint is present."""
    obs_dim = (
      6 + 3 * action_dim
      if actor_obs_mode == "proprio"
      else rep_state_dim_from_num_joints(action_dim)
    )
    mod = cls(
      obs_dim=obs_dim,
      goal_dim=goal_dim,
      action_dim=action_dim,
      latent_dim=8,
      hidden_dims=(16,),
      history_length=history_length,
      actor_obs_mode=actor_obs_mode,
      is_dummy=True,
    )
    return mod.to(device)

  @classmethod
  def from_checkpoint_dir(
    cls,
    checkpoint_dir: str | Path,
    device: str | torch.device = "cpu",
  ) -> FrozenStage1TeleopBase:
    """Load and freeze the ``teleop`` encoder + shared decoder from Stage 1."""
    ckpt_dir = Path(os.path.expanduser(str(checkpoint_dir)))
    actor_path = ckpt_dir / "actor.pt"
    if not actor_path.exists():
      raise FileNotFoundError(f"Stage 1 actor checkpoint not found: {actor_path}")

    state_dict: dict[str, torch.Tensor] = torch.load(
      actor_path, map_location=device, weights_only=True
    )

    if "encoders.teleop.0.weight" not in state_dict:
      raise KeyError(
        f"Checkpoint {actor_path} does not contain a 'teleop' encoder "
        "(missing 'encoders.teleop.0.weight')."
      )

    obs_dim = int(state_dict["obs_normalizer._mean"].shape[-1])
    goal_dim = int(state_dict["goal_normalizers.teleop._mean"].shape[-1])
    enc_hidden = _infer_mlp_hidden_dims(state_dict, "encoders.teleop")
    # Last linear weight of encoder has shape (latent_dim, last_hidden)
    enc_last_idx = max(
      int(k.split(".")[2])
      for k in state_dict
      if k.startswith("encoders.teleop.") and k.endswith(".weight") and state_dict[k].ndim == 2
    )
    latent_dim = int(state_dict[f"encoders.teleop.{enc_last_idx}.weight"].shape[0])

    dec_in_dim = int(state_dict["decoder.0.weight"].shape[1])
    dec_last_idx = max(
      int(k.split(".")[1])
      for k in state_dict
      if k.startswith("decoder.") and k.endswith(".weight") and state_dict[k].ndim == 2
    )
    action_dim = int(state_dict[f"decoder.{dec_last_idx}.weight"].shape[0])

    hist_flat = dec_in_dim - latent_dim
    if hist_flat <= 0 or hist_flat % obs_dim != 0:
      raise ValueError(
        f"Cannot infer history_length: decoder_in={dec_in_dim}, "
        f"latent_dim={latent_dim}, obs_dim={obs_dim}"
      )
    history_length = hist_flat // obs_dim

    # Infer actor_obs_mode from runner_cfg.json if available, else from obs_dim.
    actor_obs_mode: Literal["proprio", "rep_state"]
    cfg_path = ckpt_dir / "runner_cfg.json"
    if cfg_path.exists():
      runner_cfg = json.loads(cfg_path.read_text())
      raw_mode = runner_cfg.get("actor_obs", None)
      if raw_mode in ("proprio", "rep_state"):
        actor_obs_mode = raw_mode
      else:
        actor_obs_mode = "proprio" if obs_dim == 6 + 3 * action_dim else "rep_state"
    else:
      actor_obs_mode = "proprio" if obs_dim == 6 + 3 * action_dim else "rep_state"

    mod = cls(
      obs_dim=obs_dim,
      goal_dim=goal_dim,
      action_dim=action_dim,
      latent_dim=latent_dim,
      hidden_dims=enc_hidden,
      history_length=history_length,
      actor_obs_mode=actor_obs_mode,
      is_dummy=False,
    ).to(device)

    sub_sd: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
      if k.startswith("obs_normalizer."):
        sub_sd[k] = v
      elif k.startswith("goal_normalizers.teleop."):
        sub_sd["goal_normalizer." + k[len("goal_normalizers.teleop.") :]] = v
      elif k.startswith("encoders.teleop."):
        sub_sd["encoder." + k[len("encoders.teleop.") :]] = v
      elif k.startswith("decoder."):
        sub_sd[k] = v

    mod.load_state_dict(sub_sd, strict=True)
    mod.eval()
    for p in mod.parameters():
      p.requires_grad_(False)
    return mod

  @torch.no_grad()
  def forward(self, history: torch.Tensor, teleop_goal: torch.Tensor) -> torch.Tensor:
    """Compute Stage 1 base action ``(B, action_dim)`` from history ``(B, H, obs_dim)``
    and 21D teleop goal ``(B, 21)``."""
    if self.is_dummy:
      return torch.zeros(
        history.shape[0], self.action_dim, device=history.device, dtype=history.dtype
      )
    goal_n = self.goal_normalizer(teleop_goal)
    z = torch.tanh(self.encoder(goal_n))
    hist_n = self.obs_normalizer(history)
    return self.decoder(torch.cat([z, hist_n.flatten(start_dim=1)], dim=-1))


# ---------------------------------------------------------------------------
# 2. Synthetic Noisy Human Teleop Operator (Parameter 1: Option A)
# ---------------------------------------------------------------------------


@dataclass
class SyntheticHumanCfg:
  """Configuration for the walk-in + grasp-and-lift noisy synthetic human operator."""

  # Walk-in stand-off geometry relative to basket handle in world XY (m)
  standoff_offset_x: float = 0.18
  """Pelvis +X offset from handle so handle aligns with robot's right shoulder."""
  standoff_offset_y: float = 0.52
  """Pelvis +Y offset from handle (puts pelvis ~0.37 m in front of Table A y=0,
  giving knees/shins clear margin from Table A's front rail at y=0.22 m)."""
  arrival_radius: float = 0.10
  """XY distance (m) to stand-off point that transitions from walk-in to descend."""
  min_walkin_s: float = 1.2
  """Minimum walk-in time (s) when starting far away so arm finishes raising first."""
  max_walkin_s: float = 4.5
  """Fallback timeout (s) to enter descend phase even if stand-off is not exact."""
  # Proportional walk-in velocity controller gains & limits (matches basket_teleop_rand5)
  walk_kp_xy: float = 0.9
  walk_kp_yaw: float = 1.2
  max_vx: float = 0.35
  max_vy: float = 0.15
  max_wz: float = 0.40
  # Manipulation phase timing (seconds after arrival at Table A)
  pregrasp_settle_s: float = 0.6
  descend_duration_s: float = 1.4
  # Smooth walk-in / arrival blending durations (prevents sudden velocity or wrist jumps)
  vel_ramp_in_s: float = 0.6
  vel_ema_alpha: float = 0.15
  wrist_raise_s: float = 1.0
  arrive_blend_s: float = 0.6
  # Waypoint heights relative to basket handle center (meters)
  pregrasp_height_offset: float = 0.10
  lift_height_offset: float = 0.15
  # Per-episode constant human bias (meters / radians)
  pos_bias_xy: float = 0.06
  pos_bias_z: float = 0.04
  ori_bias_rad: float = 0.25
  # Low-frequency hand-tremor drift (OU process)
  drift_std: float = 0.015
  drift_tau_s: float = 0.5
  # Global multiplier (set 0.0 for noise-free human evaluation)
  noise_scale: float = 1.0


class SyntheticHumanTeleopOperator:
  """Generates noisy 21D bimanual teleop commands for basket grasp-and-lift.

  Output layout matches Stage 1 ``TeleopTaskCfg``:
    ``[vx_b, vy_b, wz_b, l_pos_b(3), l_rot6d_b(6), r_pos_b(3), r_rot6d_b(6)]``
  """

  def __init__(
    self,
    cfg: SyntheticHumanCfg,
    num_envs: int,
    step_dt: float,
    device: str | torch.device,
  ) -> None:
    self.cfg = cfg
    self.num_envs = num_envs
    self.step_dt = step_dt
    self.device = torch.device(device)

    teleop_bounds = TeleopTaskCfg()
    self._wrist_lo = torch.tensor(
      [
        teleop_bounds.wrist_pos_x_range[0],
        teleop_bounds.wrist_pos_y_range[0],
        teleop_bounds.wrist_pos_z_range[0],
      ],
      device=self.device,
    )
    self._wrist_hi = torch.tensor(
      [
        teleop_bounds.wrist_pos_x_range[1],
        teleop_bounds.wrist_pos_y_range[1],
        teleop_bounds.wrist_pos_z_range[1],
      ],
      device=self.device,
    )

    self._palm_offset_w_local = torch.tensor(
      RIGHT_PALM_OFFSET_IN_WRIST, device=self.device
    )
    self._left_pos_b = torch.tensor(DEFAULT_LEFT_WRIST_POS_B, device=self.device)
    left_q = torch.tensor(DEFAULT_LEFT_WRIST_QUAT_B, device=self.device)
    self._left_quat_b = left_q / torch.norm(left_q)
    self._walkin_right_start_pos_b = torch.tensor(
      WALKIN_RIGHT_WRIST_START_POS_B, device=self.device
    )
    self._walkin_right_pos_b = torch.tensor(
      WALKIN_RIGHT_WRIST_POS_B, device=self.device
    )
    walkin_rq = torch.tensor(WALKIN_RIGHT_WRIST_QUAT_B, device=self.device)
    self._walkin_right_quat_b = walkin_rq / torch.norm(walkin_rq)

    self._elapsed_s = torch.zeros(num_envs, device=self.device)
    self._vel_b = torch.zeros(num_envs, 3, device=self.device)
    self._pos_bias = torch.zeros(num_envs, 3, device=self.device)
    self._ori_bias_quat = torch.zeros(num_envs, 4, device=self.device)
    self._ori_bias_quat[:, 0] = 1.0
    self._drift = torch.zeros(num_envs, 3, device=self.device)
    self._arrived = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
    self._arrive_s = torch.zeros(num_envs, device=self.device)
    self._lift_started = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
    self._lift_start_s = torch.zeros(num_envs, device=self.device)
    # Capture initial handle world position at reset so lift reference stays anchored
    # to the table height even as the basket rises.
    self._init_handle_pos_w = torch.zeros(num_envs, 3, device=self.device)
    self._has_init_handle = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
    self._last_goal = torch.zeros(num_envs, 21, device=self.device)

  @property
  def last_goal(self) -> torch.Tensor:
    return self._last_goal

  @property
  def init_handle_pos_w(self) -> torch.Tensor:
    return self._init_handle_pos_w

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    n = (
      self.num_envs
      if isinstance(env_ids, slice)
      else int(env_ids.numel())
    )
    if n == 0:
      return

    self._elapsed_s[env_ids] = 0.0
    self._vel_b[env_ids] = 0.0
    self._drift[env_ids] = 0.0
    self._arrived[env_ids] = False
    self._arrive_s[env_ids] = 0.0
    self._lift_started[env_ids] = False
    self._lift_start_s[env_ids] = 0.0
    self._has_init_handle[env_ids] = False

    scale = self.cfg.noise_scale
    pos_lo = torch.tensor(
      [-self.cfg.pos_bias_xy, -self.cfg.pos_bias_xy, -self.cfg.pos_bias_z],
      device=self.device,
    )
    pos_hi = -pos_lo
    u = torch.rand(n, 3, device=self.device)
    self._pos_bias[env_ids] = scale * (pos_lo + u * (pos_hi - pos_lo))

    if scale > 0.0 and self.cfg.ori_bias_rad > 0.0:
      axis = torch.randn(n, 3, device=self.device)
      axis = axis / torch.norm(axis, dim=-1, keepdim=True).clamp(min=1e-6)
      angle = (torch.rand(n, device=self.device) * 2.0 - 1.0) * (
        self.cfg.ori_bias_rad * scale
      )
      self._ori_bias_quat[env_ids] = quat_from_angle_axis(angle, axis)
    else:
      q_id = torch.zeros(n, 4, device=self.device)
      q_id[:, 0] = 1.0
      self._ori_bias_quat[env_ids] = q_id

  def _target_right_wrist_quat_w(
    self,
    pelvis_quat_w: torch.Tensor,
    basket_quat_w: torch.Tensor,
  ) -> torch.Tensor:
    """Construct an in-distribution right-wrist world orientation whose Dex3-1
    grip-hole axis (wrist +Z) aligns with the basket handle bar (basket ±Y) while
    staying strictly inside Stage 1's trained ``basket_teleop_rand5`` wrist range:
      X_b_x > 0.37 (forearm points forward),
      Z_b_z > 0.31 (grip-hole axis stays tilted upward),
      Z_b_x in [-0.58, +0.79], Z_b_y in [-0.94, +0.15].
    """
    bsz = pelvis_quat_w.shape[0]
    x_local = torch.zeros(bsz, 3, device=self.device)
    x_local[:, 0] = 1.0
    y_local = torch.zeros(bsz, 3, device=self.device)
    y_local[:, 1] = 1.0
    world_up = torch.zeros(bsz, 3, device=self.device)
    world_up[:, 2] = 1.0

    pelvis_fwd_w = quat_apply(pelvis_quat_w, x_local)
    pelvis_left_w = quat_apply(pelvis_quat_w, y_local)
    pelvis_right_w = -pelvis_left_w
    handle_axis_w = quat_apply(basket_quat_w, y_local)

    # Orient handle direction toward (+pelvis_fwd + pelvis_right) so Z_b_x >= 0
    # and Z_b_y <= 0, matching Stage 1's right-hand anatomical roll range.
    ref_dir = pelvis_fwd_w + pelvis_right_w
    sign = torch.where(
      (handle_axis_w * ref_dir).sum(dim=-1, keepdim=True) >= 0.0, 1.0, -1.0
    )
    h_dir = sign * handle_axis_w
    h_dir = h_dir / torch.norm(h_dir, dim=-1, keepdim=True).clamp(min=1e-6)

    # Blend handle axis with +world_up (~27 deg tilt): keeps |dot(palm_z, handle_y)|
    # ≈ 0.89 > 0.85 while guaranteeing Z_b_z ≈ 0.45 > 0.31 (in-distribution for Stage 1).
    z_axis = 0.89 * h_dir + 0.45 * world_up
    z_axis = z_axis / torch.norm(z_axis, dim=-1, keepdim=True).clamp(min=1e-6)

    # Point forearm (+X) forward and slightly inward (+pelvis_fwd + 0.6*pelvis_left),
    # projected orthogonal to z_axis so X_b_x stays positive (> 0.4).
    x_des = pelvis_fwd_w + 0.65 * pelvis_left_w
    x_proj = x_des - (x_des * z_axis).sum(dim=-1, keepdim=True) * z_axis
    x_norm = torch.norm(x_proj, dim=-1, keepdim=True)
    fallback_x = torch.cross(world_up, z_axis, dim=-1)
    fallback_x = fallback_x / torch.norm(fallback_x, dim=-1, keepdim=True).clamp(
      min=1e-6
    )
    x_axis = torch.where(x_norm > 1e-4, x_proj / x_norm.clamp(min=1e-4), fallback_x)
    y_axis = torch.cross(z_axis, x_axis, dim=-1)
    y_axis = y_axis / torch.norm(y_axis, dim=-1, keepdim=True).clamp(min=1e-6)
    x_axis = torch.cross(y_axis, z_axis, dim=-1)

    rot_mat = torch.stack([x_axis, y_axis, z_axis], dim=-1)  # (B, 3, 3)
    return quat_from_matrix(rot_mat)

  def step(
    self,
    pelvis_pos_w: torch.Tensor,
    pelvis_quat_w: torch.Tensor,
    handle_pos_w: torch.Tensor,
    basket_quat_w: torch.Tensor,
    grasp_latched: torch.Tensor,
  ) -> torch.Tensor:
    """Advance operator state by one control step and return 21D teleop goal."""
    # Capture initial handle position on first step after reset
    uninit = ~self._has_init_handle
    if uninit.any():
      self._init_handle_pos_w[uninit] = handle_pos_w[uninit]
      self._has_init_handle[uninit] = True

    # Update low-frequency OU hand-tremor drift
    if self.cfg.noise_scale > 0.0 and self.cfg.drift_std > 0.0:
      tau = max(self.cfg.drift_tau_s, self.step_dt)
      alpha_ou = self.step_dt / tau
      sigma = self.cfg.drift_std * self.cfg.noise_scale * ((2.0 * alpha_ou) ** 0.5)
      self._drift = (1.0 - alpha_ou) * self._drift + sigma * torch.randn_like(
        self._drift
      )
      max_drift = 2.0 * self.cfg.drift_std * self.cfg.noise_scale
      self._drift = torch.clamp(self._drift, -max_drift, max_drift)

    # 1. Walk-in navigation toward stand-off pose in front of Table A while raising hand.
    pelvis_quat_inv = quat_inv(pelvis_quat_w)
    standoff_w = pelvis_pos_w.clone()
    standoff_w[:, 0] = self._init_handle_pos_w[:, 0] + self.cfg.standoff_offset_x
    standoff_w[:, 1] = self._init_handle_pos_w[:, 1] + self.cfg.standoff_offset_y
    err_w = standoff_w - pelvis_pos_w
    dist_xy = torch.hypot(err_w[:, 0], err_w[:, 1])

    arrived_now = (
      (dist_xy <= self.cfg.arrival_radius)
      | (self._elapsed_s >= self.cfg.max_walkin_s)
      | grasp_latched
    )
    newly_arrived = arrived_now & (~self._arrived)
    if newly_arrived.any():
      self._arrived[newly_arrived] = True
      self._arrive_s[newly_arrived] = self._elapsed_s[newly_arrived]

    # Body-frame proportional walk-in velocity command (zero once arrived).
    err_b = quat_apply(pelvis_quat_inv, err_w)
    x_local = torch.zeros_like(pelvis_pos_w)
    x_local[:, 0] = 1.0
    pelvis_fwd_w = quat_apply(pelvis_quat_w, x_local)
    cur_yaw = torch.atan2(pelvis_fwd_w[:, 1], pelvis_fwd_w[:, 0])
    target_yaw = -0.5 * torch.pi  # Facing Table A (-Y)
    err_yaw = torch.atan2(
      torch.sin(target_yaw - cur_yaw), torch.cos(target_yaw - cur_yaw)
    )

    vx_b = torch.clamp(self.cfg.walk_kp_xy * err_b[:, 0], -0.15, self.cfg.max_vx)
    vy_b = torch.clamp(
      self.cfg.walk_kp_xy * err_b[:, 1], -self.cfg.max_vy, self.cfg.max_vy
    )
    wz_b = torch.clamp(
      self.cfg.walk_kp_yaw * err_yaw, -self.cfg.max_wz, self.cfg.max_wz
    )
    # Smoothly ramp velocity in at t=0, decelerate approaching standoff, and EMA-filter
    # so the humanoid never experiences a sudden step discontinuity in walk-in velocity.
    ramp_in = torch.clamp(
      self._elapsed_s / max(self.cfg.vel_ramp_in_s, self.step_dt), 0.0, 1.0
    )
    decel_span = max(self.cfg.arrival_radius, 0.15)
    decel = torch.clamp(
      (dist_xy - 0.5 * self.cfg.arrival_radius) / decel_span, 0.0, 1.0
    )
    walk_vel_b = torch.stack([vx_b, vy_b, wz_b], dim=-1) * (ramp_in * decel).unsqueeze(
      -1
    )
    target_vel_b = torch.where(
      self._arrived.unsqueeze(-1), torch.zeros_like(walk_vel_b), walk_vel_b
    )
    ema = float(self.cfg.vel_ema_alpha)
    self._vel_b = (1.0 - ema) * self._vel_b + ema * target_vel_b
    vel_b = self._vel_b

    # 2. Post-arrival manipulation phases: pregrasp settle -> descend -> lift.
    t_since_arrive = torch.clamp(self._elapsed_s - self._arrive_s, min=0.0)
    t_descend_end = self.cfg.pregrasp_settle_s + self.cfg.descend_duration_s
    should_lift = grasp_latched | (self._arrived & (t_since_arrive >= t_descend_end))
    newly_lifting = should_lift & (~self._lift_started)
    if newly_lifting.any():
      self._lift_started[newly_lifting] = True
      self._lift_start_s[newly_lifting] = self._elapsed_s[newly_lifting]

    base_handle_w = torch.where(
      self._lift_started.unsqueeze(-1), self._init_handle_pos_w, handle_pos_w
    )
    pregrasp_z = torch.full_like(self._elapsed_s, self.cfg.pregrasp_height_offset)
    descend_frac = torch.clamp(
      (t_since_arrive - self.cfg.pregrasp_settle_s)
      / max(self.cfg.descend_duration_s, 1e-3),
      0.0,
      1.0,
    )
    z_offset = pregrasp_z * (1.0 - descend_frac)
    lift_frac = torch.clamp((self._elapsed_s - self._lift_start_s) / 1.5, 0.0, 1.0)
    z_offset = torch.where(
      self._lift_started, lift_frac * self.cfg.lift_height_offset, z_offset
    )

    target_palm_w = base_handle_w.clone()
    target_palm_w[:, 2] = target_palm_w[:, 2] + z_offset

    # Desired right wrist orientation in world frame (+ per-episode orientation noise)
    clean_rw_quat_w = self._target_right_wrist_quat_w(pelvis_quat_w, basket_quat_w)
    noisy_rw_quat_w = quat_mul(self._ori_bias_quat, clean_rw_quat_w)

    # Convert target palm position -> target right wrist position + human noise.
    palm_offset_w = quat_apply(
      noisy_rw_quat_w, self._palm_offset_w_local.unsqueeze(0).expand(self.num_envs, -1)
    )
    target_rw_pos_w = target_palm_w - palm_offset_w + self._pos_bias + self._drift
    manip_right_pos_b = quat_apply(pelvis_quat_inv, target_rw_pos_w - pelvis_pos_w)

    # During walk-in, smoothly raise the right wrist from a relaxed carry pose up to
    # the pre-raise pose (Stage 1 GOAL_MEAN), then blend smoothly into the manipulation
    # target over ``arrive_blend_s`` once arrived (no discontinuous jump).
    raise_frac = torch.clamp(
      self._elapsed_s / max(self.cfg.wrist_raise_s, self.step_dt), 0.0, 1.0
    ).unsqueeze(-1)
    walkin_start = self._walkin_right_start_pos_b.unsqueeze(0).expand(self.num_envs, -1)
    walkin_end = self._walkin_right_pos_b.unsqueeze(0).expand(self.num_envs, -1)
    walkin_pos_b = (1.0 - raise_frac) * walkin_start + raise_frac * walkin_end
    walkin_quat_b = self._walkin_right_quat_b.unsqueeze(0).expand(self.num_envs, -1)

    arrive_blend = torch.where(
      self._arrived,
      torch.clamp(
        t_since_arrive / max(self.cfg.arrive_blend_s, self.step_dt), 0.0, 1.0
      ),
      torch.zeros_like(t_since_arrive),
    ).unsqueeze(-1)
    right_pos_b = (1.0 - arrive_blend) * walkin_pos_b + arrive_blend * manip_right_pos_b
    right_pos_b = torch.clamp(right_pos_b, self._wrist_lo, self._wrist_hi)

    manip_right_quat_b = quat_mul(pelvis_quat_inv, noisy_rw_quat_w)
    # Shortest-path quaternion blend (nlerp) from walkin_quat_b -> manip_right_quat_b
    q_dot = (walkin_quat_b * manip_right_quat_b).sum(dim=-1, keepdim=True)
    manip_q_aligned = torch.where(q_dot < 0.0, -manip_right_quat_b, manip_right_quat_b)
    right_quat_b = (1.0 - arrive_blend) * walkin_quat_b + arrive_blend * manip_q_aligned
    right_quat_b = right_quat_b / torch.norm(right_quat_b, dim=-1, keepdim=True).clamp(
      min=1e-6
    )

    left_pos_b = self._left_pos_b.unsqueeze(0).expand(self.num_envs, -1)
    left_quat_b = self._left_quat_b.unsqueeze(0).expand(self.num_envs, -1)

    goal = build_teleop_goal_from_poses(
      vel_b=vel_b,
      left_pos_b=left_pos_b,
      left_quat_b=left_quat_b,
      right_pos_b=right_pos_b,
      right_quat_b=right_quat_b,
    )
    self._last_goal = goal
    self._elapsed_s = self._elapsed_s + self.step_dt
    return goal


# ---------------------------------------------------------------------------
# 3. Geometry-Aligned + Hysteresis-Latched Grasp Controller (Parameter 3: Option B)
# ---------------------------------------------------------------------------


@dataclass
class AutoGraspLatchCfg:
  """Configuration for automatic Dex3-1 right-hand grasp trigger with hysteresis."""

  close_dist: float = 0.045
  """Palm-to-handle distance (m) below which grasp can trigger."""
  min_alignment: float = 0.85
  """Minimum |dot(palm +Z, handle +Y)| required to trigger grasp (~31.8 deg)."""
  release_dist: float = 0.10
  """Distance (m) above which a latched grasp resets to open (hysteresis)."""
  ramp_time_s: float = 0.20
  """Duration (s) to smoothly ramp finger closure between 0 and 1."""
  require_through_arch: bool = True
  """Require BOTH index & middle fingers to pass through the hollow arch opening
  on the opposite side of the handle bar from the thumb before latching."""
  arch_half_width_y: float = 0.065
  """Half-width (m) along basket Y within which both fingers must sit inside the arch."""
  min_finger_through_x: float = 0.015
  """Minimum |x_rel| (m) past the handle bar center for both fingers."""
  max_finger_z: float = 0.035
  """Maximum z_rel (m) above the handle top bar so fingers are through, not over, it."""


class AutoGraspLatchController:
  """Automatic Dex3-1 right-hand grasp controller (left hand stays open)."""

  def __init__(
    self,
    cfg: AutoGraspLatchCfg,
    robot: Entity,
    num_envs: int,
    step_dt: float,
    device: str | torch.device,
  ) -> None:
    self.cfg = cfg
    self.num_envs = num_envs
    self.step_dt = step_dt
    self.device = torch.device(device)
    self._robot = robot

    rh_names = list(RIGHT_HAND_CLOSED_TARGETS.keys())
    rh_ids, resolved_rh = robot.find_joints_by_actuator_names(rh_names)
    self._rh_joint_ids = torch.tensor(rh_ids, device=self.device, dtype=torch.long)
    self._rh_closed_targets = torch.tensor(
      [RIGHT_HAND_CLOSED_TARGETS[n] for n in resolved_rh],
      device=self.device,
      dtype=torch.float32,
    )

    lh_ids, _ = robot.find_joints_by_actuator_names((r"left_hand_.*_joint",))
    self._lh_joint_ids = torch.tensor(lh_ids, device=self.device, dtype=torch.long)
    self._lh_open_targets = torch.zeros(
      num_envs, len(lh_ids), device=self.device, dtype=torch.float32
    )

    self._latched = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
    self._through_arch = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
    self._gripper_cmd = torch.zeros(num_envs, 1, device=self.device)

  @property
  def latched(self) -> torch.Tensor:
    return self._latched

  @property
  def through_arch(self) -> torch.Tensor:
    return self._through_arch

  @property
  def gripper_cmd(self) -> torch.Tensor:
    return self._gripper_cmd

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._latched[env_ids] = False
    self._through_arch[env_ids] = False
    self._gripper_cmd[env_ids] = 0.0

  def update_and_apply(
    self,
    palm_pos_w: torch.Tensor,
    palm_quat_w: torch.Tensor,
    handle_pos_w: torch.Tensor,
    basket_quat_w: torch.Tensor,
    index_pos_w: torch.Tensor | None = None,
    middle_pos_w: torch.Tensor | None = None,
    thumb_pos_w: torch.Tensor | None = None,
  ) -> None:
    dist = torch.norm(handle_pos_w - palm_pos_w, dim=-1)

    z_local = torch.zeros_like(palm_pos_w)
    z_local[:, 2] = 1.0
    y_local = torch.zeros_like(palm_pos_w)
    y_local[:, 1] = 1.0
    palm_z_w = quat_apply(palm_quat_w, z_local)
    handle_y_w = quat_apply(basket_quat_w, y_local)
    alignment = torch.abs(torch.sum(palm_z_w * handle_y_w, dim=-1))

    if (
      self.cfg.require_through_arch
      and index_pos_w is not None
      and middle_pos_w is not None
      and thumb_pos_w is not None
    ):
      idx_rel = quat_apply_inverse(basket_quat_w, index_pos_w - handle_pos_w)
      mid_rel = quat_apply_inverse(basket_quat_w, middle_pos_w - handle_pos_w)
      thb_rel = quat_apply_inverse(basket_quat_w, thumb_pos_w - handle_pos_w)

      both_in_arch_y = (idx_rel[:, 1].abs() < self.cfg.arch_half_width_y) & (
        mid_rel[:, 1].abs() < self.cfg.arch_half_width_y
      )
      same_side_x = (
        (idx_rel[:, 0] * mid_rel[:, 0] > 0.0)
        & (idx_rel[:, 0].abs() > self.cfg.min_finger_through_x)
        & (mid_rel[:, 0].abs() > self.cfg.min_finger_through_x)
      )
      fingers_mean_x = 0.5 * (idx_rel[:, 0] + mid_rel[:, 0])
      thumb_opposes_x = (thb_rel[:, 0] * fingers_mean_x) < 0.0
      below_bar_z = (idx_rel[:, 2] < self.cfg.max_finger_z) & (
        mid_rel[:, 2] < self.cfg.max_finger_z
      )
      through_arch = both_in_arch_y & same_side_x & thumb_opposes_x & below_bar_z
      self._through_arch[:] = through_arch
    else:
      through_arch = torch.ones_like(dist, dtype=torch.bool)
      self._through_arch[:] = through_arch

    trigger = (
      (dist < self.cfg.close_dist)
      & (alignment > self.cfg.min_alignment)
      & through_arch
    )
    release = dist > self.cfg.release_dist
    self._latched = (self._latched | trigger) & (~release)

    target = self._latched.float().unsqueeze(-1)
    max_delta = self.step_dt / max(self.cfg.ramp_time_s, self.step_dt)
    delta = torch.clamp(target - self._gripper_cmd, -max_delta, max_delta)
    self._gripper_cmd = torch.clamp(self._gripper_cmd + delta, 0.0, 1.0)

    rh_targets = self._gripper_cmd * self._rh_closed_targets.unsqueeze(0)
    self._robot.set_joint_position_target(rh_targets, joint_ids=self._rh_joint_ids)
    if len(self._lh_joint_ids) > 0:
      self._robot.set_joint_position_target(
        self._lh_open_targets, joint_ids=self._lh_joint_ids
      )


# ---------------------------------------------------------------------------
# 4. ResidualTeleopBodyAction (mjlab ActionTerm)
# ---------------------------------------------------------------------------


def _resolve_stage1_default_joint_pos(
  joint_names: tuple[str, ...] | list[str],
  device: torch.device,
) -> torch.Tensor:
  """Resolve Stage 1 ``KNEES_BENT_KEYFRAME`` default joint positions in exact order."""
  defaults = torch.zeros(len(joint_names), device=device, dtype=torch.float32)
  for idx, name in enumerate(joint_names):
    for pattern, val in KNEES_BENT_KEYFRAME.joint_pos.items():
      if re.fullmatch(pattern, name):
        defaults[idx] = float(val)
        break
  return defaults


def _resolve_action_scales(
  joint_names: tuple[str, ...] | list[str],
  device: torch.device,
) -> torch.Tensor:
  """Resolve ``G1_BODY_ACTION_SCALE`` for the 29 body joints in exact order."""
  scales = torch.ones(len(joint_names), device=device, dtype=torch.float32)
  for idx, name in enumerate(joint_names):
    for pattern, val in G1_BODY_ACTION_SCALE.items():
      if re.fullmatch(pattern, name):
        scales[idx] = float(val)
        break
  return scales


def _resolve_asymmetric_alpha(
  joint_names: tuple[str, ...] | list[str],
  alpha_upper: float,
  alpha_lower: float,
  device: torch.device,
) -> torch.Tensor:
  """Build per-joint residual bound vector ``alpha`` (upper+waist vs. legs)."""
  alphas = torch.full(
    (len(joint_names),), alpha_upper, device=device, dtype=torch.float32
  )
  for idx, name in enumerate(joint_names):
    if any(re.fullmatch(pat, name) for pat in _LOWER_BODY_PATTERNS):
      alphas[idx] = alpha_lower
  return alphas


@dataclass(kw_only=True)
class ResidualTeleopBodyActionCfg(ActionTermCfg):
  """Config for Stage 2 frozen-base + bounded-residual ActionTerm."""

  entity_name: str = "robot"
  basket_name: str = "basket"
  palm_site_name: str = "right_palm_grasp"
  handle_site_name: str = "basket_handle_center"
  stage1_checkpoint_dir: str | None = None
  """Path to Stage 1 checkpoint dir containing ``actor.pt``. If None, checks
  ``SUPERMIMIC_STAGE1_CKPT`` env var; if still unset, uses a zero-output dummy base."""
  alpha_upper: float = 0.35
  """Residual tanh bound for arms + waist (17 DoF)."""
  alpha_lower: float = 0.10
  """Residual tanh bound for legs (12 DoF)."""
  gate_dist_on: float = 0.30
  """Palm-to-handle distance (m) below which Copilot reaches full gain (1.0)."""
  gate_dist_off: float = 0.45
  """Palm-to-handle distance (m) above which Copilot residual is muted (0.0)."""
  copilot_enabled: bool = True
  """Set False for Base-Only (``Delta a = 0``) ablation."""
  human_cfg: SyntheticHumanCfg = field(default_factory=SyntheticHumanCfg)
  grasp_cfg: AutoGraspLatchCfg = field(default_factory=AutoGraspLatchCfg)

  def build(self, env: ManagerBasedRlEnv) -> ResidualTeleopBodyAction:
    return ResidualTeleopBodyAction(self, env)


class ResidualTeleopBodyAction(ActionTerm):
  """29-DoF Residual Copilot ActionTerm wrapping frozen Stage 1 teleop base.

  Outputs:
    ``a_body = a_base(history, u_human) + alpha * tanh(Delta_a_copilot)``
    ``q_target = default_joint_pos_stage1 + action_scale * a_body``

  Also drives ``AutoGraspLatchController`` for the Dex3-1 right hand so the
  Copilot action space stays purely 29D body residual.
  """

  cfg: ResidualTeleopBodyActionCfg
  _entity: Entity

  def __init__(self, cfg: ResidualTeleopBodyActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self._action_dim = 29

    # Resolve 29 body joints in exact Stage 1 order
    body_ids, body_names = self._entity.find_joints_by_actuator_names(
      BODY_29_ACTUATOR_EXPRS
    )
    if len(body_ids) != 29:
      raise ValueError(f"Expected 29 body joints, found {len(body_ids)}: {body_names}")
    self._body_joint_ids = torch.tensor(body_ids, device=self.device, dtype=torch.long)
    self._body_joint_names = tuple(body_names)
    leg_ids = [
      jid
      for jid, name in zip(body_ids, body_names, strict=True)
      if any(re.fullmatch(pat, name) for pat in _LOWER_BODY_PATTERNS)
    ]
    self._leg_joint_ids = torch.tensor(leg_ids, device=self.device, dtype=torch.long)

    self._default_joint_pos_s1 = _resolve_stage1_default_joint_pos(
      self._body_joint_names, self.device
    )
    self._action_scale = _resolve_action_scales(self._body_joint_names, self.device)
    self._alpha = _resolve_asymmetric_alpha(
      self._body_joint_names, cfg.alpha_upper, cfg.alpha_lower, self.device
    )

    # Resolve site & body indices for human operator + auto grasp
    self._pelvis_body_id = self._entity.body_names.index("pelvis")
    self._palm_site_id = self._entity.site_names.index(cfg.palm_site_name)
    self._index_body_id = self._entity.body_names.index("right_hand_index_1_link")
    self._middle_body_id = self._entity.body_names.index("right_hand_middle_1_link")
    self._thumb_body_id = self._entity.body_names.index("right_hand_thumb_2_link")
    self._basket: Entity = env.scene[cfg.basket_name]
    self._handle_site_id = self._basket.site_names.index(cfg.handle_site_name)

    # Load frozen Stage 1 base
    ckpt_dir = cfg.stage1_checkpoint_dir or os.environ.get("SUPERMIMIC_STAGE1_CKPT")
    if ckpt_dir:
      self._base = FrozenStage1TeleopBase.from_checkpoint_dir(
        ckpt_dir, device=self.device
      )
    else:
      self._base = FrozenStage1TeleopBase.make_dummy(
        action_dim=29, goal_dim=21, history_length=1, device=self.device
      )

    # Synthetic human operator & auto grasp controller
    self._human = SyntheticHumanTeleopOperator(
      cfg=cfg.human_cfg,
      num_envs=self.num_envs,
      step_dt=env.step_dt,
      device=self.device,
    )
    # apply_actions runs once per physics substep, including the finger ramp.
    self._grasp = AutoGraspLatchController(
      cfg=cfg.grasp_cfg,
      robot=self._entity,
      num_envs=self.num_envs,
      step_dt=env.physics_dt,
      device=self.device,
    )

    # Buffers
    self._raw_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._tanh_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._activation_gate = torch.zeros(self.num_envs, 1, device=self.device)
    self._prev_residual_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._residual_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._base_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._total_actions = torch.zeros(self.num_envs, 29, device=self.device)

    self._history = torch.zeros(
      self.num_envs,
      self._base.history_length,
      self._base.obs_dim,
      device=self.device,
    )
    self._history_needs_init = torch.ones(
      self.num_envs, dtype=torch.bool, device=self.device
    )

  # --- Public properties for observations, rewards, metrics, and evaluation ---

  @property
  def action_dim(self) -> int:
    return self._action_dim

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw_actions

  @property
  def tanh_action(self) -> torch.Tensor:
    return self._tanh_actions

  @property
  def residual_action(self) -> torch.Tensor:
    return self._residual_actions

  @property
  def prev_residual_action(self) -> torch.Tensor:
    return self._prev_residual_actions

  @property
  def activation_gate(self) -> torch.Tensor:
    return self._activation_gate

  @property
  def through_arch(self) -> torch.Tensor:
    return self._grasp.through_arch

  @property
  def base_action(self) -> torch.Tensor:
    return self._base_actions

  @property
  def total_action(self) -> torch.Tensor:
    return self._total_actions

  @property
  def human_goal(self) -> torch.Tensor:
    return self._human.last_goal

  @property
  def gripper_cmd(self) -> torch.Tensor:
    return self._grasp.gripper_cmd

  @property
  def grasp_latched(self) -> torch.Tensor:
    return self._grasp.latched

  @property
  def alpha(self) -> torch.Tensor:
    return self._alpha

  @property
  def stage1_base(self) -> FrozenStage1TeleopBase:
    return self._base

  # --- Stage 1 observation assembly ---

  def _build_stage1_obs_frame(self) -> torch.Tensor:
    """Assemble one frame of Stage 1 actor obs (``proprio`` or ``rep_state``)."""
    robot = self._entity
    q29 = robot.data.joint_pos[:, self._body_joint_ids]
    v29 = robot.data.joint_vel[:, self._body_joint_ids]

    if self._base.actor_obs_mode == "proprio":
      proj_g = robot.data.projected_gravity_b
      ang_vel_b = robot.data.root_link_ang_vel_b
      q_rel = q29 - self._default_joint_pos_s1.unsqueeze(0)
      return torch.cat([proj_g, ang_vel_b, q_rel, v29, self._base_actions], dim=-1)

    # gencoord rep_state: [z(1), g_b(3), v_b(3), w_b(3), qj(29), vj(29)]
    root_z = robot.data.root_link_pos_w[:, 2:3]
    proj_g = robot.data.projected_gravity_b
    lin_vel_b = robot.data.root_link_lin_vel_b
    ang_vel_b = robot.data.root_link_ang_vel_b
    return torch.cat([root_z, proj_g, lin_vel_b, ang_vel_b, q29, v29], dim=-1)

  def _update_history(self, obs_frame: torch.Tensor) -> None:
    if self._history_needs_init.any():
      idx = self._history_needs_init
      self._history[idx] = obs_frame[idx].unsqueeze(1).expand(
        -1, self._base.history_length, -1
      )
      self._history_needs_init[idx] = False
    if self._base.history_length > 1:
      self._history = torch.roll(self._history, shifts=-1, dims=1)
    self._history[:, -1] = obs_frame

  # --- ActionTerm lifecycle ---

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._raw_actions[env_ids] = 0.0
    self._tanh_actions[env_ids] = 0.0
    self._activation_gate[env_ids] = 0.0
    self._prev_residual_actions[env_ids] = 0.0
    self._residual_actions[env_ids] = 0.0
    self._base_actions[env_ids] = 0.0
    self._total_actions[env_ids] = 0.0
    self._history_needs_init[env_ids] = True
    self._human.reset(env_ids)
    self._grasp.reset(env_ids)

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw_actions[:] = actions
    self._prev_residual_actions[:] = self._residual_actions
    pelvis_pos_w = self._entity.data.body_link_pos_w[:, self._pelvis_body_id]
    pelvis_quat_w = self._entity.data.body_link_quat_w[:, self._pelvis_body_id]
    palm_pos_w = self._entity.data.site_pos_w[:, self._palm_site_id]
    handle_pos_w = self._basket.data.site_pos_w[:, self._handle_site_id]
    basket_quat_w = self._basket.data.root_link_quat_w

    # Smooth spatial activation gate: strictly 0 during walk-in (dist >= gate_dist_off),
    # ramps smoothly to 1 within [gate_dist_on, gate_dist_off], and stays 1 while latched.
    dist = torch.norm(handle_pos_w - palm_pos_w, dim=-1)
    span = self.cfg.gate_dist_off - self.cfg.gate_dist_on
    if span > 1e-6:
      gate = torch.clamp((self.cfg.gate_dist_off - dist) / span, 0.0, 1.0)
    else:
      gate = (dist <= self.cfg.gate_dist_off).float()
    gate = torch.where(self._grasp.latched, torch.ones_like(gate), gate)

    if self.cfg.copilot_enabled:
      self._activation_gate[:] = gate.unsqueeze(-1)
      self._tanh_actions[:] = torch.tanh(actions)
      self._residual_actions[:] = (
        self._activation_gate * self._alpha.unsqueeze(0) * self._tanh_actions
      )
    else:
      self._activation_gate.zero_()
      self._tanh_actions.zero_()
      self._residual_actions.zero_()

    # Query synthetic human 21D teleop command
    human_goal = self._human.step(
      pelvis_pos_w=pelvis_pos_w,
      pelvis_quat_w=pelvis_quat_w,
      handle_pos_w=handle_pos_w,
      basket_quat_w=basket_quat_w,
      grasp_latched=self._grasp.latched,
    )

    # Assemble Stage 1 obs history and run frozen base policy
    obs_frame = self._build_stage1_obs_frame()
    self._update_history(obs_frame)
    self._base_actions[:] = self._base(self._history, human_goal)
    self._total_actions[:] = self._base_actions + self._residual_actions

  def apply_actions(self) -> None:
    # Apply combined 29-DoF body position targets
    q_target = (
      self._default_joint_pos_s1.unsqueeze(0)
      + self._action_scale.unsqueeze(0) * self._total_actions
    )
    self._entity.set_joint_position_target(q_target, joint_ids=self._body_joint_ids)

    # Update & apply auto-grasp Dex3-1 right-hand switch (requires both index & middle
    # fingers through the hollow arch opening opposite the thumb before latching).
    palm_pos_w = self._entity.data.site_pos_w[:, self._palm_site_id]
    palm_quat_w = self._entity.data.site_quat_w[:, self._palm_site_id]
    index_pos_w = self._entity.data.body_link_pos_w[:, self._index_body_id]
    middle_pos_w = self._entity.data.body_link_pos_w[:, self._middle_body_id]
    thumb_pos_w = self._entity.data.body_link_pos_w[:, self._thumb_body_id]
    handle_pos_w = self._basket.data.site_pos_w[:, self._handle_site_id]
    basket_quat_w = self._basket.data.root_link_quat_w
    self._grasp.update_and_apply(
      palm_pos_w=palm_pos_w,
      palm_quat_w=palm_quat_w,
      handle_pos_w=handle_pos_w,
      basket_quat_w=basket_quat_w,
      index_pos_w=index_pos_w,
      middle_pos_w=middle_pos_w,
      thumb_pos_w=thumb_pos_w,
    )


# ---------------------------------------------------------------------------
# 5. Stage 2 Observations, Rewards & Metrics
# ---------------------------------------------------------------------------


def _get_copilot_term(
  env: ManagerBasedRlEnv, action_name: str = "body_residual"
) -> Any:
  term = env.action_manager.get_term(action_name)
  if not hasattr(term, "residual_action") or not hasattr(term, "activation_gate"):
    raise TypeError(
      f"Action term {action_name!r} ({type(term).__name__}) does not implement the "
      "Residual Copilot interface."
    )
  return term


def human_teleop_goal_obs(
  env: ManagerBasedRlEnv, action_name: str = "body_residual"
) -> torch.Tensor:
  """Current 21D noisy human teleop command."""
  return _get_copilot_term(env, action_name).human_goal


def base_policy_action_obs(
  env: ManagerBasedRlEnv, action_name: str = "body_residual"
) -> torch.Tensor:
  """Current 29D frozen Stage 1 base action."""
  return _get_copilot_term(env, action_name).base_action


def auto_gripper_state_obs(
  env: ManagerBasedRlEnv, action_name: str = "body_residual"
) -> torch.Tensor:
  """Current 1D Dex3-1 right-hand closure state in ``[0, 1]``."""
  return _get_copilot_term(env, action_name).gripper_cmd


def spatial_gated_minimal_intervention_penalty(
  env: ManagerBasedRlEnv,
  robot_cfg: SceneEntityCfg | None = None,
  basket_cfg: SceneEntityCfg | None = None,
  sensor_name: str = "robot_table_a_contact",
  action_name: str = "body_residual",
  near_dist: float = 0.18,
  far_dist: float = 0.30,
  w_near: float = 0.02,
  w_far: float = 0.25,
) -> torch.Tensor:
  """Spatial-gated minimal-intervention penalty (positive cost; use negative weight).

  Heavily penalizes Copilot intervention far from the workstation / target when no
  obstacle contact is occurring, and relaxes the penalty near the target or under
  obstacle contact so the Copilot can perform aim-assist and collision avoidance.
  When ``robot_cfg`` or ``basket_cfg`` is omitted, uses the action term's
  ``workstation_gate`` directly (used by Skill 2 Carry & Place).
  """
  term = _get_copilot_term(env, action_name)
  if robot_cfg is not None and basket_cfg is not None:
    palm_pos_w, _, handle_pos_w, _ = _palm_and_handle_pose(env, robot_cfg, basket_cfg)
    dist = torch.norm(handle_pos_w - palm_pos_w, dim=-1)
    # Proximity factor g in [0, 1]: 1 when dist <= near_dist, 0 when dist >= far_dist
    span = max(far_dist - near_dist, 1e-4)
    g = torch.clamp((far_dist - dist) / span, 0.0, 1.0)
  else:
    g = getattr(term, "workstation_gate", term.activation_gate).squeeze(-1)

  # Also relax intervention penalty when touching an obstacle table so Copilot can push clear
  if sensor_name and sensor_name in env.scene.sensors:
    sensor: ContactSensor = env.scene[sensor_name]
    assert sensor.data.found is not None
    in_contact = (sensor.data.found > 0).any(dim=-1)
    g = torch.where(in_contact, torch.ones_like(g), g)

  w_gate = w_far - (w_far - w_near) * g
  # Penalize mean squared normalized residual tanh(Delta_a) in [0, 1]
  res_sq_mean = torch.mean(term.tanh_action**2, dim=-1)
  return w_gate * res_sq_mean


def copilot_residual_norm(
  env: ManagerBasedRlEnv, action_name: str = "body_residual"
) -> torch.Tensor:
  """L2 norm of bounded Copilot residual ``g(d) * alpha * tanh(Delta_a)``."""
  term = _get_copilot_term(env, action_name)
  return torch.norm(term.residual_action, dim=-1)


def copilot_residual_rate_penalty(
  env: ManagerBasedRlEnv, action_name: str = "body_residual"
) -> torch.Tensor:
  """Shared humanoid copilot smoothness penalty on effective gated residual changes
  ``mean((r_t - r_{t-1})^2)`` (positive cost; use negative weight)."""
  term = _get_copilot_term(env, action_name)
  diff = term.residual_action - term.prev_residual_action
  return torch.mean(diff**2, dim=-1)


def auto_grasp_bonus_reward(
  env: ManagerBasedRlEnv,
  action_name: str = "body_residual",
) -> torch.Tensor:
  """Reward having the auto-grasp latch engaged (encourages aligning into trigger window)."""
  return _get_copilot_term(env, action_name).grasp_latched.float()


def through_arch_grasp_metric(
  env: ManagerBasedRlEnv,
  action_name: str = "body_residual",
) -> torch.Tensor:
  """Fraction of steps where both index & middle fingers are cleanly through the handle arch."""
  return _get_copilot_term(env, action_name).through_arch.float()


def through_arch_grasp_reward(
  env: ManagerBasedRlEnv,
  robot_cfg: SceneEntityCfg,
  basket_cfg: SceneEntityCfg,
  action_name: str = "body_residual",
  near_dist: float = 0.14,
) -> torch.Tensor:
  """Dense task-specific reward guiding BOTH index and middle fingers through the
  hollow arch handle opening on the opposite side of the bar from the thumb."""
  palm_pos_w, _, handle_pos_w, basket_quat_w = _palm_and_handle_pose(
    env, robot_cfg, basket_cfg
  )
  dist = torch.norm(handle_pos_w - palm_pos_w, dim=-1)
  near_gate = torch.clamp(1.0 - dist / near_dist, 0.0, 1.0)

  term = _get_copilot_term(env, action_name)
  robot: Entity = env.scene[robot_cfg.name]
  idx_pos_w = robot.data.body_link_pos_w[:, term._index_body_id]
  mid_pos_w = robot.data.body_link_pos_w[:, term._middle_body_id]
  thb_pos_w = robot.data.body_link_pos_w[:, term._thumb_body_id]

  idx_rel = quat_apply_inverse(basket_quat_w, idx_pos_w - handle_pos_w)
  mid_rel = quat_apply_inverse(basket_quat_w, mid_pos_w - handle_pos_w)
  thb_rel = quat_apply_inverse(basket_quat_w, thb_pos_w - handle_pos_w)

  # Keep both fingers centered inside the ±0.055 m arch top-bar width
  y_err_idx = torch.clamp(idx_rel[:, 1].abs() - 0.045, min=0.0)
  y_err_mid = torch.clamp(mid_rel[:, 1].abs() - 0.045, min=0.0)
  y_in_arch = torch.exp(-(y_err_idx + y_err_mid) / 0.03)

  # Both index & middle on the same side of the handle bar (idx_x * mid_x > 0)
  same_side = torch.sigmoid(80.0 * (idx_rel[:, 0] * mid_rel[:, 0] - 0.0002))
  # Thumb on the opposite side of the handle bar from the two fingers
  fingers_mean_x = 0.5 * (idx_rel[:, 0] + mid_rel[:, 0])
  thumb_opposed = torch.sigmoid(-80.0 * (thb_rel[:, 0] * fingers_mean_x))
  # Both fingers at or below the top bar (passed through, not hovering above)
  z_err = torch.clamp(idx_rel[:, 2] - 0.02, min=0.0) + torch.clamp(
    mid_rel[:, 2] - 0.02, min=0.0
  )
  below_bar = torch.exp(-z_err / 0.03)

  return near_gate * y_in_arch * same_side * thumb_opposed * below_bar


def upright_lift_basket_reward(
  env: ManagerBasedRlEnv,
  robot_cfg: SceneEntityCfg,
  basket_cfg: SceneEntityCfg,
  target_lift: float = 0.12,
  upright_std: float = 0.04,
  min_upright_factor: float = 0.15,
) -> torch.Tensor:
  """Upright-gated lift reward: lifting the basket sideways earns at most
  ``min_upright_factor`` of the lift reward, while level lifting earns 100%."""
  base_lift = lift_basket_reward(
    env, robot_cfg=robot_cfg, basket_cfg=basket_cfg, target_lift=target_lift
  )
  tilt_err = 1.0 - basket_upright_cos(env, basket_cfg)
  upright_factor = torch.exp(-tilt_err / upright_std)
  return base_lift * (min_upright_factor + (1.0 - min_upright_factor) * upright_factor)


def upright_lift_hold_bonus(
  env: ManagerBasedRlEnv,
  robot_cfg: SceneEntityCfg,
  basket_cfg: SceneEntityCfg,
  min_lift: float = 0.08,
  upright_std: float = 0.04,
) -> torch.Tensor:
  """Upright-gated steady-hold bonus: requires both steady height and upright basket."""
  base_hold = lift_hold_bonus(
    env, robot_cfg=robot_cfg, basket_cfg=basket_cfg, min_lift=min_lift
  )
  tilt_err = 1.0 - basket_upright_cos(env, basket_cfg)
  upright_factor = torch.exp(-tilt_err / upright_std)
  return base_hold * upright_factor


def basket_upright_cos(
  env: ManagerBasedRlEnv,
  basket_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Cosine of basket tilt angle (1.0 when basket local +Z is perfectly vertical)."""
  basket: Entity = env.scene[basket_cfg.name]
  z_local = torch.zeros(env.num_envs, 3, device=env.device)
  z_local[:, 2] = 1.0
  basket_z_w = quat_apply(basket.data.root_link_quat_w, z_local)
  return basket_z_w[:, 2].clamp(-1.0, 1.0)


def basket_upright_reward(
  env: ManagerBasedRlEnv,
  basket_cfg: SceneEntityCfg,
  std: float = 0.12,
  lift_gate_min: float = 0.01,
  lift_gate_full: float = 0.04,
) -> torch.Tensor:
  """Task-specific stability reward keeping the fruit basket upright once lifted.

  Gated by lift height (0 while resting on Table A, smoothly ramping to 1 as the
  basket clears the table) so the policy never gets free reward for leaving the
  basket untouched on the table.
  """
  basket: Entity = env.scene[basket_cfg.name]
  dz = basket.data.root_link_pos_w[:, 2] - TABLE_A_TOP_Z
  span = max(lift_gate_full - lift_gate_min, 1e-4)
  lift_gate = torch.clamp((dz - lift_gate_min) / span, 0.0, 1.0)
  tilt_err = 1.0 - basket_upright_cos(env, basket_cfg)
  return lift_gate * torch.exp(-tilt_err / std)


def basket_xy_drift_penalty(
  env: ManagerBasedRlEnv,
  basket_cfg: SceneEntityCfg,
  action_name: str = "body_residual",
  free_radius: float = 0.04,
) -> torch.Tensor:
  """Penalize dragging or shoving the basket sideways away from its initial XY."""
  basket: Entity = env.scene[basket_cfg.name]
  term = _get_copilot_term(env, action_name)
  init_xy = term._human.init_handle_pos_w[:, :2]
  cur_xy = basket.data.root_link_pos_w[:, :2]
  drift = torch.norm(cur_xy - init_xy, dim=-1)
  excess = torch.clamp(drift - free_radius, min=0.0)
  return excess**2


def basket_ang_vel_penalty(
  env: ManagerBasedRlEnv,
  basket_cfg: SceneEntityCfg,
  max_sq: float = 25.0,
) -> torch.Tensor:
  """Penalize rapid basket spinning/tilting angular velocity during grasp and lift."""
  basket: Entity = env.scene[basket_cfg.name]
  ang_sq = torch.sum(basket.data.root_link_ang_vel_w**2, dim=-1)
  return torch.clamp(ang_sq, max=max_sq)


def copilot_steady_stance_reward(
  env: ManagerBasedRlEnv,
  action_name: str = "body_residual",
  root_vel_std: float = 0.12,
  leg_vel_std: float = 0.60,
) -> torch.Tensor:
  """Task-specific lower-body steady-stance reward active once Copilot cuts in.

  Gated by the Copilot spatial activation gate ``g(d) in [0, 1]`` so walk-in is
  unaffected, while encouraging the robot to quickly plant its feet and stop
  lower-body shuffling/stumbling during near-table grasp and lift.
  """
  term = _get_copilot_term(env, action_name)
  gate = getattr(term, "workstation_gate", term.activation_gate).squeeze(-1)
  robot: Entity = env.scene[term.cfg.entity_name]

  root_lin_xy_sq = torch.sum(robot.data.root_link_lin_vel_b[:, :2] ** 2, dim=-1)
  root_yaw_sq = robot.data.root_link_ang_vel_b[:, 2] ** 2
  root_steady = torch.exp(-(root_lin_xy_sq + 0.5 * root_yaw_sq) / (root_vel_std**2))

  leg_vel = robot.data.joint_vel[:, term._leg_joint_ids]
  leg_vel_sq_mean = torch.mean(leg_vel**2, dim=-1)
  leg_steady = torch.exp(-leg_vel_sq_mean / (leg_vel_std**2))

  return gate * root_steady * leg_steady
