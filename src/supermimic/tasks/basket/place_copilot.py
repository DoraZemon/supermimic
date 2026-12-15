"""Stage 2 Skill 2 (Carry & Table B Centered Place) Residual Copilot components.

Implements the three-tier Reward & Gating architecture for G1 + Dex3-1 fruit basket
carry, centered Table B placement, and two-step post-release safe retreat:
  - Tier 1 (Shared Humanoid Copilot Rewards): reused directly from
    ``build_shared_humanoid_copilot_rewards`` in ``copilot_env_cfg.py``.
  - Tier 2 (Direct-Contact Object Rewards): continuously active while
    ``grasp_latched == True`` (upright basket, anti-swing, grasp continuity).
  - Tier 3 (Indirect-Contact Workstation Rewards): spatially gated by proximity
    to Table B ``(1.50, -0.24, 0.61)`` (XY centering, clearance-gated Z descent,
    soft touchdown, steady stance, auto-release, and two-step retreat: vertical
    drop ~2 cm to clear the handle underside, then horizontal withdrawal along
    the hollow arch opening ±X perpendicular to the handle bar).
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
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

from supermimic.tasks.task_spec import TeleopTaskCfg, build_teleop_goal_from_poses

from .assets import (
  BODY_29_ACTUATOR_EXPRS,
  RIGHT_HAND_CLOSED_TARGETS,
)
from .copilot import (
  _LOWER_BODY_PATTERNS,
  DEFAULT_LEFT_WRIST_POS_B,
  DEFAULT_LEFT_WRIST_QUAT_B,
  RIGHT_PALM_OFFSET_IN_WRIST,
  FrozenStage1TeleopBase,
  _get_copilot_term,
  _resolve_action_scales,
  _resolve_asymmetric_alpha,
  _resolve_stage1_default_joint_pos,
  basket_upright_cos,
)
from .mdp import TABLE_B_CENTER_XY, TABLE_B_TOP_Z, _palm_and_handle_pose

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")
_DEFAULT_PALM_CFG = SceneEntityCfg("robot", site_names=("right_palm_grasp",))
_DEFAULT_BASKET_CFG = SceneEntityCfg("basket")


# Height of ``basket_handle_center`` above basket root (bottom) in basket local frame (m).
BASKET_HANDLE_LOCAL_Z: float = 0.294

# Nominal carried right-wrist pose in pelvis frame during carry/turn walk-in
# (wrist pronated ~1.50 rad so palm grip axis +Z is horizontal and perpendicular
# to the three fingers, matching the through-arch horizontal handle grip).
CARRY_RIGHT_WRIST_POS_B: tuple[float, float, float] = (0.28, -0.20, 0.34)
CARRY_RIGHT_WRIST_QUAT_B: tuple[float, float, float, float] = (
  0.79135,
  0.60712,
  0.03339,
  0.06367,
)


# ---------------------------------------------------------------------------
# 1. Synthetic Noisy Human Teleop Operator (Carry -> Table B Place -> Retreat)
# ---------------------------------------------------------------------------


@dataclass
class SyntheticPlaceHumanCfg:
  """Configuration for the carry + Table B centered place + two-step retreat operator."""

  # Table B target surface center in world frame (m)
  table_b_center_x: float = TABLE_B_CENTER_XY[0]
  table_b_center_y: float = TABLE_B_CENTER_XY[1]
  table_b_top_z: float = TABLE_B_TOP_Z

  # Stand-off geometry in front of Table B (+Y side, facing -Y)
  standoff_offset_x: float = 0.18
  """Pelvis +X offset from Table B center so right shoulder aligns with Table B center."""
  standoff_offset_y: float = 0.42
  """Pelvis +Y offset from Table B center (puts pelvis ~0.22 m clear of Table B edge)."""
  target_yaw: float = -0.5 * math.pi
  """Target facing yaw at Table B (-pi/2 faces -Y toward Table B)."""
  arrival_radius: float = 0.12
  arrival_yaw_tol: float = 0.24
  min_carry_s: float = 0.8
  max_carry_s: float = 5.5

  # Proportional walk/turn gains & velocity limits
  walk_kp_xy: float = 0.85
  walk_kp_yaw: float = 1.2
  max_vx: float = 0.32
  max_vy: float = 0.14
  max_wz: float = 0.45

  # Smooth filtering & blending durations
  vel_ramp_in_s: float = 0.6
  vel_ema_alpha: float = 0.15
  arrive_blend_s: float = 0.6
  min_approach_decel: float = 0.0
  """Minimum decel floor while outside arrival_radius to avoid base gait deadzone."""

  # Placement descent timing & heights
  preplace_settle_s: float = 0.5
  descend_duration_s: float = 1.8
  preplace_height_offset: float = 0.14

  # Post-release two-step safe retreat:
  #   Step 1: vertical drop ~2 cm to clear underside of handle_top_bar
  #   Step 2: horizontal withdrawal perpendicular to handle bar (along ±X arch opening)
  retreat_drop_z: float = 0.020
  retreat_drop_s: float = 0.35
  retreat_horiz_dist: float = 0.14
  retreat_withdraw_s: float = 0.85
  retreat_back_speed: float = 0.14
  """Gentle pelvis step-back speed (m/s) along retreat_dir_w during Step 2 withdrawal."""

  # Per-episode noisy human bias & OU hand-tremor drift
  pos_bias_xy: float = 0.06
  pos_bias_z: float = 0.035
  ori_bias_rad: float = 0.20
  drift_std: float = 0.015
  drift_tau_s: float = 0.5
  noise_scale: float = 1.0


class SyntheticPlaceHumanOperator:
  """Generates noisy 21D bimanual teleop commands for carry -> place -> safe retreat."""

  def __init__(
    self,
    cfg: SyntheticPlaceHumanCfg,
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

    self._carry_right_pos_b = torch.tensor(CARRY_RIGHT_WRIST_POS_B, device=self.device)
    carry_rq = torch.tensor(CARRY_RIGHT_WRIST_QUAT_B, device=self.device)
    self._carry_right_quat_b = carry_rq / torch.norm(carry_rq)

    self._table_b_center_xy = torch.tensor(
      [cfg.table_b_center_x, cfg.table_b_center_y],
      device=self.device,
      dtype=torch.float32,
    )

    self._elapsed_s = torch.zeros(num_envs, device=self.device)
    self._vel_b = torch.zeros(num_envs, 3, device=self.device)
    self._pos_bias = torch.zeros(num_envs, 3, device=self.device)
    self._ori_bias_quat = torch.zeros(num_envs, 4, device=self.device)
    self._ori_bias_quat[:, 0] = 1.0
    self._drift = torch.zeros(num_envs, 3, device=self.device)
    self._arrived = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
    self._arrive_s = torch.zeros(num_envs, device=self.device)
    self._last_goal = torch.zeros(num_envs, 21, device=self.device)

  @property
  def last_goal(self) -> torch.Tensor:
    return self._last_goal

  @property
  def arrived(self) -> torch.Tensor:
    return self._arrived

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    n = self.num_envs if isinstance(env_ids, slice) else int(env_ids.numel())
    if n == 0:
      return

    self._elapsed_s[env_ids] = 0.0
    self._vel_b[env_ids] = 0.0
    self._drift[env_ids] = 0.0
    self._arrived[env_ids] = False
    self._arrive_s[env_ids] = 0.0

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
    """In-distribution right-wrist world orientation keeping the basket level."""
    bsz = pelvis_quat_w.shape[0]
    x_local = torch.zeros(bsz, 3, device=self.device)
    x_local[:, 0] = 1.0
    y_local = torch.zeros(bsz, 3, device=self.device)
    y_local[:, 1] = 1.0

    fwd_w = quat_apply(pelvis_quat_w, x_local)
    fwd_w[:, 2] = 0.0
    fwd_w = fwd_w / torch.norm(fwd_w, dim=-1, keepdim=True).clamp(min=1e-6)

    left_w = quat_apply(pelvis_quat_w, y_local)
    left_w[:, 2] = 0.0
    left_w = left_w / torch.norm(left_w, dim=-1, keepdim=True).clamp(min=1e-6)

    bar_w = quat_apply(basket_quat_w, y_local)
    bar_w[:, 2] = 0.0
    bar_w = bar_w / torch.norm(bar_w, dim=-1, keepdim=True).clamp(min=1e-6)
    # In the pronated horizontal-bar carry grip (palm_y ≈ +up, palm_x ≈ +fwd),
    # right-handed palm_z = palm_x × palm_y points toward the robot's right (-left_w).
    sign = torch.where(
      torch.sum(bar_w * left_w, dim=-1, keepdim=True) <= 0.0, 1.0, -1.0
    )
    bar_w = bar_w * sign

    up_w = torch.zeros(bsz, 3, device=self.device)
    up_w[:, 2] = 1.0
    # Forearm/fingers (+X) strictly perpendicular to horizontal handle bar (bar_w)
    # pointing forward away from pelvis.
    x_axis = torch.linalg.cross(up_w, bar_w, dim=-1)
    x_sign = torch.where(
      torch.sum(x_axis * fwd_w, dim=-1, keepdim=True) >= 0.0, 1.0, -1.0
    )
    x_axis = x_axis * x_sign
    x_axis = x_axis / torch.norm(x_axis, dim=-1, keepdim=True).clamp(min=1e-6)

    # Grip axis (+Z) aligned horizontally with handle bar (slight natural upward cant).
    z_desired = 0.98 * bar_w + 0.15 * up_w
    z_axis = z_desired - torch.sum(z_desired * x_axis, dim=-1, keepdim=True) * x_axis
    z_axis = z_axis / torch.norm(z_axis, dim=-1, keepdim=True).clamp(min=1e-6)
    y_axis = torch.linalg.cross(z_axis, x_axis, dim=-1)
    y_axis = y_axis / torch.norm(y_axis, dim=-1, keepdim=True).clamp(min=1e-6)

    rot_mat = torch.stack([x_axis, y_axis, z_axis], dim=-1)
    return quat_from_matrix(rot_mat)

  def step(
    self,
    pelvis_pos_w: torch.Tensor,
    pelvis_quat_w: torch.Tensor,
    basket_quat_w: torch.Tensor,
    released: torch.Tensor,
    release_palm_pos_w: torch.Tensor,
    retreat_dir_w: torch.Tensor,
    time_since_release: torch.Tensor,
  ) -> torch.Tensor:
    """Compute current 21D noisy human teleop goal tensor."""
    bsz = pelvis_pos_w.shape[0]
    self._elapsed_s += self.step_dt

    # Update OU hand-tremor drift
    if self.cfg.noise_scale > 0.0 and self.cfg.drift_std > 0.0:
      alpha_ou = math.exp(-self.step_dt / max(self.cfg.drift_tau_s, 1e-3))
      sigma_ou = self.cfg.drift_std * self.cfg.noise_scale * math.sqrt(
        max(1.0 - alpha_ou * alpha_ou, 0.0)
      )
      self._drift = alpha_ou * self._drift + sigma_ou * torch.randn_like(self._drift)
    else:
      self._drift.zero_()

    # --- Phase 0: Carry / turn / walk-in toward Table B stand-off ---
    standoff_xy = self._table_b_center_xy.unsqueeze(0).expand(bsz, -1).clone()
    standoff_xy[:, 0] += self.cfg.standoff_offset_x
    standoff_xy[:, 1] += self.cfg.standoff_offset_y
    err_xy_w = standoff_xy - pelvis_pos_w[:, :2]
    dist_xy = torch.norm(err_xy_w, dim=-1)

    # Current pelvis yaw
    x_local = torch.zeros(bsz, 3, device=self.device)
    x_local[:, 0] = 1.0
    fwd_w = quat_apply(pelvis_quat_w, x_local)
    cur_yaw = torch.atan2(fwd_w[:, 1], fwd_w[:, 0])
    yaw_err = torch.atan2(
      torch.sin(self.cfg.target_yaw - cur_yaw),
      torch.cos(self.cfg.target_yaw - cur_yaw),
    )

    newly_arrived = (~self._arrived) & (
      (
        (dist_xy < self.cfg.arrival_radius)
        & (yaw_err.abs() < self.cfg.arrival_yaw_tol)
        & (self._elapsed_s >= self.cfg.min_carry_s)
      )
      | (self._elapsed_s >= self.cfg.max_carry_s)
      | released
    )
    self._arrived = self._arrived | newly_arrived
    self._arrive_s = torch.where(newly_arrived, self._elapsed_s, self._arrive_s)

    # Smooth walk/turn velocity commands
    err_w3 = torch.zeros(bsz, 3, device=self.device)
    err_w3[:, :2] = err_xy_w
    err_b = quat_apply_inverse(pelvis_quat_w, err_w3)

    ramp_in = torch.clamp(self._elapsed_s / max(self.cfg.vel_ramp_in_s, 1e-3), 0.0, 1.0)
    decel = torch.clamp(
      (dist_xy - self.cfg.arrival_radius) / 0.25, self.cfg.min_approach_decel, 1.0
    )
    # Slow forward translation when facing far away so turning stays smooth
    turn_scale = torch.clamp(1.0 - (yaw_err.abs() - 0.45) / 1.0, 0.25, 1.0)

    vx_raw = torch.clamp(
      self.cfg.walk_kp_xy * err_b[:, 0] * ramp_in * decel * turn_scale,
      -self.cfg.max_vx,
      self.cfg.max_vx,
    )
    vy_raw = torch.clamp(
      self.cfg.walk_kp_xy * err_b[:, 1] * ramp_in * decel * turn_scale,
      -self.cfg.max_vy,
      self.cfg.max_vy,
    )
    wz_raw = torch.clamp(
      self.cfg.walk_kp_yaw * yaw_err * ramp_in,
      -self.cfg.max_wz,
      self.cfg.max_wz,
    )

    walking = (~self._arrived) & (~released)
    retreating_step2 = (
      released
      & (time_since_release >= self.cfg.retreat_drop_s)
      & (time_since_release <= self.cfg.retreat_drop_s + self.cfg.retreat_withdraw_s)
    )
    retreat_dir_b = quat_apply_inverse(pelvis_quat_w, retreat_dir_w)
    retreat_vx = torch.clamp(
      self.cfg.retreat_back_speed * retreat_dir_b[:, 0],
      -self.cfg.max_vx,
      self.cfg.max_vx,
    )
    retreat_vy = torch.clamp(
      self.cfg.retreat_back_speed * retreat_dir_b[:, 1],
      -self.cfg.max_vy,
      self.cfg.max_vy,
    )
    vel_target = torch.stack(
      [
        torch.where(
          walking,
          vx_raw,
          torch.where(retreating_step2, retreat_vx, torch.zeros_like(vx_raw)),
        ),
        torch.where(
          walking,
          vy_raw,
          torch.where(retreating_step2, retreat_vy, torch.zeros_like(vy_raw)),
        ),
        torch.where(walking, wz_raw, torch.zeros_like(wz_raw)),
      ],
      dim=-1,
    )
    ema = self.cfg.vel_ema_alpha
    self._vel_b = (1.0 - ema) * self._vel_b + ema * vel_target

    # --- Phase 1: Descend & centered place on Table B ---
    t_since_arrive = torch.clamp(self._elapsed_s - self._arrive_s, min=0.0)
    descend_frac = torch.clamp(
      (t_since_arrive - self.cfg.preplace_settle_s)
      / max(self.cfg.descend_duration_s, 1e-3),
      0.0,
      1.0,
    )
    target_handle_z = self.cfg.table_b_top_z + BASKET_HANDLE_LOCAL_Z
    z_place = target_handle_z + (1.0 - descend_frac) * self.cfg.preplace_height_offset

    place_palm_w = torch.zeros(bsz, 3, device=self.device)
    place_palm_w[:, 0] = self.cfg.table_b_center_x
    place_palm_w[:, 1] = self.cfg.table_b_center_y
    place_palm_w[:, 2] = z_place
    place_palm_w = place_palm_w + self._pos_bias + self._drift

    # --- Phase 2: Post-release two-step safe retreat ---
    # Sub-step 2a: vertical drop ~2.0 cm so fingers clear underside of handle bar
    drop_frac = torch.clamp(
      time_since_release / max(self.cfg.retreat_drop_s, 1e-3), 0.0, 1.0
    )
    # Sub-step 2b: horizontal withdrawal perpendicular to handle bar (along ±X arch)
    withdraw_frac = torch.clamp(
      (time_since_release - self.cfg.retreat_drop_s)
      / max(self.cfg.retreat_withdraw_s, 1e-3),
      0.0,
      1.0,
    )
    retreat_palm_w = release_palm_pos_w.clone()
    retreat_palm_w[:, 2] -= drop_frac * self.cfg.retreat_drop_z
    retreat_palm_w = (
      retreat_palm_w
      + (withdraw_frac * self.cfg.retreat_horiz_dist).unsqueeze(-1) * retreat_dir_w
    )
    retreat_palm_w = retreat_palm_w + 0.5 * self._drift

    target_palm_w = torch.where(released.unsqueeze(-1), retreat_palm_w, place_palm_w)

    # Convert palm world target to right-wrist target in pelvis frame
    r_quat_w_clean = self._target_right_wrist_quat_w(pelvis_quat_w, basket_quat_w)
    r_quat_w = quat_mul(self._ori_bias_quat, r_quat_w_clean)
    palm_offset_w = quat_apply(
      r_quat_w, self._palm_offset_w_local.unsqueeze(0).expand(bsz, -1)
    )
    r_wrist_pos_w = target_palm_w - palm_offset_w

    pelvis_quat_inv = quat_inv(pelvis_quat_w)
    place_r_pos_b = quat_apply(pelvis_quat_inv, r_wrist_pos_w - pelvis_pos_w)
    place_r_quat_b = quat_mul(pelvis_quat_inv, r_quat_w)

    # Smoothly blend from carry wrist pose to placement/retreat pose after arrival
    arrive_alpha = torch.where(
      self._arrived,
      torch.clamp(t_since_arrive / max(self.cfg.arrive_blend_s, 1e-3), 0.0, 1.0),
      torch.zeros(bsz, device=self.device),
    )
    arrive_alpha = torch.where(released, torch.ones_like(arrive_alpha), arrive_alpha)
    a3 = arrive_alpha.unsqueeze(-1)

    carry_pos_b = self._carry_right_pos_b.unsqueeze(0).expand(bsz, -1)
    carry_quat_b = self._carry_right_quat_b.unsqueeze(0).expand(bsz, -1)

    r_pos_b = (1.0 - a3) * carry_pos_b + a3 * place_r_pos_b
    dot_q = torch.sum(carry_quat_b * place_r_quat_b, dim=-1, keepdim=True)
    place_q_aligned = torch.where(dot_q < 0.0, -place_r_quat_b, place_r_quat_b)
    r_quat_b = (1.0 - a3) * carry_quat_b + a3 * place_q_aligned
    r_quat_b = r_quat_b / torch.norm(r_quat_b, dim=-1, keepdim=True).clamp(min=1e-6)

    # Clamp right wrist position inside Stage 1's trained workspace
    r_pos_b = torch.clamp(r_pos_b, self._wrist_lo, self._wrist_hi)

    l_pos_b = self._left_pos_b.unsqueeze(0).expand(bsz, -1)
    l_quat_b = self._left_quat_b.unsqueeze(0).expand(bsz, -1)

    goal = build_teleop_goal_from_poses(
      self._vel_b, l_pos_b, l_quat_b, r_pos_b, r_quat_b
    )
    self._last_goal[:] = goal
    return goal


# ---------------------------------------------------------------------------
# 2. Auto-Release Latch Controller (Stable Table B Touchdown -> Open Fingers)
# ---------------------------------------------------------------------------


@dataclass
class AutoReleaseLatchCfg:
  """Triggers one-way Dex3-1 hand opening after stable basket touchdown on Table B."""

  table_b_center_x: float = TABLE_B_CENTER_XY[0]
  table_b_center_y: float = TABLE_B_CENTER_XY[1]
  table_b_top_z: float = TABLE_B_TOP_Z

  release_xy_tol: float = 0.08
  """Max XY distance (m) from Table B center to allow auto-release."""
  release_z_tol: float = 0.025
  """Max height (m) above Table B surface to count as touching down."""
  release_min_upright: float = 0.94
  """Min upright cosine ``z_basket . z_world`` required to release."""
  release_max_lin_vel: float = 0.12
  """Max basket linear speed (m/s) for stable touchdown."""
  release_max_ang_vel: float = 0.80
  """Max basket angular speed (rad/s) for stable touchdown."""
  release_dwell_s: float = 0.20
  """Continuous stable touchdown duration (s) before opening Dex3-1 fingers."""
  ramp_time_s: float = 0.12
  """Smooth finger open ramp duration (s)."""


class AutoReleaseLatchController:
  """Starts latched (carrying basket), then opens Dex3-1 cleanly on Table B touchdown."""

  def __init__(
    self,
    cfg: AutoReleaseLatchCfg,
    robot: Entity,
    num_envs: int,
    step_dt: float,
    device: str | torch.device,
  ) -> None:
    self.cfg = cfg
    self._robot = robot
    self.num_envs = num_envs
    self.step_dt = step_dt
    self.device = torch.device(device)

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

    self._table_b_center_xy = torch.tensor(
      [cfg.table_b_center_x, cfg.table_b_center_y],
      device=self.device,
      dtype=torch.float32,
    )

    self._latched = torch.ones(num_envs, dtype=torch.bool, device=self.device)
    self._released = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
    self._stable_s = torch.zeros(num_envs, device=self.device)
    self.observe_touchdown: Callable[..., None] | None = None
    self._time_since_release = torch.zeros(num_envs, device=self.device)
    self._gripper_cmd = torch.ones(num_envs, 1, device=self.device)

    # Snapshot at exact release instant for deterministic two-step retreat
    self._release_palm_pos_w = torch.zeros(num_envs, 3, device=self.device)
    self._release_basket_pos_w = torch.zeros(num_envs, 3, device=self.device)
    self._retreat_dir_w = torch.zeros(num_envs, 3, device=self.device)
    self._retreat_dir_w[:, 1] = 1.0  # safe unit fallback

  @property
  def latched(self) -> torch.Tensor:
    return self._latched

  @property
  def released(self) -> torch.Tensor:
    return self._released

  @property
  def gripper_cmd(self) -> torch.Tensor:
    return self._gripper_cmd

  @property
  def time_since_release(self) -> torch.Tensor:
    return self._time_since_release

  @property
  def release_palm_pos_w(self) -> torch.Tensor:
    return self._release_palm_pos_w

  @property
  def release_basket_pos_w(self) -> torch.Tensor:
    return self._release_basket_pos_w

  @property
  def retreat_dir_w(self) -> torch.Tensor:
    return self._retreat_dir_w

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._latched[env_ids] = True
    self._released[env_ids] = False
    self._stable_s[env_ids] = 0.0
    self._time_since_release[env_ids] = 0.0
    self._gripper_cmd[env_ids] = 1.0
    self._release_palm_pos_w[env_ids] = 0.0
    self._release_basket_pos_w[env_ids] = 0.0
    self._retreat_dir_w[env_ids] = 0.0
    self._retreat_dir_w[env_ids, 1] = 1.0

  def update_and_apply(
    self,
    basket_pos_w: torch.Tensor,
    basket_quat_w: torch.Tensor,
    basket_lin_vel_w: torch.Tensor,
    basket_ang_vel_w: torch.Tensor,
    palm_pos_w: torch.Tensor,
    index_pos_w: torch.Tensor,
    thumb_pos_w: torch.Tensor,
    pelvis_pos_w: torch.Tensor,
  ) -> None:
    xy_err = torch.norm(
      basket_pos_w[:, :2] - self._table_b_center_xy.unsqueeze(0), dim=-1
    )
    dz = basket_pos_w[:, 2] - self.cfg.table_b_top_z

    z_local = torch.zeros_like(basket_pos_w)
    z_local[:, 2] = 1.0
    upright = quat_apply(basket_quat_w, z_local)[:, 2]

    lin_speed = torch.norm(basket_lin_vel_w, dim=-1)
    ang_speed = torch.norm(basket_ang_vel_w, dim=-1)

    centered = xy_err < self.cfg.release_xy_tol
    touchdown_pose = (
      centered & (dz >= -0.015)
      & (dz <= self.cfg.release_z_tol)
      & (upright > self.cfg.release_min_upright)
    )
    slow_linear = lin_speed < self.cfg.release_max_lin_vel
    slow_angular = ang_speed < self.cfg.release_max_ang_vel
    stable_now = (~self._released) & touchdown_pose & slow_linear & slow_angular
    self._stable_s = torch.where(
      stable_now, self._stable_s + self.step_dt, torch.zeros_like(self._stable_s)
    )

    newly_released = (~self._released) & (
      self._stable_s >= self.cfg.release_dwell_s - 1e-6
    )
    if self.observe_touchdown is not None:
      self.observe_touchdown(
        xy_err,
        dz,
        upright,
        touchdown_pose,
        centered,
        slow_linear,
        slow_angular,
        self._stable_s,
        newly_released,
      )
    if newly_released.any():
      # Horizontal arch-opening axis (±X in basket frame, perpendicular to Y handle bar).
      x_local = torch.zeros_like(basket_pos_w)
      x_local[:, 0] = 1.0
      arch_x_w = quat_apply(basket_quat_w, x_local)
      arch_x_w[:, 2] = 0.0
      arch_x_w = arch_x_w / torch.norm(arch_x_w, dim=-1, keepdim=True).clamp(min=1e-6)

      # Choose the sign pointing from fingertips (index) back toward thumb/wrist
      # (falling back to pelvis direction if thumb/index projection is tiny).
      finger_to_thumb = thumb_pos_w - index_pos_w
      dot_ft = torch.sum(finger_to_thumb * arch_x_w, dim=-1)
      palm_to_pelvis = pelvis_pos_w - palm_pos_w
      dot_pp = torch.sum(palm_to_pelvis * arch_x_w, dim=-1)
      proj = torch.where(dot_ft.abs() > 0.005, dot_ft, dot_pp)
      sign = torch.where(proj >= 0.0, 1.0, -1.0).unsqueeze(-1)
      retreat_dir = arch_x_w * sign

      self._release_palm_pos_w[newly_released] = palm_pos_w[newly_released]
      self._release_basket_pos_w[newly_released] = basket_pos_w[newly_released]
      self._retreat_dir_w[newly_released] = retreat_dir[newly_released]

    self._released = self._released | newly_released
    self._latched = ~self._released
    self._time_since_release = torch.where(
      self._released,
      self._time_since_release + self.step_dt,
      torch.zeros_like(self._time_since_release),
    )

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
# 3. ResidualTeleopPlaceBodyAction (mjlab ActionTerm for Skill 2)
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class ResidualTeleopPlaceBodyActionCfg(ActionTermCfg):
  """Config for Skill 2 Carry & Table B Place Residual Copilot ActionTerm."""

  entity_name: str = "robot"
  basket_name: str = "basket"
  palm_site_name: str = "right_palm_grasp"
  handle_site_name: str = "basket_handle_center"
  stage1_checkpoint_dir: str | None = None
  alpha_upper: float = 0.35
  alpha_lower: float = 0.10
  # Indirect-contact workstation gate (distance from basket XY to Table B center)
  table_b_gate_dist_on: float = 0.22
  table_b_gate_dist_off: float = 0.45
  # Direct-contact object Copilot stays active continuously while basket is held
  direct_contact_gate: float = 1.0
  copilot_enabled: bool = True
  human_cfg: SyntheticPlaceHumanCfg = field(default_factory=SyntheticPlaceHumanCfg)
  release_cfg: AutoReleaseLatchCfg = field(default_factory=AutoReleaseLatchCfg)

  def build(self, env: ManagerBasedRlEnv) -> ResidualTeleopPlaceBodyAction:
    return ResidualTeleopPlaceBodyAction(self, env)


class ResidualTeleopPlaceBodyAction(ActionTerm):
  """29-DoF Residual Copilot ActionTerm for Skill 2 (Carry & Table B Place).

  Implements two distinct gates matching the three-tier reward architecture:
    - ``activation_gate``: active continuously (``direct_contact_gate = 1.0``) while
      holding the basket (direct-contact stabilization) and during post-release retreat.
    - ``workstation_gate``: smooth spatial proximity gate ``g_table_b(d_xy) in [0, 1]``
      ramping from 0 (far carry/turn) to 1 near Table B (indirect-contact placement,
      steady stance, and relaxed minimal-intervention penalty).
  """

  cfg: ResidualTeleopPlaceBodyActionCfg
  _entity: Entity

  def __init__(self, cfg: ResidualTeleopPlaceBodyActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self._action_dim = 29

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

    self._pelvis_body_id = self._entity.body_names.index("pelvis")
    self._palm_site_id = self._entity.site_names.index(cfg.palm_site_name)
    self._index_body_id = self._entity.body_names.index("right_hand_index_1_link")
    self._thumb_body_id = self._entity.body_names.index("right_hand_thumb_2_link")
    self._basket: Entity = env.scene[cfg.basket_name]
    self._handle_site_id = self._basket.site_names.index(cfg.handle_site_name)

    self._table_b_center_xy = torch.tensor(
      [cfg.human_cfg.table_b_center_x, cfg.human_cfg.table_b_center_y],
      device=self.device,
      dtype=torch.float32,
    )

    ckpt_dir = cfg.stage1_checkpoint_dir or os.environ.get("SUPERMIMIC_STAGE1_CKPT")
    if ckpt_dir:
      self._base = FrozenStage1TeleopBase.from_checkpoint_dir(
        ckpt_dir, device=self.device
      )
    else:
      self._base = FrozenStage1TeleopBase.make_dummy(
        action_dim=29, goal_dim=21, history_length=1, device=self.device
      )

    self._human = SyntheticPlaceHumanOperator(
      cfg=cfg.human_cfg,
      num_envs=self.num_envs,
      step_dt=env.step_dt,
      device=self.device,
    )
    self._release = AutoReleaseLatchController(
      cfg=cfg.release_cfg,
      robot=self._entity,
      num_envs=self.num_envs,
      step_dt=env.physics_dt,
      device=self.device,
    )

    self._raw_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._tanh_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._activation_gate = torch.zeros(self.num_envs, 1, device=self.device)
    self._workstation_gate = torch.zeros(self.num_envs, 1, device=self.device)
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

  # --- Shared Residual Copilot properties ---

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
  def workstation_gate(self) -> torch.Tensor:
    return self._workstation_gate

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
    return self._release.gripper_cmd

  @property
  def grasp_latched(self) -> torch.Tensor:
    return self._release.latched

  @property
  def released(self) -> torch.Tensor:
    return self._release.released

  @property
  def time_since_release(self) -> torch.Tensor:
    return self._release.time_since_release

  @property
  def release_palm_pos_w(self) -> torch.Tensor:
    return self._release.release_palm_pos_w

  @property
  def release_basket_pos_w(self) -> torch.Tensor:
    return self._release.release_basket_pos_w

  @property
  def retreat_dir_w(self) -> torch.Tensor:
    return self._release.retreat_dir_w

  def _build_stage1_obs_frame(self) -> torch.Tensor:
    robot = self._entity
    q29 = robot.data.joint_pos[:, self._body_joint_ids]
    v29 = robot.data.joint_vel[:, self._body_joint_ids]

    if self._base.actor_obs_mode == "proprio":
      proj_g = robot.data.projected_gravity_b
      ang_vel_b = robot.data.root_link_ang_vel_b
      q_rel = q29 - self._default_joint_pos_s1.unsqueeze(0)
      return torch.cat([proj_g, ang_vel_b, q_rel, v29, self._base_actions], dim=-1)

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

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._raw_actions[env_ids] = 0.0
    self._tanh_actions[env_ids] = 0.0
    self._activation_gate[env_ids] = 0.0
    self._workstation_gate[env_ids] = 0.0
    self._prev_residual_actions[env_ids] = 0.0
    self._residual_actions[env_ids] = 0.0
    self._base_actions[env_ids] = 0.0
    self._total_actions[env_ids] = 0.0
    self._history_needs_init[env_ids] = True
    self._human.reset(env_ids)
    self._release.reset(env_ids)

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw_actions[:] = actions
    self._prev_residual_actions[:] = self._residual_actions

    pelvis_pos_w = self._entity.data.body_link_pos_w[:, self._pelvis_body_id]
    pelvis_quat_w = self._entity.data.body_link_quat_w[:, self._pelvis_body_id]
    basket_pos_w = self._basket.data.root_link_pos_w
    basket_quat_w = self._basket.data.root_link_quat_w

    # Tier 3 indirect-contact workstation gate: distance from basket to Table B center
    dist_tb = torch.norm(
      basket_pos_w[:, :2] - self._table_b_center_xy.unsqueeze(0), dim=-1
    )
    span = self.cfg.table_b_gate_dist_off - self.cfg.table_b_gate_dist_on
    if span > 1e-6:
      ws_gate = torch.clamp((self.cfg.table_b_gate_dist_off - dist_tb) / span, 0.0, 1.0)
    else:
      ws_gate = (dist_tb <= self.cfg.table_b_gate_dist_off).float()
    ws_gate = torch.where(self._release.released, torch.ones_like(ws_gate), ws_gate)
    self._workstation_gate[:] = ws_gate.unsqueeze(-1)

    # Effective activation gate: direct-contact object Copilot stays active while held,
    # and workstation Copilot stays active near Table B & during post-release retreat.
    direct_gate = torch.where(
      self._release.latched,
      torch.full_like(ws_gate, self.cfg.direct_contact_gate),
      ws_gate,
    )
    eff_gate = torch.maximum(ws_gate, direct_gate)

    if self.cfg.copilot_enabled:
      self._activation_gate[:] = eff_gate.unsqueeze(-1)
      self._tanh_actions[:] = torch.tanh(actions)
      self._residual_actions[:] = (
        self._activation_gate * self._alpha.unsqueeze(0) * self._tanh_actions
      )
    else:
      self._activation_gate.zero_()
      self._tanh_actions.zero_()
      self._residual_actions.zero_()

    human_goal = self._human.step(
      pelvis_pos_w=pelvis_pos_w,
      pelvis_quat_w=pelvis_quat_w,
      basket_quat_w=basket_quat_w,
      released=self._release.released,
      release_palm_pos_w=self._release.release_palm_pos_w,
      retreat_dir_w=self._release.retreat_dir_w,
      time_since_release=self._release.time_since_release,
    )

    obs_frame = self._build_stage1_obs_frame()
    self._update_history(obs_frame)
    self._base_actions[:] = self._base(self._history, human_goal)
    self._total_actions[:] = self._base_actions + self._residual_actions

  def apply_actions(self) -> None:
    q_target = (
      self._default_joint_pos_s1.unsqueeze(0)
      + self._action_scale.unsqueeze(0) * self._total_actions
    )
    self._entity.set_joint_position_target(q_target, joint_ids=self._body_joint_ids)

    self._release.update_and_apply(
      basket_pos_w=self._basket.data.root_link_pos_w,
      basket_quat_w=self._basket.data.root_link_quat_w,
      basket_lin_vel_w=self._basket.data.root_link_lin_vel_w,
      basket_ang_vel_w=self._basket.data.root_link_ang_vel_w,
      palm_pos_w=self._entity.data.site_pos_w[:, self._palm_site_id],
      index_pos_w=self._entity.data.body_link_pos_w[:, self._index_body_id],
      thumb_pos_w=self._entity.data.body_link_pos_w[:, self._thumb_body_id],
      pelvis_pos_w=self._entity.data.body_link_pos_w[:, self._pelvis_body_id],
    )


# ---------------------------------------------------------------------------
# 4. Reset Event: Spawn Basket Cleanly Inside Closed Right Hand
# ---------------------------------------------------------------------------


def reset_basket_in_hand(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  robot_cfg: SceneEntityCfg = _DEFAULT_PALM_CFG,
  basket_cfg: SceneEntityCfg = _DEFAULT_BASKET_CFG,
) -> None:
  """Place the upright basket so its handle top bar sits inside ``right_palm_grasp``.

  Must run after ``reset_robot_base`` and ``reset_robot_joints`` (which initializes
  the right-hand Dex3-1 fingers to ``RIGHT_HAND_CLOSED_TARGETS``).
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  if env_ids.numel() == 0:
    return

  robot: Entity = env.scene[robot_cfg.name]
  basket: Entity = env.scene[basket_cfg.name]

  # Refresh kinematics after robot base/joint reset so site_pos_w is exact.
  env.sim.forward()

  palm_site_id = robot.site_names.index("right_palm_grasp")
  palm_pos_w = robot.data.site_pos_w[env_ids, palm_site_id]
  palm_quat_w = robot.data.site_quat_w[env_ids, palm_site_id]

  # Align basket handle bar (+Y) horizontally and strictly perpendicular to the
  # forearm/finger axis (palm +X), sign-matched to palm grip axis (+Z), while
  # keeping the basket strictly upright (+Z = world +Z).
  x_local = torch.zeros_like(palm_pos_w)
  x_local[:, 0] = 1.0
  z_local = torch.zeros_like(palm_pos_w)
  z_local[:, 2] = 1.0
  palm_x_w = quat_apply(palm_quat_w, x_local)
  palm_z_w = quat_apply(palm_quat_w, z_local)

  palm_x_xy = palm_x_w.clone()
  palm_x_xy[:, 2] = 0.0
  norm_x = torch.norm(palm_x_xy, dim=-1, keepdim=True)
  fallback_x = torch.zeros_like(palm_x_xy)
  fallback_x[:, 0] = 1.0
  palm_x_xy = torch.where(norm_x > 1e-4, palm_x_xy / norm_x.clamp(min=1e-6), fallback_x)

  z_axis = torch.zeros_like(palm_pos_w)
  z_axis[:, 2] = 1.0
  y_axis = torch.linalg.cross(z_axis, palm_x_xy, dim=-1)
  y_axis = y_axis / torch.norm(y_axis, dim=-1, keepdim=True).clamp(min=1e-6)
  y_sign = torch.where(
    torch.sum(y_axis * palm_z_w, dim=-1, keepdim=True) >= 0.0, 1.0, -1.0
  )
  y_axis = y_axis * y_sign
  x_axis = torch.linalg.cross(y_axis, z_axis, dim=-1)
  x_axis = x_axis / torch.norm(x_axis, dim=-1, keepdim=True).clamp(min=1e-6)
  basket_quat_w = quat_from_matrix(torch.stack([x_axis, y_axis, z_axis], dim=-1))

  basket_pos_w = palm_pos_w.clone()
  basket_pos_w[:, 2] -= BASKET_HANDLE_LOCAL_Z

  root_pose = torch.cat([basket_pos_w, basket_quat_w], dim=-1)
  root_vel = torch.zeros(env_ids.numel(), 6, device=env.device, dtype=torch.float32)
  basket.write_root_link_pose_to_sim(root_pose, env_ids=env_ids)
  basket.write_root_link_velocity_to_sim(root_vel, env_ids=env_ids)
  env.sim.forward()


# ---------------------------------------------------------------------------
# 5. Skill 2 Observations
# ---------------------------------------------------------------------------


def table_b_center_in_root(
  env: ManagerBasedRlEnv,
  robot_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Vector from robot root to Table B surface center in robot root frame (3D)."""
  robot: Entity = env.scene[robot_cfg.name]
  target = torch.tensor(
    [TABLE_B_CENTER_XY[0], TABLE_B_CENTER_XY[1], TABLE_B_TOP_Z],
    device=env.device,
    dtype=torch.float32,
  ).unsqueeze(0)
  return quat_apply_inverse(
    robot.data.root_link_quat_w, target - robot.data.root_link_pos_w
  )


def basket_to_table_b_in_root(
  env: ManagerBasedRlEnv,
  robot_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
  basket_cfg: SceneEntityCfg = _DEFAULT_BASKET_CFG,
) -> torch.Tensor:
  """Vector from basket bottom to Table B surface center in robot root frame (3D)."""
  robot: Entity = env.scene[robot_cfg.name]
  basket: Entity = env.scene[basket_cfg.name]
  target = torch.tensor(
    [TABLE_B_CENTER_XY[0], TABLE_B_CENTER_XY[1], TABLE_B_TOP_Z],
    device=env.device,
    dtype=torch.float32,
  ).unsqueeze(0)
  return quat_apply_inverse(
    robot.data.root_link_quat_w, target - basket.data.root_link_pos_w
  )


def basket_height_above_table_b(
  env: ManagerBasedRlEnv,
  basket_cfg: SceneEntityCfg = _DEFAULT_BASKET_CFG,
) -> torch.Tensor:
  """Height of basket bottom above Table B surface (1D)."""
  basket: Entity = env.scene[basket_cfg.name]
  return (basket.data.root_link_pos_w[:, 2] - TABLE_B_TOP_Z).unsqueeze(-1)


def release_retreat_state_obs(
  env: ManagerBasedRlEnv,
  action_name: str = "body_residual",
) -> torch.Tensor:
  """5D state: ``[released(1), workstation_gate(1), retreat_dir_b(3)]``."""
  term = _get_copilot_term(env, action_name)
  robot: Entity = env.scene[term.cfg.entity_name]
  retreat_dir_b = quat_apply_inverse(robot.data.root_link_quat_w, term.retreat_dir_w)
  return torch.cat(
    [
      term.released.float().unsqueeze(-1),
      term.workstation_gate,
      retreat_dir_b,
    ],
    dim=-1,
  )


# ---------------------------------------------------------------------------
# 6. Tier 2 (Direct-Contact Object) & Tier 3 (Indirect-Contact Table B) Rewards
# ---------------------------------------------------------------------------


def direct_contact_basket_upright_reward(
  env: ManagerBasedRlEnv,
  basket_cfg: SceneEntityCfg,
  action_name: str = "body_residual",
  std: float = 0.10,
) -> torch.Tensor:
  """Tier 2 direct-contact reward: keeps basket upright continuously while held."""
  term = _get_copilot_term(env, action_name)
  held = term.grasp_latched.float()
  tilt_err = 1.0 - basket_upright_cos(env, basket_cfg)
  return held * torch.exp(-tilt_err / std)


def direct_contact_grasp_continuity_reward(
  env: ManagerBasedRlEnv,
  robot_cfg: SceneEntityCfg,
  basket_cfg: SceneEntityCfg,
  action_name: str = "body_residual",
  std: float = 0.05,
) -> torch.Tensor:
  """Tier 2 direct-contact reward: keeps palm securely seated on handle while held."""
  term = _get_copilot_term(env, action_name)
  held = term.grasp_latched.float()
  palm_pos_w, _, handle_pos_w, _ = _palm_and_handle_pose(env, robot_cfg, basket_cfg)
  dist = torch.norm(handle_pos_w - palm_pos_w, dim=-1)
  return held * torch.exp(-dist / std)


def direct_contact_basket_ang_vel_penalty(
  env: ManagerBasedRlEnv,
  basket_cfg: SceneEntityCfg,
  action_name: str = "body_residual",
  max_sq: float = 25.0,
) -> torch.Tensor:
  """Tier 2 direct-contact penalty: suppresses basket swinging while held."""
  term = _get_copilot_term(env, action_name)
  held = term.grasp_latched.float()
  basket: Entity = env.scene[basket_cfg.name]
  ang_sq = torch.sum(basket.data.root_link_ang_vel_w**2, dim=-1)
  return held * torch.clamp(ang_sq, max=max_sq)


def carry_clearance_height_reward(
  env: ManagerBasedRlEnv,
  basket_cfg: SceneEntityCfg,
  action_name: str = "body_residual",
  clearance_height: float = 0.09,
  fade_inner_xy: float = 0.12,
  fade_outer_xy: float = 0.22,
  std: float = 0.06,
) -> torch.Tensor:
  """Tier 2/3 clearance reward: keep held basket above Table B lip while approaching.

  Active while holding the basket and outside Table B's inner drop zone (fades smoothly
  from 1 at ``d_xy >= fade_outer_xy`` to 0 at ``d_xy <= fade_inner_xy`` so it never
  fights ``place_z_approach`` once centered over Table B).
  """
  term = _get_copilot_term(env, action_name)
  held = term.grasp_latched.float()
  basket: Entity = env.scene[basket_cfg.name]
  target_xy = torch.tensor(
    TABLE_B_CENTER_XY, device=env.device, dtype=torch.float32
  ).unsqueeze(0)
  d_xy = torch.norm(basket.data.root_link_pos_w[:, :2] - target_xy, dim=-1)
  span = max(fade_outer_xy - fade_inner_xy, 1e-4)
  approach_gate = torch.clamp((d_xy - fade_inner_xy) / span, 0.0, 1.0)

  target_z = TABLE_B_TOP_Z + clearance_height
  deficit = torch.clamp(target_z - basket.data.root_link_pos_w[:, 2], min=0.0)
  return held * approach_gate * torch.exp(-deficit / std)


def place_xy_align_reward(
  env: ManagerBasedRlEnv,
  basket_cfg: SceneEntityCfg,
  action_name: str = "body_residual",
  std: float = 0.25,
  use_workstation_gate: bool = False,
) -> torch.Tensor:
  """Tier 3 Table B reward: align basket bottom XY with Table B center."""
  basket: Entity = env.scene[basket_cfg.name]
  target_xy = torch.tensor(
    TABLE_B_CENTER_XY, device=env.device, dtype=torch.float32
  ).unsqueeze(0)
  d_xy = torch.norm(basket.data.root_link_pos_w[:, :2] - target_xy, dim=-1)
  rew = torch.exp(-d_xy / std)
  if use_workstation_gate:
    term = _get_copilot_term(env, action_name)
    rew = rew * term.workstation_gate.squeeze(-1)
  return rew


def place_z_approach_reward(
  env: ManagerBasedRlEnv,
  basket_cfg: SceneEntityCfg,
  action_name: str = "body_residual",
  xy_gate_radius: float = 0.22,
  z_std: float = 0.05,
  upright_std: float = 0.12,
) -> torch.Tensor:
  """Tier 3 Table B reward: lower upright basket onto Table B surface once over table."""
  basket: Entity = env.scene[basket_cfg.name]
  term = _get_copilot_term(env, action_name)
  target_xy = torch.tensor(
    TABLE_B_CENTER_XY, device=env.device, dtype=torch.float32
  ).unsqueeze(0)
  d_xy = torch.norm(basket.data.root_link_pos_w[:, :2] - target_xy, dim=-1)
  over_table = torch.clamp((xy_gate_radius - d_xy) / 0.10, 0.0, 1.0)

  dz = torch.abs(basket.data.root_link_pos_w[:, 2] - TABLE_B_TOP_Z)
  z_rew = torch.exp(-dz / z_std)
  tilt_err = 1.0 - basket_upright_cos(env, basket_cfg)
  upright = torch.exp(-tilt_err / upright_std)
  return term.workstation_gate.squeeze(-1) * over_table * z_rew * upright


def place_soft_touchdown_reward(
  env: ManagerBasedRlEnv,
  basket_cfg: SceneEntityCfg,
  xy_tol: float = 0.10,
  z_tol: float = 0.03,
  vel_std: float = 0.15,
  upright_std: float = 0.08,
) -> torch.Tensor:
  """Tier 3 Table B reward: gentle, upright, low-velocity contact on Table B center."""
  basket: Entity = env.scene[basket_cfg.name]
  target_xy = torch.tensor(
    TABLE_B_CENTER_XY, device=env.device, dtype=torch.float32
  ).unsqueeze(0)
  d_xy = torch.norm(basket.data.root_link_pos_w[:, :2] - target_xy, dim=-1)
  dz = basket.data.root_link_pos_w[:, 2] - TABLE_B_TOP_Z
  near_surface = ((d_xy < xy_tol) & (dz >= -0.015) & (dz <= z_tol)).float()

  speed = torch.norm(basket.data.root_link_lin_vel_w, dim=-1)
  ang_speed = torch.norm(basket.data.root_link_ang_vel_w, dim=-1)
  gentle = torch.exp(-(speed + 0.25 * ang_speed) / vel_std)
  tilt_err = 1.0 - basket_upright_cos(env, basket_cfg)
  upright = torch.exp(-tilt_err / upright_std)
  return near_surface * gentle * upright


def auto_release_placed_bonus(
  env: ManagerBasedRlEnv,
  basket_cfg: SceneEntityCfg,
  action_name: str = "body_residual",
  xy_tol: float = 0.10,
  z_tol: float = 0.03,
  min_upright: float = 0.94,
) -> torch.Tensor:
  """Tier 3 bonus once released AND basket remains stably upright on Table B."""
  term = _get_copilot_term(env, action_name)
  basket: Entity = env.scene[basket_cfg.name]
  target_xy = torch.tensor(
    TABLE_B_CENTER_XY, device=env.device, dtype=torch.float32
  ).unsqueeze(0)
  d_xy = torch.norm(basket.data.root_link_pos_w[:, :2] - target_xy, dim=-1)
  dz = basket.data.root_link_pos_w[:, 2] - TABLE_B_TOP_Z
  upright = basket_upright_cos(env, basket_cfg)
  basket_ok = (
    (d_xy < xy_tol) & (dz >= -0.015) & (dz <= z_tol) & (upright > min_upright)
  )
  return (term.released & basket_ok).float()


def post_release_two_step_retreat_reward(
  env: ManagerBasedRlEnv,
  robot_cfg: SceneEntityCfg,
  basket_cfg: SceneEntityCfg,
  action_name: str = "body_residual",
  drop_z: float = 0.020,
  drop_clear_z: float = 0.012,
  withdraw_dist: float = 0.14,
  z_std: float = 0.015,
  horiz_std: float = 0.04,
) -> torch.Tensor:
  """Tier 3 two-step post-release safe retreat reward.

  Active only after auto-release AND while the basket remains undisturbed on Table B:
    - Step 1 (vertical drop): rewards lowering right palm by ``drop_z`` (~2 cm)
      below the release height so index & middle fingers clear the handle bar
      underside, and returns 0 if the hand lifts upward (prevents hooking/tipping).
    - Step 2 (horizontal withdrawal along basket hollow arch opening ±X): once
      vertically cleared (``dz_palm <= -drop_clear_z``), rewards moving horizontally
      along ``retreat_dir_w`` perpendicular to the handle bar up to ``withdraw_dist``.
  """
  term = _get_copilot_term(env, action_name)
  palm_pos_w, _, _, _ = _palm_and_handle_pose(env, robot_cfg, basket_cfg)
  basket: Entity = env.scene[basket_cfg.name]

  # Gate by basket remaining upright and stationary on Table B
  upright = basket_upright_cos(env, basket_cfg)
  basket_shift = torch.norm(
    basket.data.root_link_pos_w[:, :2] - term.release_basket_pos_w[:, :2], dim=-1
  )
  basket_undisturbed = (
    (upright > 0.94)
    & (basket_shift < 0.04)
    & (basket.data.root_link_pos_w[:, 2] < TABLE_B_TOP_Z + 0.03)
  ).float()

  rel = palm_pos_w - term.release_palm_pos_w
  dz_palm = rel[:, 2]  # negative = downward clearance below handle bar
  horiz_proj = torch.sum(rel * term.retreat_dir_w, dim=-1)

  # Step 1: vertical clearance below handle bar (zero if pulling upward before clear)
  not_lifting = (dz_palm <= 0.005).float()
  step1_rew = not_lifting * torch.exp(-torch.abs(dz_palm + drop_z) / z_std)

  # Step 2: horizontal withdrawal perpendicular to handle bar after vertical drop.
  # Combines linear progress (strong gradient right from horiz_proj = 0) with a
  # smooth exponential kernel and a completion bonus past 8 cm, preventing PPO
  # from stalling in the drop-only local optimum.
  z_cleared = torch.clamp((-dz_palm) / max(drop_clear_z, 1e-4), 0.0, 1.0)
  horiz_progress = torch.clamp(horiz_proj / max(withdraw_dist, 1e-4), 0.0, 1.0)
  horiz_err = torch.abs(torch.clamp(horiz_proj, max=withdraw_dist) - withdraw_dist)
  horiz_exp = torch.exp(-horiz_err / horiz_std)
  cleared_bonus = (horiz_proj >= 0.08).float()
  step2_rew = z_cleared * (
    0.55 * horiz_progress + 0.25 * horiz_exp + 0.20 * cleared_bonus
  )

  return (
    term.released.float() * basket_undisturbed * (0.25 * step1_rew + 0.75 * step2_rew)
  )


# ---------------------------------------------------------------------------
# 7. Skill 2 Diagnostic Metrics & Terminations
# ---------------------------------------------------------------------------


def place_xy_error(
  env: ManagerBasedRlEnv,
  basket_cfg: SceneEntityCfg = _DEFAULT_BASKET_CFG,
) -> torch.Tensor:
  """Horizontal distance (m) from basket bottom to Table B center."""
  basket: Entity = env.scene[basket_cfg.name]
  target_xy = torch.tensor(
    TABLE_B_CENTER_XY, device=env.device, dtype=torch.float32
  ).unsqueeze(0)
  return torch.norm(basket.data.root_link_pos_w[:, :2] - target_xy, dim=-1)


def released_metric(
  env: ManagerBasedRlEnv, action_name: str = "body_residual"
) -> torch.Tensor:
  return _get_copilot_term(env, action_name).released.float()


def place_success_metric(
  env: ManagerBasedRlEnv,
  basket_cfg: SceneEntityCfg = _DEFAULT_BASKET_CFG,
  action_name: str = "body_residual",
  xy_tol: float = 0.08,
  z_tol: float = 0.03,
  min_upright: float = 0.94,
) -> torch.Tensor:
  """1.0 when basket is released, upright, and centered on Table B."""
  return auto_release_placed_bonus(
    env,
    basket_cfg=basket_cfg,
    action_name=action_name,
    xy_tol=xy_tol,
    z_tol=z_tol,
    min_upright=min_upright,
  )


def retreat_success_metric(
  env: ManagerBasedRlEnv,
  robot_cfg: SceneEntityCfg,
  basket_cfg: SceneEntityCfg,
  action_name: str = "body_residual",
  min_horiz_withdraw: float = 0.08,
) -> torch.Tensor:
  """1.0 when basket is safely placed AND right palm withdrew cleanly along ±X."""
  term = _get_copilot_term(env, action_name)
  placed = place_success_metric(env, basket_cfg=basket_cfg, action_name=action_name)
  palm_pos_w, _, _, _ = _palm_and_handle_pose(env, robot_cfg, basket_cfg)
  rel = palm_pos_w - term.release_palm_pos_w
  horiz_proj = torch.sum(rel * term.retreat_dir_w, dim=-1)
  return placed * (horiz_proj >= min_horiz_withdraw).float()


def basket_dropped_during_carry(
  env: ManagerBasedRlEnv,
  basket_cfg: SceneEntityCfg = _DEFAULT_BASKET_CFG,
  min_z: float = 0.45,
) -> torch.Tensor:
  """Terminate if basket falls off the tables onto the floor."""
  basket: Entity = env.scene[basket_cfg.name]
  return basket.data.root_link_pos_w[:, 2] < min_z
