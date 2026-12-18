"""End-to-end Skill 1 -> Skill 2 chaining for G1 + Dex3-1 basket manipulation.

Chains the two verified Stage 2 Residual Copilot skills inside a single continuous
physics rollout without resetting robot or basket state:
  - Phase 0 (Skill 1: ``SuperMimic-Basket-Copilot-V1``):
      Walk in to Table A -> through-arch horizontal-handle auto-grasp -> upright lift.
  - Handoff (per-env, zero-reset):
      Triggered once ``grasp_latched`` holds with ``lift_h >= handoff_min_lift_m`` and
      ``palm_to_handle_dist < handoff_max_dist_m`` continuously for ``handoff_dwell_s``.
      Transfers Dex3-1 control seamlessly to ``AutoReleaseLatchController`` (starting
      latched at ``gripper_cmd = 1.0``), preserves Stage 1 proprio history, and smoothly
      blends the 21D human teleop goal and Copilot residual into Skill 2.
  - Phase 1 (Skill 2: ``SuperMimic-Basket-Place-Copilot-V1``):
      Carry & turn from Table A to Table B -> clear Table B lip -> centered soft
      placement -> auto-release -> two-step safe retreat (vertical drop -> horizontal
      withdrawal along hollow arch opening).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import mjlab.envs.mdp as mdp
import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse
from mjlab.viewer import ViewerConfig

from supermimic.copilot.control import (
  JointTargetSmoother,
  compute_linear_spatial_gate,
)
from supermimic.copilot.control import (
  quat_from_axis_in_frame as _vision_quat_from_handle_axis,
)
from supermimic.tasks.task_spec import build_teleop_goal_from_poses

from . import copilot as copilot_mdp
from . import mdp as basket_mdp
from . import place_copilot as place_mdp
from .assets import (
  BODY_29_ACTUATOR_EXPRS,
  RIGHT_HAND_CLOSED_TARGETS,
  get_basket_cfg,
  get_g1_dex3_robot_cfg,
  get_table_a_cfg,
  get_table_b_cfg,
)
from .copilot import (
  _LOWER_BODY_PATTERNS,
  DEFAULT_LEFT_WRIST_POS_B,
  DEFAULT_LEFT_WRIST_QUAT_B,
  AutoGraspLatchCfg,
  AutoGraspLatchController,
  FrozenStage1TeleopBase,
  SyntheticHumanCfg,
  SyntheticHumanTeleopOperator,
  _get_copilot_term,
  _resolve_action_scales,
  _resolve_asymmetric_alpha,
  _resolve_stage1_default_joint_pos,
)
from .mdp import TABLE_A_TOP_Z
from .place_copilot import (
  CARRY_RIGHT_WRIST_POS_B,
  CARRY_RIGHT_WRIST_QUAT_B,
  AutoReleaseLatchCfg,
  AutoReleaseLatchController,
  SyntheticPlaceHumanCfg,
  SyntheticPlaceHumanOperator,
)

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv


# Use Skill 2's exact trained carry wrist pose during Phase 1 corridor transit so both
# Stage 1 Base locomotion and Skill 2's gravity-compensation residual stay 100% in-distribution.
TRANSIT_RIGHT_WRIST_POS_B: tuple[float, float, float] = CARRY_RIGHT_WRIST_POS_B

# Skill 2 training default joint positions (matches ``g1_basket_place_copilot_v1_env_cfg``).
SKILL2_INIT_JOINT_POS: dict[str, float] = {
  ".*_hip_pitch_joint": -0.20,
  ".*_knee_joint": 0.42,
  ".*_ankle_pitch_joint": -0.22,
  "left_shoulder_roll_joint": 0.20,
  "left_shoulder_pitch_joint": 0.20,
  "left_elbow_joint": 0.60,
  "right_shoulder_pitch_joint": -0.80,
  "right_shoulder_roll_joint": -0.15,
  "right_elbow_joint": 0.70,
  "right_wrist_roll_joint": 1.50,
  "left_hand_.*_joint": 0.0,
  **RIGHT_HAND_CLOSED_TARGETS,
}


def _resolve_joint_pos_dict(
  joint_names: tuple[str, ...],
  pattern_map: dict[str, float],
  device: torch.device,
) -> torch.Tensor:
  vals: list[float] = []
  for name in joint_names:
    matched = 0.0
    for pat, val in pattern_map.items():
      if re.fullmatch(pat, name):
        matched = float(val)
    vals.append(matched)
  return torch.tensor(vals, device=device, dtype=torch.float32)


@dataclass(kw_only=True)
class ResidualTeleopE2EBodyActionCfg(ActionTermCfg):
  """Configuration for end-to-end Skill 1 -> Skill 2 Residual Copilot ActionTerm."""

  basket_name: str = "basket"
  palm_site_name: str = "right_palm_grasp"
  handle_site_name: str = "basket_handle_center"
  stage1_checkpoint_dir: str | None = None

  alpha_upper: float = 0.35
  alpha_lower: float = 0.10
  skill1_alpha_upper: float | None = None
  """Optional Skill 1 upper-body residual bound override (defaults to ``alpha_upper``)."""

  # Skill 1 spatial activation gate (palm -> handle distance)
  skill1_gate_dist_on: float = 0.30
  skill1_gate_dist_off: float = 0.45

  # Skill 2 spatial activation gate (basket -> Table B center XY distance)
  table_b_gate_dist_on: float = 0.22
  table_b_gate_dist_off: float = 0.45
  direct_contact_gate: float = 1.0

  # Handoff criteria (Skill 1 -> Transit -> Skill 2, per-env, zero-reset)
  handoff_min_lift_m: float = 0.06
  """Min basket bottom height above Table A (0.74 m) required before handoff."""
  handoff_max_dist_m: float = 0.08
  """Max palm-to-handle distance (m) required before handoff."""
  handoff_dwell_s: float = 0.30
  """Continuous stable lift duration (s) required to trigger handoff."""
  handoff_goal_blend_s: float = 0.60
  """Smooth blend duration (s) from Skill 1's last 21D human goal into transit goal."""
  handoff_residual_blend_s: float = 0.30
  """Smooth blend duration (s) when entering/exiting transit residual gating."""

  # Phase 1 (Corridor Transit: Table A -> Table B Skill 2 entry zone)
  transit_target_x: float = 1.60
  """Corridor waypoint X (m) centered in Skill 2's trained entry box."""
  transit_target_y: float = 0.55
  """Corridor waypoint Y (m) keeping pelvis safely clear of Table A & Table B."""
  transit_entry_radius: float = 0.30
  """Distance (m) to transit waypoint that activates Phase 2 (Skill 2)."""
  transit_fallback_min_x: float = 1.42
  """Fallback pelvis X (m) corridor threshold to trigger Table B pre-turn."""
  transit_facing_yaw_tol: float = 0.30
  """Half-width yaw tolerance (rad) around -pi/2 before braking into Skill 2."""
  transit_upper_scale: float = 1.0
  """Upper-body hold scale (of Skill 1's learned lift residual) during Phase 1 transit."""
  transit_lower_scale: float = 0.0
  """Lower-body hold scale during Phase 1 transit (0.0 lets Stage 1 Base walk freely)."""

  copilot_enabled: bool = True

  # Zero-privilege vision control switches (all default False for backward compatibility).
  use_vision_spatial_gate: bool = False
  """Replace ground-truth handle/Table-B distances in spatial gates with vision priv_pred."""
  use_vision_phase_handoff: bool = False
  """Replace ground-truth lift height & handle distance in Phase 0->1 handoff with vision priv_pred."""
  use_vision_grasp_latch: bool = False
  """Drive AutoGraspLatch from vision-reconstructed handle pose instead of sim ground truth."""
  use_vision_release_latch: bool = False
  """Drive AutoReleaseLatch from vision-predicted Table-B error/height & wrist proprioceptive velocity."""
  vision_ema_alpha: float = 0.35
  """EMA smoothing factor applied to vision priv_pred before zero-privilege gating/latches."""
  vision_grasp_close_dist: float = 0.048
  """Max vision-estimated palm-to-handle distance (m) to trigger vision grasp latch."""
  vision_grasp_min_alignment: float = 0.65
  """Min |palm_z . handle_y_hat| alignment to trigger vision grasp latch."""
  vision_grasp_dwell_s: float = 0.06
  """Continuous readiness dwell (s) before one-way vision grasp latching."""
  vision_release_xy_tol: float = 0.09
  """Max vision-estimated Table-B XY error (m) to allow vision release latch."""
  vision_release_z_tol: float = 0.025
  """Max vision-estimated height above Table B (m) to allow vision release latch."""

  # Hardware-safe joint target smoothness & slew-rate limits (disabled by default).
  upper_ema: float = 1.0
  """50 Hz-equivalent EMA alpha for upper-body joint targets (1.0 = no filtering)."""
  lower_ema: float = 1.0
  """50 Hz-equivalent EMA alpha for lower-body joint targets (1.0 = no filtering)."""
  upper_max_vel_rad_s: float = 0.0
  """Max upper-body joint target slew rate in rad/s (0.0 = unlimited)."""
  lower_max_vel_rad_s: float = 0.0
  """Max lower-body joint target slew rate in rad/s (0.0 = unlimited)."""
  residual_ema: float = 1.0
  """50 Hz EMA alpha applied ONLY to Copilot residual_actions (keeps base lag-free)."""

  skill1_human_cfg: SyntheticHumanCfg = field(default_factory=SyntheticHumanCfg)
  grasp_cfg: AutoGraspLatchCfg = field(default_factory=AutoGraspLatchCfg)
  skill2_human_cfg: SyntheticPlaceHumanCfg = field(
    default_factory=lambda: SyntheticPlaceHumanCfg(max_carry_s=12.0)
  )
  release_cfg: AutoReleaseLatchCfg = field(default_factory=AutoReleaseLatchCfg)

  def build(self, env: ManagerBasedRlEnv) -> ResidualTeleopE2EBodyAction:
    return ResidualTeleopE2EBodyAction(self, env)


class ResidualTeleopE2EBodyAction(ActionTerm):
  """Single ActionTerm chaining Skill 1 (Table A grasp/lift) -> Skill 2 (Table B place)."""

  cfg: ResidualTeleopE2EBodyActionCfg

  def __init__(
    self, cfg: ResidualTeleopE2EBodyActionCfg, env: ManagerBasedRlEnv
  ) -> None:
    super().__init__(cfg, env)
    self._action_dim = 29

    body_ids, body_names = self._entity.find_joints_by_actuator_names(
      BODY_29_ACTUATOR_EXPRS
    )
    if len(body_ids) != 29:
      raise ValueError(
        f"Expected 29 G1 body joints, got {len(body_ids)}: {body_names}"
      )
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
    self._default_joint_pos_s2_all = _resolve_joint_pos_dict(
      tuple(self._entity.joint_names), SKILL2_INIT_JOINT_POS, self.device
    )
    self._action_scale = _resolve_action_scales(self._body_joint_names, self.device)
    self._alpha = _resolve_asymmetric_alpha(
      self._body_joint_names, cfg.alpha_upper, cfg.alpha_lower, self.device
    )
    s1_alpha_u = (
      cfg.alpha_upper if cfg.skill1_alpha_upper is None else cfg.skill1_alpha_upper
    )
    self._alpha_s1 = _resolve_asymmetric_alpha(
      self._body_joint_names, s1_alpha_u, cfg.alpha_lower, self.device
    )

    self._pelvis_body_id = self._entity.body_names.index("pelvis")
    self._wrist_body_id = self._entity.body_names.index("right_wrist_yaw_link")
    self._palm_site_id = self._entity.site_names.index(cfg.palm_site_name)
    self._index_body_id = self._entity.body_names.index("right_hand_index_1_link")
    self._middle_body_id = self._entity.body_names.index("right_hand_middle_1_link")
    self._thumb_body_id = self._entity.body_names.index("right_hand_thumb_2_link")
    self._wrist_roll_joint_id = self._entity.joint_names.index("right_wrist_roll_joint")
    self._basket: Entity = env.scene[cfg.basket_name]
    self._handle_site_id = self._basket.site_names.index(cfg.handle_site_name)

    self._table_b_center_xy = torch.tensor(
      [cfg.skill2_human_cfg.table_b_center_x, cfg.skill2_human_cfg.table_b_center_y],
      device=self.device,
      dtype=torch.float32,
    )
    self._vision_priv_s1: torch.Tensor | None = None
    self._vision_priv_s2: torch.Tensor | None = None
    self._vision_grasp_dwell_s = torch.zeros(self.num_envs, device=self.device)
    self._target_smoother: JointTargetSmoother | None = None
    self._last_q_target = torch.zeros(self.num_envs, 29, device=self.device)

    # Single shared frozen Stage 1 base policy
    ckpt_dir = cfg.stage1_checkpoint_dir or os.environ.get("SUPERMIMIC_STAGE1_CKPT")
    if ckpt_dir:
      self._base = FrozenStage1TeleopBase.from_checkpoint_dir(
        ckpt_dir, device=self.device
      )
    else:
      self._base = FrozenStage1TeleopBase.make_dummy(
        action_dim=29, goal_dim=21, history_length=1, device=self.device
      )

    # Skill 1 operator & grasp latch controller
    self._human1 = SyntheticHumanTeleopOperator(
      cfg=cfg.skill1_human_cfg,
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

    # Skill 2 operator & release latch controller (substep-accurate physics_dt!)
    self._human2 = SyntheticPlaceHumanOperator(
      cfg=cfg.skill2_human_cfg,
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

    # Per-env phase state (0 = Skill 1, 1 = Corridor Transit, 2 = Skill 2)
    self._phase = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self._elapsed_s = torch.zeros(self.num_envs, device=self.device)
    self._handoff_dwell_s = torch.zeros(self.num_envs, device=self.device)
    self._time_since_handoff = torch.zeros(self.num_envs, device=self.device)
    self._time_since_s2 = torch.zeros(self.num_envs, device=self.device)
    self._handoff_time_s = torch.full(
      (self.num_envs,), float("nan"), device=self.device
    )
    self._s2_enter_time_s = torch.full(
      (self.num_envs,), float("nan"), device=self.device
    )
    self._transit_vel_b = torch.zeros(self.num_envs, 3, device=self.device)
    self._transit_turned = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self._transit_arrived_b = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self._transit_braking = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self._transit_brake_s = torch.zeros(self.num_envs, device=self.device)
    self._transit_stall_s = torch.zeros(self.num_envs, device=self.device)
    self._transit_target_xy = torch.tensor(
      [cfg.transit_target_x, cfg.transit_target_y],
      device=self.device,
      dtype=torch.float32,
    )
    self._transit_scale_vec = _resolve_asymmetric_alpha(
      self._body_joint_names,
      cfg.transit_upper_scale,
      cfg.transit_lower_scale,
      self.device,
    )
    # Keep waist joints un-frozen during corridor transit so Stage 1 Base can
    # balance torso pitch/roll/yaw naturally while walking & turning.
    for j_idx, j_name in enumerate(self._body_joint_names):
      if "waist" in j_name:
        self._transit_scale_vec[j_idx] = 0.0
    # Rail-clearance arm lift bias in Stage 1 action units (raises shoulder pitch +
    # flexes elbow inward/upward so the 1.10 kg basket clears Table A's 4 cm rail).
    self._transit_lift_bias = torch.zeros(29, device=self.device)
    sp_idx = self._body_joint_names.index("right_shoulder_pitch_joint")
    el_idx = self._body_joint_names.index("right_elbow_joint")
    self._transit_lift_bias[sp_idx] = -0.50 / float(self._action_scale[sp_idx])
    self._transit_lift_bias[el_idx] = -0.40 / float(self._action_scale[el_idx])
    self._left_pos_b = torch.tensor(DEFAULT_LEFT_WRIST_POS_B, device=self.device)
    lq = torch.tensor(DEFAULT_LEFT_WRIST_QUAT_B, device=self.device)
    self._left_quat_b = lq / torch.norm(lq)
    self._transit_right_pos_b = torch.tensor(TRANSIT_RIGHT_WRIST_POS_B, device=self.device)
    self._carry_right_pos_b = torch.tensor(CARRY_RIGHT_WRIST_POS_B, device=self.device)
    rq = torch.tensor(CARRY_RIGHT_WRIST_QUAT_B, device=self.device)
    self._carry_right_quat_b = rq / torch.norm(rq)

    # Snapshot at exact handoff instant (for smooth blending + diagnostics)
    self._handoff_goal_snap = torch.zeros(self.num_envs, 21, device=self.device)
    self._handoff_residual_snap = torch.zeros(self.num_envs, 29, device=self.device)
    self._handoff_wrist_roll = torch.full(
      (self.num_envs,), float("nan"), device=self.device
    )
    self._handoff_lift_h = torch.full(
      (self.num_envs,), float("nan"), device=self.device
    )
    self._handoff_upright = torch.full(
      (self.num_envs,), float("nan"), device=self.device
    )

    # Shared action & observation buffers
    self._raw_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._skill2_last_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._tanh_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._activation_gate = torch.zeros(self.num_envs, 1, device=self.device)
    self._workstation_gate = torch.zeros(self.num_envs, 1, device=self.device)
    self._prev_residual_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._residual_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._base_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._total_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._human_goal = torch.zeros(self.num_envs, 21, device=self.device)
    self._gripper_cmd = torch.zeros(self.num_envs, 1, device=self.device)

    self._history = torch.zeros(
      self.num_envs,
      self._base.history_length,
      self._base.obs_dim,
      device=self.device,
    )
    self._history_needs_init = torch.ones(
      self.num_envs, dtype=torch.bool, device=self.device
    )

  # --- Public properties ---

  @property
  def action_dim(self) -> int:
    return self._action_dim

  @property
  def phase(self) -> torch.Tensor:
    return self._phase

  @property
  def is_transit(self) -> torch.Tensor:
    return self._phase == 1

  @property
  def is_post_handoff(self) -> torch.Tensor:
    return self._phase >= 1

  @property
  def is_skill2(self) -> torch.Tensor:
    return self._phase == 2

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw_actions

  @property
  def skill2_last_action(self) -> torch.Tensor:
    return self._skill2_last_actions

  @property
  def default_joint_pos_s2_all(self) -> torch.Tensor:
    return self._default_joint_pos_s2_all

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
    return self._human_goal

  @property
  def gripper_cmd(self) -> torch.Tensor:
    return self._gripper_cmd

  @property
  def grasp_latched(self) -> torch.Tensor:
    return torch.where(self.is_post_handoff, self._release.latched, self._grasp.latched)

  @property
  def through_arch(self) -> torch.Tensor:
    return self._grasp.through_arch

  @property
  def released(self) -> torch.Tensor:
    return self.is_post_handoff & self._release.released

  @property
  def time_since_release(self) -> torch.Tensor:
    return torch.where(
      self.is_post_handoff,
      self._release.time_since_release,
      torch.zeros_like(self._elapsed_s),
    )

  @property
  def release_palm_pos_w(self) -> torch.Tensor:
    return self._release.release_palm_pos_w

  @property
  def retreat_dir_w(self) -> torch.Tensor:
    return self._release.retreat_dir_w

  @property
  def handoff_time_s(self) -> torch.Tensor:
    return self._handoff_time_s

  @property
  def s2_enter_time_s(self) -> torch.Tensor:
    return self._s2_enter_time_s

  @property
  def handoff_wrist_roll(self) -> torch.Tensor:
    return self._handoff_wrist_roll

  @property
  def handoff_lift_h(self) -> torch.Tensor:
    return self._handoff_lift_h

  @property
  def handoff_upright(self) -> torch.Tensor:
    return self._handoff_upright

  # --- Stage 1 observation history ---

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

  # --- ActionTerm lifecycle ---

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._phase[env_ids] = 0
    self._elapsed_s[env_ids] = 0.0
    self._handoff_dwell_s[env_ids] = 0.0
    self._time_since_handoff[env_ids] = 0.0
    self._time_since_s2[env_ids] = 0.0
    self._handoff_time_s[env_ids] = float("nan")
    self._s2_enter_time_s[env_ids] = float("nan")
    self._transit_vel_b[env_ids] = 0.0
    self._transit_turned[env_ids] = False
    self._transit_arrived_b[env_ids] = False
    self._transit_braking[env_ids] = False
    self._transit_brake_s[env_ids] = 0.0
    self._transit_stall_s[env_ids] = 0.0
    self._handoff_goal_snap[env_ids] = 0.0
    self._handoff_residual_snap[env_ids] = 0.0
    self._handoff_wrist_roll[env_ids] = float("nan")
    self._handoff_lift_h[env_ids] = float("nan")
    self._handoff_upright[env_ids] = float("nan")

    self._raw_actions[env_ids] = 0.0
    self._skill2_last_actions[env_ids] = 0.0
    self._tanh_actions[env_ids] = 0.0
    self._activation_gate[env_ids] = 0.0
    self._workstation_gate[env_ids] = 0.0
    self._prev_residual_actions[env_ids] = 0.0
    self._residual_actions[env_ids] = 0.0
    self._base_actions[env_ids] = 0.0
    self._total_actions[env_ids] = 0.0
    self._human_goal[env_ids] = 0.0
    self._gripper_cmd[env_ids] = 0.0
    self._history_needs_init[env_ids] = True

    self._human1.reset(env_ids)
    self._grasp.reset(env_ids)
    self._human2.reset(env_ids)
    self._release.reset(env_ids)
    self._vision_grasp_dwell_s[env_ids] = 0.0
    if self._target_smoother is not None:
      self._target_smoother.reset(env_ids)
    if isinstance(env_ids, slice):
      self._vision_priv_s1 = None
      self._vision_priv_s2 = None
    else:
      if self._vision_priv_s1 is not None:
        self._vision_priv_s1[env_ids] = 0.0
      if self._vision_priv_s2 is not None:
        self._vision_priv_s2[env_ids] = 0.0

  def set_vision_estimates(
    self,
    priv_s1: torch.Tensor | None,
    priv_s2: torch.Tensor | None,
  ) -> None:
    """Cache EMA-smoothed vision-student auxiliary predictions for zero-privilege control."""
    alpha = float(self.cfg.vision_ema_alpha)
    if priv_s1 is None:
      self._vision_priv_s1 = None
    elif self._vision_priv_s1 is None or alpha >= 1.0:
      self._vision_priv_s1 = priv_s1.detach().clone()
    else:
      self._vision_priv_s1 = (1.0 - alpha) * self._vision_priv_s1 + alpha * priv_s1.detach()
    if priv_s2 is None:
      self._vision_priv_s2 = None
    elif self._vision_priv_s2 is None or alpha >= 1.0:
      self._vision_priv_s2 = priv_s2.detach().clone()
    else:
      self._vision_priv_s2 = (1.0 - alpha) * self._vision_priv_s2 + alpha * priv_s2.detach()

  def _check_and_perform_handoff(self) -> None:
    """Manage zero-reset phase transitions: Phase 0 (Skill 1) -> Phase 1 (Transit) -> Phase 2 (Skill 2)."""
    # 1. Phase 0 -> Phase 1 (stable through-arch grasp + lift above Table A)
    in_s1 = self._phase == 0
    if in_s1.any():
      if self.cfg.use_vision_phase_handoff:
        assert self._vision_priv_s1 is not None, (
          "use_vision_phase_handoff=True requires set_vision_estimates() before env.step()"
        )
        dist = torch.norm(self._vision_priv_s1[:, 0:3], dim=-1)
        lift_h = self._vision_priv_s1[:, 9]
      else:
        palm_pos_w = self._entity.data.site_pos_w[:, self._palm_site_id]
        handle_pos_w = self._basket.data.site_pos_w[:, self._handle_site_id]
        dist = torch.norm(handle_pos_w - palm_pos_w, dim=-1)
        lift_h = self._basket.data.root_link_pos_w[:, 2] - TABLE_A_TOP_Z

      ready_now = (
        in_s1
        & self._grasp.latched
        & (lift_h >= self.cfg.handoff_min_lift_m)
        & (dist < self.cfg.handoff_max_dist_m)
      )
      self._handoff_dwell_s = torch.where(
        ready_now,
        self._handoff_dwell_s + self._env.step_dt,
        torch.where(in_s1, torch.zeros_like(self._handoff_dwell_s), self._handoff_dwell_s),
      )

      newly_handed_off = in_s1 & (
        self._handoff_dwell_s >= self.cfg.handoff_dwell_s - 1e-6
      )
      if newly_handed_off.any():
        idx = torch.nonzero(newly_handed_off, as_tuple=False).squeeze(-1)
        self._phase[idx] = 1
        self._time_since_handoff[idx] = 0.0
        self._handoff_time_s[idx] = self._elapsed_s[idx]
        self._transit_vel_b[idx] = 0.0
        self._transit_turned[idx] = False
        self._transit_arrived_b[idx] = False
        self._transit_braking[idx] = False
        self._transit_brake_s[idx] = 0.0
        self._transit_stall_s[idx] = 0.0

        # Snapshot Skill 1 end-state for smooth blending & diagnostics
        self._handoff_goal_snap[idx] = self._human_goal[idx]
        self._handoff_residual_snap[idx] = self._residual_actions[idx]
        self._handoff_wrist_roll[idx] = self._entity.data.joint_pos[
          idx, self._wrist_roll_joint_id
        ]
        self._handoff_lift_h[idx] = lift_h[idx]

        if self.cfg.use_vision_phase_handoff:
          assert self._vision_priv_s1 is not None
          palm_q = self._entity.data.site_quat_w[idx, self._palm_site_id]
          q_hat = _vision_quat_from_handle_axis(palm_q, self._vision_priv_s1[idx, 6:9])
          z_local = torch.zeros(idx.numel(), 3, device=self.device)
          z_local[:, 2] = 1.0
          self._handoff_upright[idx] = quat_apply(q_hat, z_local)[:, 2]
        else:
          z_local = torch.zeros(idx.numel(), 3, device=self.device)
          z_local[:, 2] = 1.0
          self._handoff_upright[idx] = quat_apply(
            self._basket.data.root_link_quat_w[idx], z_local
          )[:, 2]

        # Transfer right-hand grip seamlessly to AutoReleaseLatchController (latched = True)
        self._release.reset(idx)

    # 2. Phase 1 -> Phase 2 (reached Table B Skill 2 entry box & braked facing Table B -Y)
    in_tr = self._phase == 1
    if in_tr.any():
      pelvis_xy = self._entity.data.body_link_pos_w[:, self._pelvis_body_id, :2]
      pelvis_q = self._entity.data.body_link_quat_w[:, self._pelvis_body_id]
      x_local = torch.zeros(self.num_envs, 3, device=self.device)
      x_local[:, 0] = 1.0
      fwd_w = quat_apply(pelvis_q, x_local)
      cur_yaw = torch.atan2(fwd_w[:, 1], fwd_w[:, 0])

      dist_tr = torch.norm(pelvis_xy - self._transit_target_xy.unsqueeze(0), dim=-1)
      reached_xy = (dist_tr <= self.cfg.transit_entry_radius) | (
        (pelvis_xy[:, 0] >= self.cfg.transit_fallback_min_x) & (pelvis_xy[:, 1] >= 0.30)
      )
      self._transit_arrived_b = self._transit_arrived_b | (in_tr & reached_xy)
      target_yaw_b = -0.5 * torch.pi
      facing_table_b = (cur_yaw - target_yaw_b).abs() <= self.cfg.transit_facing_yaw_tol
      self._transit_braking = self._transit_braking | (
        in_tr & self._transit_arrived_b & facing_table_b
      )
      self._transit_brake_s = torch.where(
        in_tr & self._transit_braking,
        self._transit_brake_s + self._env.step_dt,
        torch.zeros_like(self._transit_brake_s),
      )
      newly_s2 = in_tr & self._transit_braking & (self._transit_brake_s >= 0.30)
      if newly_s2.any():
        idx = torch.nonzero(newly_s2, as_tuple=False).squeeze(-1)
        self._phase[idx] = 2
        self._time_since_s2[idx] = 0.0
        self._s2_enter_time_s[idx] = self._elapsed_s[idx]
        self._human2.reset(idx)
        self._human2._vel_b[idx] = 0.0
        self._skill2_last_actions[idx] = 0.0

  def _step_transit_human_goal(
    self,
    pelvis_pos_w: torch.Tensor,
    pelvis_quat_w: torch.Tensor,
  ) -> torch.Tensor:
    """Compute collision-free corridor navigation 21D teleop goal (Table A -> Table B entry).

    Uses a pure turn-in-place then forward-walk controller (``vx >= 0``) because Stage 1
    Base tracks forward velocity and yaw-rate strongly while ignoring small backward ``vx``.
    """
    bsz = pelvis_pos_w.shape[0]
    target_xy = self._transit_target_xy.unsqueeze(0).expand(bsz, -1)

    err_xy_w = target_xy - pelvis_pos_w[:, :2]
    dist_xy = torch.norm(err_xy_w, dim=-1)

    x_local = torch.zeros(bsz, 3, device=self.device)
    x_local[:, 0] = 1.0
    fwd_w = quat_apply(pelvis_quat_w, x_local)
    cur_yaw = torch.atan2(fwd_w[:, 1], fwd_w[:, 0])
    heading_yaw = torch.atan2(err_xy_w[:, 1], err_xy_w[:, 0])
    yaw_err = torch.atan2(
      torch.sin(heading_yaw - cur_yaw),
      torch.cos(heading_yaw - cur_yaw),
    )

    # Four-stage corridor transit:
    # 1a) Vertical rail clearance (0..0.40 s) then CCW turn off Table A (cur_yaw < -0.25):
    #     hold vx = 0, command wz = +1.35 rad/s to swing cleanly off Table A.
    # 1b) Corridor walk (latched once cur_yaw >= -0.25): walk forward (vx = 0.56..0.68)
    #     with symmetric yaw & lateral tracking.
    # 1c) Table B pre-turn (latched once _transit_arrived_b): shortest-angle in-place turn
    #     (0.25-turn CW -90° when arriving from +X corridor) until facing Table B (-Y).
    # 1d) Braking settle (latched once _transit_braking): command vel=(0,0,0) for 0.30 s
    #     so angular momentum damps out right around yaw ≈ -1.57 before Skill 2 takes over.
    t_move = torch.clamp(self._time_since_handoff - 0.40, min=0.0)
    ramp_in = torch.clamp(t_move / 0.25, 0.0, 1.0)
    self._transit_turned = self._transit_turned | (cur_yaw >= -0.25)

    err_w3 = torch.zeros(bsz, 3, device=self.device)
    err_w3[:, :2] = err_xy_w
    err_b = quat_apply_inverse(pelvis_quat_w, err_w3)

    vx_walk = torch.clamp(1.20 * dist_xy * ramp_in, 0.85, 1.00)
    vy_walk = torch.clamp(0.60 * err_b[:, 1] * ramp_in, -0.25, 0.25)
    wz_walk = torch.clamp(1.60 * yaw_err * ramp_in, -1.20, 1.20)

    # Shortest-angle in-place turn toward Table B (-pi/2; CW -90° from +X corridor).
    target_yaw_b = -0.5 * torch.pi
    yaw_err_b = torch.atan2(
      torch.sin(target_yaw_b - cur_yaw),
      torch.cos(target_yaw_b - cur_yaw),
    )
    wz_turn_b = torch.clamp(2.20 * yaw_err_b, -1.65, 1.65)
    wz_turn_b = torch.where(
      yaw_err_b >= 0.0,
      torch.clamp(wz_turn_b, min=1.35),
      torch.clamp(wz_turn_b, max=-1.35),
    )

    # Gait-unstick kick: if Stage 1 Base settles into a static double-support stance
    # during Phase 1b corridor walk (pelvis XY speed < 0.08 m/s for >= 0.45 s), pulse
    # a gentle forward stepping command until motion resumes.
    in_walk = (self._phase == 1) & self._transit_turned & (~self._transit_arrived_b)
    pelvis_speed_xy = torch.norm(self._entity.data.root_link_lin_vel_w[:, :2], dim=-1)
    is_stalled_now = in_walk & (pelvis_speed_xy < 0.08)
    self._transit_stall_s = torch.where(
      is_stalled_now,
      self._transit_stall_s + self._env.step_dt,
      torch.zeros_like(self._transit_stall_s),
    )
    unstick = self._transit_stall_s >= 0.45
    vx_walk = torch.where(unstick, torch.full_like(vx_walk, 1.10), vx_walk)
    wz_walk = torch.where(unstick, torch.clamp(1.60 * yaw_err, -0.60, 0.60), wz_walk)

    vx_raw = torch.where(
      self._transit_arrived_b,
      torch.zeros_like(dist_xy),
      torch.where(self._transit_turned, vx_walk, torch.zeros_like(dist_xy)),
    )
    vy_raw = torch.where(
      self._transit_braking | self._transit_arrived_b,
      torch.zeros_like(dist_xy),
      torch.where(self._transit_turned, vy_walk, torch.zeros_like(dist_xy)),
    )
    wz_raw = torch.where(
      self._transit_braking,
      torch.zeros_like(dist_xy),
      torch.where(
        self._transit_arrived_b,
        wz_turn_b,
        torch.where(self._transit_turned, wz_walk, torch.full_like(dist_xy, 1.35) * ramp_in),
      ),
    )

    vel_target = torch.stack([vx_raw, vy_raw, wz_raw], dim=-1)
    ema = 0.20
    self._transit_vel_b = (1.0 - ema) * self._transit_vel_b + ema * vel_target

    l_pos_b = self._left_pos_b.unsqueeze(0).expand(bsz, -1)
    l_quat_b = self._left_quat_b.unsqueeze(0).expand(bsz, -1)
    r_pos_b = self._transit_right_pos_b.unsqueeze(0).expand(bsz, -1)
    r_quat_b = self._carry_right_quat_b.unsqueeze(0).expand(bsz, -1)
    goal_tr = build_teleop_goal_from_poses(
      self._transit_vel_b, l_pos_b, l_quat_b, r_pos_b, r_quat_b
    )
    if self.cfg.handoff_goal_blend_s > 1e-6:
      g_blend = torch.clamp(
        self._time_since_handoff / self.cfg.handoff_goal_blend_s, 0.0, 1.0
      ).unsqueeze(-1)
      goal_tr = (1.0 - g_blend) * self._handoff_goal_snap + g_blend * goal_tr
    return goal_tr

  def process_actions(self, actions: torch.Tensor) -> None:
    self._elapsed_s += self._env.step_dt
    self._check_and_perform_handoff()

    is_tr = self.is_transit
    is_s2 = self.is_skill2
    is_post = self.is_post_handoff
    self._time_since_handoff = torch.where(
      is_post, self._time_since_handoff + self._env.step_dt, self._time_since_handoff
    )
    self._time_since_s2 = torch.where(
      is_s2, self._time_since_s2 + self._env.step_dt, self._time_since_s2
    )

    self._raw_actions[:] = actions
    self._skill2_last_actions = torch.where(
      is_s2.unsqueeze(-1), actions, self._skill2_last_actions
    )
    self._prev_residual_actions[:] = self._residual_actions

    pelvis_pos_w = self._entity.data.body_link_pos_w[:, self._pelvis_body_id]
    pelvis_quat_w = self._entity.data.body_link_quat_w[:, self._pelvis_body_id]
    palm_pos_w = self._entity.data.site_pos_w[:, self._palm_site_id]
    handle_pos_w = self._basket.data.site_pos_w[:, self._handle_site_id]
    basket_pos_w = self._basket.data.root_link_pos_w
    basket_quat_w = self._basket.data.root_link_quat_w

    # --- Compute Skill 1 activation gate ---
    if self.cfg.use_vision_spatial_gate:
      assert self._vision_priv_s1 is not None, (
        "use_vision_spatial_gate=True requires set_vision_estimates() before env.step()"
      )
      dist_h = torch.norm(self._vision_priv_s1[:, 0:3], dim=-1)
    else:
      dist_h = torch.norm(handle_pos_w - palm_pos_w, dim=-1)
    gate1 = compute_linear_spatial_gate(
      dist_h,
      self.cfg.skill1_gate_dist_on,
      self.cfg.skill1_gate_dist_off,
      force_on=self._grasp.latched,
    )

    # --- Compute Skill 2 workstation & activation gate ---
    if self.cfg.use_vision_spatial_gate:
      assert self._vision_priv_s2 is not None, (
        "use_vision_spatial_gate=True requires set_vision_estimates() before env.step()"
      )
      b2t_w = quat_apply(self._entity.data.root_link_quat_w, self._vision_priv_s2[:, 9:12])
      dist_tb = torch.norm(b2t_w[:, :2], dim=-1)
    else:
      dist_tb = torch.norm(
        basket_pos_w[:, :2] - self._table_b_center_xy.unsqueeze(0), dim=-1
      )
    ws_gate = compute_linear_spatial_gate(
      dist_tb,
      self.cfg.table_b_gate_dist_on,
      self.cfg.table_b_gate_dist_off,
      force_on=self._release.released,
    )
    self._workstation_gate[:] = torch.where(
      is_s2, ws_gate, torch.zeros_like(ws_gate)
    ).unsqueeze(-1)

    direct_gate = torch.where(
      self._release.latched,
      torch.full_like(ws_gate, self.cfg.direct_contact_gate),
      ws_gate,
    )
    gate2 = torch.maximum(ws_gate, direct_gate)

    eff_gate = torch.where(is_s2, gate2, torch.where(is_tr, torch.ones_like(gate1), gate1))

    if self.cfg.copilot_enabled:
      self._activation_gate[:] = eff_gate.unsqueeze(-1)
      self._tanh_actions[:] = torch.tanh(actions)
      eff_alpha = torch.where(
        is_s2.unsqueeze(-1), self._alpha.unsqueeze(0), self._alpha_s1.unsqueeze(0)
      )
      base_res = self._activation_gate * eff_alpha * self._tanh_actions
      # During Phase 1 corridor transit, hold Skill 1's learned upper-body lift residual
      # (scaled by _transit_scale_vec: 1.0 upper, 0.0 lower) plus the smooth rail-clearance
      # arm lift bias so the 1.10 kg basket stays upright & elevated above Table A's rail
      # while Stage 1 Base walks freely. Blend smoothly into Skill 2 on Phase 2 entry.
      hold_res = self._handoff_residual_snap * self._transit_scale_vec.unsqueeze(0)
      lift_ramp = torch.clamp(self._time_since_handoff / 0.40, 0.0, 1.0).unsqueeze(-1)
      hold_with_lift = hold_res + lift_ramp * self._transit_lift_bias.unsqueeze(0)
      if self.cfg.handoff_residual_blend_s > 1e-6:
        b_tr = torch.clamp(
          self._time_since_handoff / self.cfg.handoff_residual_blend_s, 0.0, 1.0
        ).unsqueeze(-1)
        tr_res = (1.0 - b_tr) * self._handoff_residual_snap + b_tr * hold_with_lift
        b_s2 = torch.clamp(
          self._time_since_s2 / self.cfg.handoff_residual_blend_s, 0.0, 1.0
        ).unsqueeze(-1)
        b_lift_out = torch.clamp(self._time_since_s2 / 0.80, 0.0, 1.0).unsqueeze(-1)
        s2_res = (
          (1.0 - b_s2) * hold_res
          + b_s2 * base_res
          + (1.0 - b_lift_out) * self._transit_lift_bias.unsqueeze(0)
        )
      else:
        tr_res = hold_with_lift
        s2_res = base_res
      self._residual_actions[:] = torch.where(
        is_s2.unsqueeze(-1), s2_res, torch.where(is_tr.unsqueeze(-1), tr_res, base_res)
      )
      if self.cfg.residual_ema < 1.0:
        a = float(min(max(self.cfg.residual_ema, 1e-3), 1.0))
        self._residual_actions[:] = (
          (1.0 - a) * self._prev_residual_actions + a * self._residual_actions
        )
    else:
      self._activation_gate.zero_()
      self._tanh_actions.zero_()
      self._residual_actions.zero_()

    # --- Advance synthetic human operators ---
    goal1 = self._human1.step(
      pelvis_pos_w=pelvis_pos_w,
      pelvis_quat_w=pelvis_quat_w,
      handle_pos_w=handle_pos_w,
      basket_quat_w=basket_quat_w,
      grasp_latched=self._grasp.latched,
    )
    goal_tr = self._step_transit_human_goal(
      pelvis_pos_w=pelvis_pos_w,
      pelvis_quat_w=pelvis_quat_w,
    )
    goal2 = self._human2.step(
      pelvis_pos_w=pelvis_pos_w,
      pelvis_quat_w=pelvis_quat_w,
      basket_quat_w=basket_quat_w,
      released=self._release.released,
      release_palm_pos_w=self._release.release_palm_pos_w,
      retreat_dir_w=self._release.retreat_dir_w,
      time_since_release=self._release.time_since_release,
    )

    human_goal = torch.where(
      is_s2.unsqueeze(-1), goal2, torch.where(is_tr.unsqueeze(-1), goal_tr, goal1)
    )
    self._human_goal[:] = human_goal

    # --- Run frozen Stage 1 base policy ---
    obs_frame = self._build_stage1_obs_frame()
    self._update_history(obs_frame)
    self._base_actions[:] = self._base(self._history, human_goal)
    self._total_actions[:] = self._base_actions + self._residual_actions

  def apply_actions(self) -> None:
    if self._target_smoother is None:
      upper_mask = torch.tensor(
        [
          not any(re.fullmatch(pat, name) for pat in _LOWER_BODY_PATTERNS)
          for name in self._body_joint_names
        ],
        device=self.device,
        dtype=torch.bool,
      )
      self._target_smoother = JointTargetSmoother(
        num_envs=self.num_envs,
        upper_mask=upper_mask,
        step_dt=self._env.physics_dt,
        upper_ema=self.cfg.upper_ema,
        lower_ema=self.cfg.lower_ema,
        upper_max_vel_rad_s=self.cfg.upper_max_vel_rad_s,
        lower_max_vel_rad_s=self.cfg.lower_max_vel_rad_s,
        ref_ctrl_dt=self._env.step_dt,
        device=self.device,
      )
    q_target = (
      self._default_joint_pos_s1.unsqueeze(0)
      + self._action_scale.unsqueeze(0) * self._total_actions
    )
    if self._target_smoother.enabled:
      q_cur = self._entity.data.joint_pos[:, self._body_joint_ids]
      q_target = self._target_smoother.step(q_target, q_current=q_cur)
    self._last_q_target[:] = q_target
    self._entity.set_joint_position_target(q_target, joint_ids=self._body_joint_ids)

    is_post = self.is_post_handoff
    # Step both hand controllers' internal state, then write the phase-appropriate
    # Dex3-1 right-hand targets so Phase 0 and Phase 1/2 never overwrite each other.
    palm_pos_w = self._entity.data.site_pos_w[:, self._palm_site_id]
    palm_quat_w = self._entity.data.site_quat_w[:, self._palm_site_id]
    index_pos_w = self._entity.data.body_link_pos_w[:, self._index_body_id]
    middle_pos_w = self._entity.data.body_link_pos_w[:, self._middle_body_id]
    thumb_pos_w = self._entity.data.body_link_pos_w[:, self._thumb_body_id]
    handle_pos_w = self._basket.data.site_pos_w[:, self._handle_site_id]
    basket_quat_w = self._basket.data.root_link_quat_w
    pelvis_pos_w = self._entity.data.body_link_pos_w[:, self._pelvis_body_id]

    if (~is_post).any():
      if self.cfg.use_vision_grasp_latch:
        assert self._vision_priv_s1 is not None, (
          "use_vision_grasp_latch=True requires set_vision_estimates() before env.step()"
        )
        dist_hat = torch.norm(self._vision_priv_s1[:, 0:3], dim=-1)
        axis_p = self._vision_priv_s1[:, 6:9]
        axis_norm = torch.norm(axis_p, dim=-1).clamp(min=1e-6)
        align_hat = torch.abs(axis_p[:, 2]) / axis_norm
        ready = (
          (~is_post)
          & (dist_hat < self.cfg.vision_grasp_close_dist)
          & (align_hat > self.cfg.vision_grasp_min_alignment)
        )
        self._vision_grasp_dwell_s = torch.where(
          ready,
          self._vision_grasp_dwell_s + self._grasp.step_dt,
          torch.zeros_like(self._vision_grasp_dwell_s),
        )
        trigger = self._vision_grasp_dwell_s >= self.cfg.vision_grasp_dwell_s - 1e-6
        # One-way latch in vision mode so post-grasp hand occlusion cannot spuriously drop the basket.
        self._grasp._through_arch[:] = ready | self._grasp._latched
        self._grasp._latched = self._grasp._latched | trigger
        target = self._grasp._latched.float().unsqueeze(-1)
        max_delta = self._grasp.step_dt / max(self._grasp.cfg.ramp_time_s, self._grasp.step_dt)
        delta = torch.clamp(target - self._grasp._gripper_cmd, -max_delta, max_delta)
        self._grasp._gripper_cmd = torch.clamp(self._grasp._gripper_cmd + delta, 0.0, 1.0)
      else:
        self._grasp.update_and_apply(
          palm_pos_w=palm_pos_w,
          palm_quat_w=palm_quat_w,
          handle_pos_w=handle_pos_w,
          basket_quat_w=basket_quat_w,
          index_pos_w=index_pos_w,
          middle_pos_w=middle_pos_w,
          thumb_pos_w=thumb_pos_w,
        )
    if is_post.any():
      if self.cfg.use_vision_release_latch:
        assert self._vision_priv_s2 is not None, (
          "use_vision_release_latch=True requires set_vision_estimates() before env.step()"
        )
        b2t_w = quat_apply(
          self._entity.data.root_link_quat_w, self._vision_priv_s2[:, 9:12]
        )
        rel_basket_pos_w = torch.zeros_like(palm_pos_w)
        rel_basket_pos_w[:, :2] = self._table_b_center_xy.unsqueeze(0) - b2t_w[:, :2]
        # Gate vision release strictly to Phase 2 (Skill 2) so corridor transit noise cannot drop the basket.
        in_s2 = self.is_skill2
        rel_basket_pos_w[:, 2] = self._release.cfg.table_b_top_z + torch.where(
          in_s2, self._vision_priv_s2[:, 12], torch.full_like(self._vision_priv_s2[:, 12], 1.0)
        )
        rel_basket_quat_w = _vision_quat_from_handle_axis(
          palm_quat_w, self._vision_priv_s2[:, 3:6]
        )
        rel_lin_vel_w = self._entity.data.body_link_lin_vel_w[:, self._wrist_body_id]
        rel_ang_vel_w = self._entity.data.body_link_ang_vel_w[:, self._wrist_body_id]
        orig_xy_tol = self._release.cfg.release_xy_tol
        orig_z_tol = self._release.cfg.release_z_tol
        self._release.cfg.release_xy_tol = self.cfg.vision_release_xy_tol
        self._release.cfg.release_z_tol = self.cfg.vision_release_z_tol
        try:
          self._release.update_and_apply(
            basket_pos_w=rel_basket_pos_w,
            basket_quat_w=rel_basket_quat_w,
            basket_lin_vel_w=rel_lin_vel_w,
            basket_ang_vel_w=rel_ang_vel_w,
            palm_pos_w=palm_pos_w,
            index_pos_w=index_pos_w,
            thumb_pos_w=thumb_pos_w,
            pelvis_pos_w=pelvis_pos_w,
          )
        finally:
          self._release.cfg.release_xy_tol = orig_xy_tol
          self._release.cfg.release_z_tol = orig_z_tol
      else:
        self._release.update_and_apply(
          basket_pos_w=self._basket.data.root_link_pos_w,
          basket_quat_w=basket_quat_w,
          basket_lin_vel_w=self._basket.data.root_link_lin_vel_w,
          basket_ang_vel_w=self._basket.data.root_link_ang_vel_w,
          palm_pos_w=palm_pos_w,
          index_pos_w=index_pos_w,
          thumb_pos_w=thumb_pos_w,
          pelvis_pos_w=pelvis_pos_w,
        )

    # Re-apply combined per-env Dex3-1 right-hand targets so mixed-phase batches
    # always get their exact phase's gripper command.
    eff_cmd = torch.where(
      is_post.unsqueeze(-1), self._release.gripper_cmd, self._grasp.gripper_cmd
    )
    self._gripper_cmd[:] = eff_cmd
    rh_targets = eff_cmd * self._grasp._rh_closed_targets.unsqueeze(0)
    self._entity.set_joint_position_target(rh_targets, joint_ids=self._grasp._rh_joint_ids)
    if len(self._grasp._lh_joint_ids) > 0:
      self._entity.set_joint_position_target(
        self._grasp._lh_open_targets, joint_ids=self._grasp._lh_joint_ids
      )


# ---------------------------------------------------------------------------
# Skill-specific observation helpers for exact training distribution alignment
# ---------------------------------------------------------------------------


def skill2_joint_pos_rel_obs(
  env: ManagerBasedRlEnv,
  action_name: str = "body_residual",
) -> torch.Tensor:
  """``joint_pos - default_joint_pos_s2`` matching Skill 2's training distribution."""
  term = _get_copilot_term(env, action_name)
  assert isinstance(term, ResidualTeleopE2EBodyAction)
  robot: Entity = env.scene[term.cfg.entity_name]
  return robot.data.joint_pos - term.default_joint_pos_s2_all.unsqueeze(0)


def skill2_last_action_obs(
  env: ManagerBasedRlEnv,
  action_name: str = "body_residual",
) -> torch.Tensor:
  """Skill 2's own last action (zeroed at handoff, matching Skill 2 episode start)."""
  term = _get_copilot_term(env, action_name)
  assert isinstance(term, ResidualTeleopE2EBodyAction)
  return term.skill2_last_action


def skill2_handle_axis_in_palm_obs(
  env: ManagerBasedRlEnv,
  robot_cfg: SceneEntityCfg,
  basket_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Canonicalized handle bar axis in palm frame (``z >= 0``).

  The basket's sideways-arch handle bar is 180-degree symmetric (``+v`` and ``-v``
  represent the exact same physical bar). Skill 2 was trained with ``reset_basket_in_hand``
  which always aligns the handle bar along palm ``+Z`` (``axis_z > 0``), whereas grasping
  from Table A can yield the opposite sign (``axis_z < 0``). Canonicalizing ``axis_z >= 0``
  aligns Skill 2's observation to its exact training distribution without changing physics.
  """
  axis = basket_mdp.handle_axis_in_palm(env, robot_cfg=robot_cfg, basket_cfg=basket_cfg)
  return torch.where(axis[:, 2:3] < 0.0, -axis, axis)


def skill2_release_retreat_state_obs(
  env: ManagerBasedRlEnv,
  action_name: str = "body_residual",
) -> torch.Tensor:
  """5D state: ``[released(1), workstation_gate(1), retreat_dir_b(3)]``."""
  term = _get_copilot_term(env, action_name)
  assert isinstance(term, ResidualTeleopE2EBodyAction)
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


def g1_basket_e2e_copilot_v1_env_cfg(
  *,
  stage1_checkpoint_dir: str | None = None,
  copilot_enabled: bool = True,
  human_noise_scale: float = 1.0,
  episode_length_s: float = 36.0,
  handoff_min_lift_m: float = 0.06,
  handoff_max_dist_m: float = 0.08,
  handoff_dwell_s: float = 0.30,
  handoff_goal_blend_s: float = 0.60,
  handoff_residual_blend_s: float = 0.30,
  transit_upper_scale: float = 1.0,
  transit_lower_scale: float = 0.0,
  max_carry_s: float = 4.5,
) -> ManagerBasedRlEnvCfg:
  """Build the end-to-end Table A -> Table B evaluation environment config."""
  palm_cfg = SceneEntityCfg("robot", site_names=("right_palm_grasp",))
  handle_cfg = SceneEntityCfg("basket", site_names=("basket_handle_center",))

  # Exact Skill 1 actor observation group (matches g1_basket_copilot_v1_env_cfg)
  skill1_actor_terms = {
    "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
    "base_ang_vel": ObservationTermCfg(func=mdp.base_ang_vel),
    "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel),
    "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel),
    "handle_pos_in_palm": ObservationTermCfg(
      func=basket_mdp.handle_pos_in_palm,
      params={"robot_cfg": palm_cfg, "basket_cfg": handle_cfg},
    ),
    "handle_pos_in_root": ObservationTermCfg(
      func=basket_mdp.handle_pos_in_root,
      params={"robot_cfg": palm_cfg, "basket_cfg": handle_cfg},
    ),
    "handle_axis_in_palm": ObservationTermCfg(
      func=basket_mdp.handle_axis_in_palm,
      params={"robot_cfg": palm_cfg, "basket_cfg": handle_cfg},
    ),
    "basket_height": ObservationTermCfg(func=basket_mdp.basket_height_above_table),
    "human_teleop_goal": ObservationTermCfg(
      func=copilot_mdp.human_teleop_goal_obs,
      params={"action_name": "body_residual"},
    ),
    "base_action": ObservationTermCfg(
      func=copilot_mdp.base_policy_action_obs,
      params={"action_name": "body_residual"},
    ),
    "gripper_state": ObservationTermCfg(
      func=copilot_mdp.auto_gripper_state_obs,
      params={"action_name": "body_residual"},
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }

  # Exact Skill 2 actor observation group (matches g1_basket_place_copilot_v1_env_cfg)
  skill2_actor_terms = {
    "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
    "base_ang_vel": ObservationTermCfg(func=mdp.base_ang_vel),
    "joint_pos": ObservationTermCfg(
      func=skill2_joint_pos_rel_obs,
      params={"action_name": "body_residual"},
    ),
    "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel),
    "handle_pos_in_palm": ObservationTermCfg(
      func=basket_mdp.handle_pos_in_palm,
      params={"robot_cfg": palm_cfg, "basket_cfg": handle_cfg},
    ),
    "handle_axis_in_palm": ObservationTermCfg(
      func=skill2_handle_axis_in_palm_obs,
      params={"robot_cfg": palm_cfg, "basket_cfg": handle_cfg},
    ),
    "table_b_center_in_root": ObservationTermCfg(
      func=place_mdp.table_b_center_in_root
    ),
    "basket_to_table_b_in_root": ObservationTermCfg(
      func=place_mdp.basket_to_table_b_in_root
    ),
    "basket_height_table_b": ObservationTermCfg(
      func=place_mdp.basket_height_above_table_b
    ),
    "release_retreat_state": ObservationTermCfg(
      func=skill2_release_retreat_state_obs,
      params={"action_name": "body_residual"},
    ),
    "human_teleop_goal": ObservationTermCfg(
      func=copilot_mdp.human_teleop_goal_obs,
      params={"action_name": "body_residual"},
    ),
    "base_action": ObservationTermCfg(
      func=copilot_mdp.base_policy_action_obs,
      params={"action_name": "body_residual"},
    ),
    "gripper_state": ObservationTermCfg(
      func=copilot_mdp.auto_gripper_state_obs,
      params={"action_name": "body_residual"},
    ),
    "actions": ObservationTermCfg(
      func=skill2_last_action_obs,
      params={"action_name": "body_residual"},
    ),
  }

  observations = {
    "skill1_actor": ObservationGroupCfg(
      terms=skill1_actor_terms, concatenate_terms=True, enable_corruption=False
    ),
    "skill2_actor": ObservationGroupCfg(
      terms=skill2_actor_terms, concatenate_terms=True, enable_corruption=False
    ),
  }

  actions: dict[str, ActionTermCfg] = {
    "body_residual": ResidualTeleopE2EBodyActionCfg(
      entity_name="robot",
      basket_name="basket",
      palm_site_name="right_palm_grasp",
      handle_site_name="basket_handle_center",
      stage1_checkpoint_dir=stage1_checkpoint_dir,
      alpha_upper=0.35,
      alpha_lower=0.10,
      copilot_enabled=copilot_enabled,
      handoff_min_lift_m=handoff_min_lift_m,
      handoff_max_dist_m=handoff_max_dist_m,
      handoff_dwell_s=handoff_dwell_s,
      handoff_goal_blend_s=handoff_goal_blend_s,
      handoff_residual_blend_s=handoff_residual_blend_s,
      transit_upper_scale=transit_upper_scale,
      transit_lower_scale=transit_lower_scale,
      skill1_human_cfg=SyntheticHumanCfg(noise_scale=human_noise_scale),
      grasp_cfg=AutoGraspLatchCfg(),
      skill2_human_cfg=SyntheticPlaceHumanCfg(
        noise_scale=human_noise_scale,
        max_carry_s=max_carry_s,
      ),
      release_cfg=AutoReleaseLatchCfg(),
    ),
  }

  # Initial reset matches Skill 1 (walk-in toward Table A, basket on Table A)
  events = {
    "reset_robot_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "pose_range": {
          "x": (0.05, 0.25),
          "y": (0.45, 0.65),
          "yaw": (-0.20, 0.20),
        },
        "velocity_range": {},
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        "position_range": (-0.03, 0.03),
        "velocity_range": (0.0, 0.0),
      },
    ),
    "reset_basket": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "asset_cfg": SceneEntityCfg("basket"),
        "pose_range": {
          "x": (-0.06, 0.06),
          "y": (0.01, 0.05),
          "yaw": (-0.20, 0.20),
        },
        "velocity_range": {},
      },
    ),
  }

  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(func=basket_mdp.robot_fell_over),
    "basket_dropped": TerminationTermCfg(func=place_mdp.basket_dropped_during_carry),
  }

  robot_table_a_contact_cfg = ContactSensorCfg(
    name="robot_table_a_contact",
    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="table_a", entity="table_a"),
    fields=("found", "force"),
    reduce="maxforce",
    num_slots=1,
  )
  robot_table_b_contact_cfg = ContactSensorCfg(
    name="robot_table_b_contact",
    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="table_b", entity="table_b"),
    fields=("found", "force"),
    reduce="maxforce",
    num_slots=1,
  )

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={
        "robot": get_g1_dex3_robot_cfg(),
        "table_a": get_table_a_cfg(),
        "table_b": get_table_b_cfg(),
        "basket": get_basket_cfg(),
      },
      sensors=(robot_table_a_contact_cfg, robot_table_b_contact_cfg),
      num_envs=32,
      env_spacing=0.0,
    ),
    observations=observations,
    actions=actions,
    commands={},
    events=events,
    rewards={},
    metrics={},
    terminations=terminations,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="torso_link",
      distance=2.6,
      elevation=-22.0,
      azimuth=135.0,
    ),
    sim=SimulationCfg(
      nconmax=120,
      njmax=800,
      mujoco=MujocoCfg(
        timestep=0.005,
        iterations=20,
        ls_iterations=20,
        impratio=10,
        cone="elliptic",
      ),
    ),
    decimation=4,
    episode_length_s=episode_length_s,
  )
