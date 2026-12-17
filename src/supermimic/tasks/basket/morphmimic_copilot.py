"""Stage 2 Residual Copilot ActionTerms & EnvCfgs backed by MorphMimic v0.1 (`motion`).

Drop-in Stage 2 environments for Skill 1 (Table A grasp-and-lift) and Skill 2
(Table B centered place & two-step safe retreat) using the frozen MorphMimic v0.1
``action_motion`` policy instead of Stage 1 v2.

Preserves all existing Stage 2 observations (182D Skill 1 / 190D Skill 2),
spatial gating, 3-tier reward structure, and AutoGrasp / AutoRelease controllers.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from .assets import RIGHT_HAND_CLOSED_TARGETS
from .copilot import (
  _LOWER_BODY_PATTERNS,
  AutoGraspLatchCfg,
  AutoGraspLatchController,
  SyntheticHumanCfg,
  _resolve_asymmetric_alpha,
)
from .copilot_env_cfg import g1_basket_copilot_v1_env_cfg
from .mdp import TABLE_B_CENTER_XY
from .morphmimic_base import (
  MORPHMIMIC_GOAL_DIM,
  MORPHMIMIC_MORPH_DIM,
  MORPHMIMIC_NUM_JOINTS,
  MORPHMIMIC_PROPRIO_DIM,
  FrozenMorphMimicMotionBase,
  MorphMimicProprioHistory,
  build_morphmimic_proprio_frame,
  get_g1_dex3_morphmimic_robot_cfg,
)
from .morphmimic_motion_human import (
  SyntheticHumanMotionOperator,
  SyntheticPlaceHumanMotionOperator,
)
from .place_copilot import (
  AutoReleaseLatchCfg,
  AutoReleaseLatchController,
  SyntheticPlaceHumanCfg,
)
from .place_copilot_env_cfg import g1_basket_place_copilot_v1_env_cfg

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv

_REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_MORPHMIMIC_PT_PATH: str = str(
  _REPO_ROOT / "checkpoints" / "morphmimic_v01" / "morphmimic_g1_motion.pt"
)

CANONICAL_G1_29_JOINTS: tuple[str, ...] = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
)


def _load_or_dummy_morphmimic_base(
  pt_path: str | None, device: torch.device
) -> FrozenMorphMimicMotionBase:
  resolved = pt_path or os.environ.get("SUPERMIMIC_MORPHMIMIC_PT")
  if resolved and Path(resolved).expanduser().exists():
    return FrozenMorphMimicMotionBase.from_unpacked_pt(
      Path(resolved).expanduser(), device=device
    )
  if resolved is None and Path(DEFAULT_MORPHMIMIC_PT_PATH).exists():
    return FrozenMorphMimicMotionBase.from_unpacked_pt(
      DEFAULT_MORPHMIMIC_PT_PATH, device=device
    )
  # Fallback zero-output dummy base for offline/CI CPU unit tests
  dummy = FrozenMorphMimicMotionBase(
    obs_mean=torch.zeros(MORPHMIMIC_PROPRIO_DIM),
    obs_var=torch.ones(MORPHMIMIC_PROPRIO_DIM),
    goal_mean=torch.zeros(MORPHMIMIC_GOAL_DIM),
    goal_var=torch.ones(MORPHMIMIC_GOAL_DIM),
    morph=torch.zeros(MORPHMIMIC_MORPH_DIM),
    default_joint_pos=torch.zeros(MORPHMIMIC_NUM_JOINTS),
    action_scale=torch.ones(MORPHMIMIC_NUM_JOINTS),
  ).to(device)
  with torch.no_grad():
    for p in dummy.parameters():
      p.zero_()
      p.requires_grad_(False)
  dummy.eval()
  return dummy


def _resolve_canonical_body_joints(
  entity: Entity, device: torch.device
) -> tuple[torch.Tensor, tuple[str, ...], torch.Tensor]:
  """Map ``CANONICAL_G1_29_JOINTS`` -> entity joint IDs + lower-body leg IDs."""
  jnames = list(entity.joint_names)
  body_ids = [jnames.index(n) for n in CANONICAL_G1_29_JOINTS]
  leg_ids = [
    jid
    for jid, name in zip(body_ids, CANONICAL_G1_29_JOINTS, strict=True)
    if any(re.fullmatch(pat, name) for pat in _LOWER_BODY_PATTERNS)
  ]
  return (
    torch.tensor(body_ids, device=device, dtype=torch.long),
    CANONICAL_G1_29_JOINTS,
    torch.tensor(leg_ids, device=device, dtype=torch.long),
  )


# ---------------------------------------------------------------------------
# 1. Skill 1 ActionTerm: Table A Grasp-and-Lift with Frozen MorphMimic v0.1
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class ResidualMorphMimicBodyActionCfg(ActionTermCfg):
  """Stage 2 Skill 1 ActionTerm wrapping frozen MorphMimic v0.1 (`motion`)."""

  entity_name: str = "robot"
  basket_name: str = "basket"
  palm_site_name: str = "right_palm_grasp"
  handle_site_name: str = "basket_handle_center"
  morphmimic_pt_path: str | None = None
  """Path to unpacked ``morphmimic_g1_motion.pt`` (auto-resolves default if None)."""
  alpha_upper: float = 0.45
  alpha_lower: float = 0.10
  gate_dist_on: float = 0.30
  gate_dist_off: float = 0.45
  copilot_enabled: bool = True
  speed_scale_range: tuple[float, float] = (1.0, 1.0)
  """Per-env uniform randomization range ``(min, max)`` for Stage 1 motion speed."""
  human_cfg: SyntheticHumanCfg = field(
    default_factory=lambda: SyntheticHumanCfg(
      standoff_offset_y=0.42,
      walk_kp_xy=1.5,
      max_vx=0.55,
      max_wz=0.70,
    )
  )
  grasp_cfg: AutoGraspLatchCfg = field(default_factory=AutoGraspLatchCfg)

  def build(self, env: ManagerBasedRlEnv) -> ResidualMorphMimicBodyAction:
    return ResidualMorphMimicBodyAction(self, env)


class ResidualMorphMimicBodyAction(ActionTerm):
  """29-DoF Residual Copilot ActionTerm wrapping frozen MorphMimic v0.1 (`motion`)."""

  cfg: ResidualMorphMimicBodyActionCfg
  _entity: Entity

  def __init__(self, cfg: ResidualMorphMimicBodyActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self._action_dim = 29

    self._body_joint_ids, self._body_joint_names, self._leg_joint_ids = (
      _resolve_canonical_body_joints(self._entity, self.device)
    )
    self._base = _load_or_dummy_morphmimic_base(cfg.morphmimic_pt_path, self.device)
    self._alpha = _resolve_asymmetric_alpha(
      self._body_joint_names, cfg.alpha_upper, cfg.alpha_lower, self.device
    )
    # Compensate g1_amber.json's tiny action_scale (0.075 vs 0.439) on wrist pitch/yaw
    # so Stage 2 Skill 1 retains ~±15 deg of fine wrist orientation authority.
    for j_idx, j_name in enumerate(self._body_joint_names):
      if "wrist_pitch" in j_name or "wrist_yaw" in j_name:
        self._alpha[j_idx] = self._alpha[j_idx] * 3.5

    self._pelvis_body_id = self._entity.body_names.index("pelvis")
    self._anchor_body_id = self._entity.body_names.index("torso_link")
    self._palm_site_id = self._entity.site_names.index(cfg.palm_site_name)
    self._index_body_id = self._entity.body_names.index("right_hand_index_1_link")
    self._middle_body_id = self._entity.body_names.index("right_hand_middle_1_link")
    self._thumb_body_id = self._entity.body_names.index("right_hand_thumb_2_link")
    self._basket: Entity = env.scene[cfg.basket_name]
    self._handle_site_id = self._basket.site_names.index(cfg.handle_site_name)

    self._human = SyntheticHumanMotionOperator(
      cfg=cfg.human_cfg,
      num_envs=self.num_envs,
      step_dt=env.step_dt,
      default_joint_pos=self._base.default_joint_pos,
      device=self.device,
    )
    self._grasp = AutoGraspLatchController(
      cfg=cfg.grasp_cfg,
      robot=self._entity,
      num_envs=self.num_envs,
      step_dt=env.physics_dt,
      device=self.device,
    )
    self._hist = MorphMimicProprioHistory(num_envs=self.num_envs, device=self.device)

    self._raw_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._tanh_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._activation_gate = torch.zeros(self.num_envs, 1, device=self.device)
    self._prev_residual_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._residual_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._base_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._total_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._env_speed_scale = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)

  def _sample_speed_scale(self, env_ids: torch.Tensor | slice | None) -> None:
    lo, hi = float(self.cfg.speed_scale_range[0]), float(self.cfg.speed_scale_range[1])
    if env_ids is None or isinstance(env_ids, slice):
      if hi > lo:
        self._env_speed_scale.uniform_(lo, hi)
      else:
        self._env_speed_scale.fill_(lo)
    else:
      if hi > lo:
        self._env_speed_scale[env_ids] = torch.empty(
          len(env_ids), dtype=torch.float32, device=self.device
        ).uniform_(lo, hi)
      else:
        self._env_speed_scale[env_ids] = lo

  # --- Public properties matching ResidualTeleopBodyAction ---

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
  def init_handle_pos_w(self) -> torch.Tensor:
    return self._human.init_handle_pos_w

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
    if isinstance(env_ids, slice):
      self._hist.reset(None)
    else:
      self._hist.reset(env_ids)
    self._human.reset(env_ids)
    self._grasp.reset(env_ids)
    self._sample_speed_scale(env_ids)

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw_actions[:] = actions
    self._prev_residual_actions[:] = self._residual_actions

    pelvis_pos_w = self._entity.data.body_link_pos_w[:, self._pelvis_body_id]
    pelvis_quat_w = self._entity.data.body_link_quat_w[:, self._pelvis_body_id]
    anchor_quat_w = self._entity.data.body_link_quat_w[:, self._anchor_body_id]
    palm_pos_w = self._entity.data.site_pos_w[:, self._palm_site_id]
    handle_pos_w = self._basket.data.site_pos_w[:, self._handle_site_id]
    basket_quat_w = self._basket.data.root_link_quat_w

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

    _goal_21d, goal_670d = self._human.step(
      pelvis_pos_w=pelvis_pos_w,
      pelvis_quat_w=pelvis_quat_w,
      robot_anchor_quat_w=anchor_quat_w,
      handle_pos_w=handle_pos_w,
      basket_quat_w=basket_quat_w,
      grasp_latched=self._grasp.latched,
      speed_scale=self._env_speed_scale,
    )

    q_c = self._entity.data.joint_pos[:, self._body_joint_ids]
    qd_c = self._entity.data.joint_vel[:, self._body_joint_ids]
    p_frame = build_morphmimic_proprio_frame(
      q_canon=q_c,
      qd_canon=qd_c,
      default_joint_pos=self._base.default_joint_pos,
      imu_ang_vel_b=self._entity.data.root_link_ang_vel_b,
      projected_gravity_b=self._entity.data.projected_gravity_b,
      last_action=self._base_actions,
    )
    p_frame = torch.nan_to_num(p_frame, nan=0.0, posinf=0.0, neginf=0.0)
    goal_670d = torch.nan_to_num(goal_670d, nan=0.0, posinf=0.0, neginf=0.0)
    obs_hist = self._hist.push(p_frame)
    base_out = torch.nan_to_num(
      self._base(obs_hist, goal_670d), nan=0.0, posinf=0.0, neginf=0.0
    ).clamp(-10.0, 10.0)
    self._base_actions[:] = base_out
    self._total_actions[:] = self._base_actions + self._residual_actions

  def apply_actions(self) -> None:
    q_target = (
      self._base.default_joint_pos.unsqueeze(0)
      + self._base.action_scale.unsqueeze(0) * self._total_actions
    )
    self._entity.set_joint_position_target(q_target, joint_ids=self._body_joint_ids)

    self._grasp.update_and_apply(
      palm_pos_w=self._entity.data.site_pos_w[:, self._palm_site_id],
      palm_quat_w=self._entity.data.site_quat_w[:, self._palm_site_id],
      handle_pos_w=self._basket.data.site_pos_w[:, self._handle_site_id],
      basket_quat_w=self._basket.data.root_link_quat_w,
      index_pos_w=self._entity.data.body_link_pos_w[:, self._index_body_id],
      middle_pos_w=self._entity.data.body_link_pos_w[:, self._middle_body_id],
      thumb_pos_w=self._entity.data.body_link_pos_w[:, self._thumb_body_id],
    )


# ---------------------------------------------------------------------------
# 2. Skill 2 ActionTerm: Table B Place & Retreat with Frozen MorphMimic v0.1
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class ResidualMorphMimicPlaceBodyActionCfg(ActionTermCfg):
  """Stage 2 Skill 2 ActionTerm wrapping frozen MorphMimic v0.1 (`motion`)."""

  entity_name: str = "robot"
  basket_name: str = "basket"
  palm_site_name: str = "right_palm_grasp"
  handle_site_name: str = "basket_handle_center"
  morphmimic_pt_path: str | None = None
  alpha_upper: float = 0.35
  alpha_lower: float = 0.10
  table_b_gate_dist_on: float = 0.22
  table_b_gate_dist_off: float = 0.45
  direct_contact_gate: float = 1.0
  copilot_enabled: bool = True
  speed_scale_range: tuple[float, float] = (1.0, 1.0)
  """Per-env uniform randomization range ``(min, max)`` for Stage 1 motion speed."""
  human_cfg: SyntheticPlaceHumanCfg = field(
    default_factory=lambda: SyntheticPlaceHumanCfg(
      walk_kp_xy=1.5,
      max_vx=0.55,
      max_wz=0.70,
    )
  )
  release_cfg: AutoReleaseLatchCfg = field(default_factory=AutoReleaseLatchCfg)

  def build(self, env: ManagerBasedRlEnv) -> ResidualMorphMimicPlaceBodyAction:
    return ResidualMorphMimicPlaceBodyAction(self, env)


class ResidualMorphMimicPlaceBodyAction(ActionTerm):
  """29-DoF Skill 2 Place Residual Copilot ActionTerm wrapping MorphMimic v0.1."""

  cfg: ResidualMorphMimicPlaceBodyActionCfg
  _entity: Entity

  def __init__(self, cfg: ResidualMorphMimicPlaceBodyActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self._action_dim = 29

    self._body_joint_ids, self._body_joint_names, self._leg_joint_ids = (
      _resolve_canonical_body_joints(self._entity, self.device)
    )
    self._base = _load_or_dummy_morphmimic_base(cfg.morphmimic_pt_path, self.device)
    self._alpha = _resolve_asymmetric_alpha(
      self._body_joint_names, cfg.alpha_upper, cfg.alpha_lower, self.device
    )

    self._pelvis_body_id = self._entity.body_names.index("pelvis")
    self._anchor_body_id = self._entity.body_names.index("torso_link")
    self._palm_site_id = self._entity.site_names.index(cfg.palm_site_name)
    self._index_body_id = self._entity.body_names.index("right_hand_index_1_link")
    self._thumb_body_id = self._entity.body_names.index("right_hand_thumb_2_link")
    self._basket: Entity = env.scene[cfg.basket_name]
    self._handle_site_id = self._basket.site_names.index(cfg.handle_site_name)
    self._table_b_center_xy = torch.tensor(
      TABLE_B_CENTER_XY, device=self.device, dtype=torch.float32
    )

    self._human = SyntheticPlaceHumanMotionOperator(
      cfg=cfg.human_cfg,
      num_envs=self.num_envs,
      step_dt=env.step_dt,
      default_joint_pos=self._base.default_joint_pos,
      device=self.device,
    )
    self._release = AutoReleaseLatchController(
      cfg=cfg.release_cfg,
      robot=self._entity,
      num_envs=self.num_envs,
      step_dt=env.physics_dt,
      device=self.device,
    )
    self._hist = MorphMimicProprioHistory(num_envs=self.num_envs, device=self.device)

    self._raw_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._tanh_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._activation_gate = torch.zeros(self.num_envs, 1, device=self.device)
    self._workstation_gate = torch.zeros(self.num_envs, 1, device=self.device)
    self._prev_residual_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._residual_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._base_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._total_actions = torch.zeros(self.num_envs, 29, device=self.device)
    self._env_speed_scale = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)

  def _sample_speed_scale(self, env_ids: torch.Tensor | slice | None) -> None:
    lo, hi = float(self.cfg.speed_scale_range[0]), float(self.cfg.speed_scale_range[1])
    if env_ids is None or isinstance(env_ids, slice):
      if hi > lo:
        self._env_speed_scale.uniform_(lo, hi)
      else:
        self._env_speed_scale.fill_(lo)
    else:
      if hi > lo:
        self._env_speed_scale[env_ids] = torch.empty(
          len(env_ids), dtype=torch.float32, device=self.device
        ).uniform_(lo, hi)
      else:
        self._env_speed_scale[env_ids] = lo

  # --- Public properties matching ResidualTeleopPlaceBodyAction ---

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
  def retreat_dir_w(self) -> torch.Tensor:
    return self._release.retreat_dir_w

  @property
  def release_palm_pos_w(self) -> torch.Tensor:
    return self._release.release_palm_pos_w

  @property
  def release_basket_pos_w(self) -> torch.Tensor:
    return self._release.release_basket_pos_w

  @property
  def time_since_release(self) -> torch.Tensor:
    return self._release.time_since_release

  @property
  def alpha(self) -> torch.Tensor:
    return self._alpha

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
    if isinstance(env_ids, slice):
      self._hist.reset(None)
    else:
      self._hist.reset(env_ids)
    # Warm-start right-arm IK from Skill 2 carry posture
    q_rarm_carry = torch.tensor(
      [-0.80, -0.15, 0.0, 0.70, 1.50, 0.0, 0.0], device=self.device
    )
    self._human.reset(env_ids, init_rarm_q=q_rarm_carry)
    self._release.reset(env_ids)
    self._sample_speed_scale(env_ids)

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw_actions[:] = actions
    self._prev_residual_actions[:] = self._residual_actions

    pelvis_pos_w = self._entity.data.body_link_pos_w[:, self._pelvis_body_id]
    pelvis_quat_w = self._entity.data.body_link_quat_w[:, self._pelvis_body_id]
    anchor_quat_w = self._entity.data.body_link_quat_w[:, self._anchor_body_id]
    basket_pos_w = self._basket.data.root_link_pos_w
    basket_quat_w = self._basket.data.root_link_quat_w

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

    _goal_21d, goal_670d = self._human.step(
      pelvis_pos_w=pelvis_pos_w,
      pelvis_quat_w=pelvis_quat_w,
      robot_anchor_quat_w=anchor_quat_w,
      basket_quat_w=basket_quat_w,
      released=self._release.released,
      release_palm_pos_w=self._release.release_palm_pos_w,
      retreat_dir_w=self._release.retreat_dir_w,
      time_since_release=self._release.time_since_release,
      speed_scale=self._env_speed_scale,
    )

    q_c = self._entity.data.joint_pos[:, self._body_joint_ids]
    qd_c = self._entity.data.joint_vel[:, self._body_joint_ids]
    p_frame = build_morphmimic_proprio_frame(
      q_canon=q_c,
      qd_canon=qd_c,
      default_joint_pos=self._base.default_joint_pos,
      imu_ang_vel_b=self._entity.data.root_link_ang_vel_b,
      projected_gravity_b=self._entity.data.projected_gravity_b,
      last_action=self._base_actions,
    )
    p_frame = torch.nan_to_num(p_frame, nan=0.0, posinf=0.0, neginf=0.0)
    goal_670d = torch.nan_to_num(goal_670d, nan=0.0, posinf=0.0, neginf=0.0)
    obs_hist = self._hist.push(p_frame)
    base_out = torch.nan_to_num(
      self._base(obs_hist, goal_670d), nan=0.0, posinf=0.0, neginf=0.0
    ).clamp(-10.0, 10.0)
    self._base_actions[:] = base_out
    self._total_actions[:] = self._base_actions + self._residual_actions

  def apply_actions(self) -> None:
    q_target = (
      self._base.default_joint_pos.unsqueeze(0)
      + self._base.action_scale.unsqueeze(0) * self._total_actions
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
# 3. Side-Entry Arch Guidance Reward & Stage 2 Environment Config Builders
# ---------------------------------------------------------------------------


def side_arch_entry_reward(
  env: ManagerBasedRlEnv,
  robot_cfg: SceneEntityCfg,
  basket_cfg: SceneEntityCfg,
  action_name: str = "body_residual",
  near_dist: float = 0.28,
) -> torch.Tensor:
  """Dense additive shaping guiding the right hand to turn sideways and sweep
  through the hollow basket-handle arch plane (basket local x=0) rather than
  poking straight forward into the handle."""
  robot: Entity = env.scene[robot_cfg.name]
  basket: Entity = env.scene[basket_cfg.name]
  palm_id = robot.site_names.index(robot_cfg.site_names[0])
  handle_id = basket.site_names.index(basket_cfg.site_names[0])

  palm_pos_w = robot.data.site_pos_w[:, palm_id]
  palm_quat_w = robot.data.site_quat_w[:, palm_id]
  handle_pos_w = basket.data.site_pos_w[:, handle_id]
  basket_quat_w = basket.data.root_link_quat_w

  dist = torch.norm(handle_pos_w - palm_pos_w, dim=-1)
  near_gate = torch.clamp(1.0 - dist / near_dist, 0.0, 1.0)

  # 1. Sideways palm-axis alignment with the handle top bar (local Y)
  z_loc = torch.zeros_like(palm_pos_w)
  z_loc[:, 2] = 1.0
  y_loc = torch.zeros_like(palm_pos_w)
  y_loc[:, 1] = 1.0
  palm_z_w = quat_apply(palm_quat_w, z_loc)
  handle_y_w = quat_apply(basket_quat_w, y_loc)
  side_align = torch.abs(torch.sum(palm_z_w * handle_y_w, dim=-1))

  term = env.action_manager.get_term(action_name)
  idx_pos_w = robot.data.body_link_pos_w[:, term._index_body_id]
  mid_pos_w = robot.data.body_link_pos_w[:, term._middle_body_id]
  thb_pos_w = robot.data.body_link_pos_w[:, term._thumb_body_id]

  idx_rel = quat_apply_inverse(basket_quat_w, idx_pos_w - handle_pos_w)
  mid_rel = quat_apply_inverse(basket_quat_w, mid_pos_w - handle_pos_w)
  thb_rel = quat_apply_inverse(basket_quat_w, thb_pos_w - handle_pos_w)

  # 2. Fingers centered inside the hollow arch opening (|y| <= 0.05 m)
  y_err = torch.clamp(idx_rel[:, 1].abs() - 0.045, min=0.0) + torch.clamp(
    mid_rel[:, 1].abs() - 0.045, min=0.0
  )
  y_in_arch = torch.exp(-y_err / 0.04)

  # 3. Fingers lowered into the arch opening (below top bar)
  z_err = torch.clamp(idx_rel[:, 2] - 0.015, min=0.0) + torch.clamp(
    mid_rel[:, 2] - 0.015, min=0.0
  )
  below_bar = torch.exp(-z_err / 0.04)

  # 4. Smooth reward for fingers penetrating across x=0 opposite the thumb
  same_side = torch.sigmoid(60.0 * (idx_rel[:, 0] * mid_rel[:, 0] - 0.0001))
  fingers_mean_x = 0.5 * (idx_rel[:, 0] + mid_rel[:, 0])
  thumb_opp = torch.sigmoid(-60.0 * (thb_rel[:, 0] * fingers_mean_x))
  cross_plane = same_side * thumb_opp

  return near_gate * (
    0.30 * side_align + 0.25 * y_in_arch + 0.20 * below_bar + 0.25 * cross_plane
  )


def g1_basket_morphmimic_copilot_v1_env_cfg(
  play: bool = False,
  morphmimic_pt_path: str | None = None,
  copilot_enabled: bool = True,
  human_noise_scale: float = 1.0,
  speed_scale_range: tuple[float, float] = (1.0, 1.0),
) -> ManagerBasedRlEnvCfg:
  """Skill 1 env cfg backed by frozen MorphMimic v0.1 (`motion` interface)."""
  cfg = g1_basket_copilot_v1_env_cfg(
    play=play,
    stage1_checkpoint_dir=None,
    copilot_enabled=copilot_enabled,
    human_noise_scale=human_noise_scale,
  )
  cfg.sim.mujoco.ls_iterations = 40
  robot_cfg = get_g1_dex3_morphmimic_robot_cfg()
  # Keep exact Table A approach spawn pose & facing (-Y, yaw = -pi/2)
  robot_cfg.init_state.pos = (0.35, 0.28, 0.76)
  robot_cfg.init_state.rot = (0.7071068, 0.0, 0.0, -0.7071068)
  cfg.scene.entities["robot"] = robot_cfg

  cfg.actions = {
    "body_residual": ResidualMorphMimicBodyActionCfg(
      entity_name="robot",
      basket_name="basket",
      palm_site_name="right_palm_grasp",
      handle_site_name="basket_handle_center",
      morphmimic_pt_path=morphmimic_pt_path,
      alpha_upper=0.60,
      alpha_lower=0.10,
      copilot_enabled=copilot_enabled,
      speed_scale_range=speed_scale_range,
      human_cfg=SyntheticHumanCfg(
        standoff_offset_y=0.36,
        walk_kp_xy=2.0,
        max_vx=0.65,
        max_wz=0.80,
        noise_scale=human_noise_scale,
      ),
    )
  }

  # Strengthen side-entry through-arch guidance so the hand turns sideways and
  # sweeps through the basket handle arch instead of poking straight forward.
  cfg.rewards["align_grip_axis"].weight = 3.5
  cfg.rewards["align_grip_axis"].params["near_dist"] = 0.28
  cfg.rewards["through_arch_grasp"].weight = 5.0
  cfg.rewards["through_arch_grasp"].params["near_dist"] = 0.22
  cfg.rewards["auto_grasp_latch"].weight = 4.0
  cfg.rewards["side_arch_entry"] = RewardTermCfg(
    func=side_arch_entry_reward,
    weight=3.0,
    params={
      "robot_cfg": SceneEntityCfg("robot", site_names=("right_palm_grasp",)),
      "basket_cfg": SceneEntityCfg("basket", site_names=("basket_handle_center",)),
      "action_name": "body_residual",
      "near_dist": 0.28,
    },
  )
  return cfg


def g1_basket_morphmimic_place_copilot_v1_env_cfg(
  play: bool = False,
  morphmimic_pt_path: str | None = None,
  copilot_enabled: bool = True,
  human_noise_scale: float = 1.0,
  speed_scale_range: tuple[float, float] = (1.0, 1.0),
) -> ManagerBasedRlEnvCfg:
  """Skill 2 env cfg backed by frozen MorphMimic v0.1 (`motion` interface)."""
  cfg = g1_basket_place_copilot_v1_env_cfg(
    play=play,
    stage1_checkpoint_dir=None,
    copilot_enabled=copilot_enabled,
    human_noise_scale=human_noise_scale,
  )
  robot_cfg = get_g1_dex3_morphmimic_robot_cfg()
  robot_cfg.init_state.pos = (1.50, 0.65, 0.76)
  robot_cfg.init_state.rot = (0.7071068, 0.0, 0.0, -0.7071068)
  robot_cfg.init_state.joint_pos = {
    ".*_hip_pitch_joint": -0.312,
    ".*_knee_joint": 0.669,
    ".*_ankle_pitch_joint": -0.363,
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
  cfg.sim.mujoco.ls_iterations = 40
  cfg.scene.entities["robot"] = robot_cfg

  cfg.actions = {
    "body_residual": ResidualMorphMimicPlaceBodyActionCfg(
      entity_name="robot",
      basket_name="basket",
      palm_site_name="right_palm_grasp",
      handle_site_name="basket_handle_center",
      morphmimic_pt_path=morphmimic_pt_path,
      copilot_enabled=copilot_enabled,
      speed_scale_range=speed_scale_range,
      human_cfg=SyntheticPlaceHumanCfg(
        walk_kp_xy=1.5,
        max_vx=0.55,
        max_wz=0.70,
        noise_scale=human_noise_scale,
      ),
    )
  }
  return cfg
