"""End-to-end (Skill 1 -> Transit -> Skill 2) chaining for MorphMimic v0.1 base.

Subclasses ``ResidualTeleopE2EBodyAction`` to preserve the exact verified 3-phase
zero-reset state machine (Table A grasp -> corridor carry + shortest-angle CW -90 deg
turn -> Table B place & two-step retreat), replacing Stage 1 v2 with the frozen
MorphMimic v0.1 ``action_motion`` policy and 670D ``MotionCommandAdapter``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.envs import ManagerBasedRlEnvCfg

from .assets import RIGHT_HAND_CLOSED_TARGETS
from .copilot import _resolve_asymmetric_alpha
from .e2e_copilot import (
  ResidualTeleopE2EBodyAction,
  ResidualTeleopE2EBodyActionCfg,
  g1_basket_e2e_copilot_v1_env_cfg,
)
from .morphmimic_base import (
  MorphMimicProprioHistory,
  build_morphmimic_proprio_frame,
  get_g1_dex3_morphmimic_robot_cfg,
)
from .morphmimic_copilot import (
  _load_or_dummy_morphmimic_base,
  _resolve_canonical_body_joints,
)
from .morphmimic_motion_human import MotionCommandAdapter

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class ResidualMorphMimicE2EBodyActionCfg(ResidualTeleopE2EBodyActionCfg):
  """E2E ActionTerm config backed by frozen MorphMimic v0.1 (`motion`)."""

  morphmimic_pt_path: str | None = None
  """Path to unpacked ``morphmimic_g1_motion.pt`` (auto-resolves default if None)."""
  speed_scale_range: tuple[float, float] = (1.0, 1.0)
  """Per-env uniform randomization range ``(min, max)`` for Stage 1 motion speed."""

  def build(self, env: ManagerBasedRlEnv) -> ResidualMorphMimicE2EBodyAction:
    return ResidualMorphMimicE2EBodyAction(self, env)


class ResidualMorphMimicE2EBodyAction(ResidualTeleopE2EBodyAction):
  """Zero-reset E2E ActionTerm wrapping frozen MorphMimic v0.1 (`motion`)."""

  cfg: ResidualMorphMimicE2EBodyActionCfg

  def __init__(self, cfg: ResidualMorphMimicE2EBodyActionCfg, env: ManagerBasedRlEnv):
    # Initialize parent with dummy Stage 1 v2 base, then swap to MorphMimic v0.1.
    cfg.stage1_checkpoint_dir = None
    super().__init__(cfg=cfg, env=env)

    self._body_joint_ids, self._body_joint_names, self._leg_joint_ids = (
      _resolve_canonical_body_joints(self._entity, self.device)
    )
    self._anchor_body_id = self._entity.body_names.index("torso_link")
    self._mm_base = _load_or_dummy_morphmimic_base(cfg.morphmimic_pt_path, self.device)
    self._default_joint_pos_s1 = self._mm_base.default_joint_pos.clone()
    self._action_scale = self._mm_base.action_scale.clone()

    # Re-resolve per-joint bounds & transit lift bias in exact canonical 29-joint order
    self._alpha_s1 = _resolve_asymmetric_alpha(
      self._body_joint_names, cfg.skill1_alpha_upper, cfg.alpha_lower, self.device
    )
    for j_idx, j_name in enumerate(self._body_joint_names):
      if "wrist_pitch" in j_name or "wrist_yaw" in j_name:
        self._alpha_s1[j_idx] = self._alpha_s1[j_idx] * 3.5
    self._alpha = _resolve_asymmetric_alpha(
      self._body_joint_names, cfg.alpha_upper, cfg.alpha_lower, self.device
    )
    self._transit_scale_vec = _resolve_asymmetric_alpha(
      self._body_joint_names,
      cfg.transit_upper_scale,
      cfg.transit_lower_scale,
      self.device,
    )
    for j_idx, j_name in enumerate(self._body_joint_names):
      if "waist" in j_name:
        self._transit_scale_vec[j_idx] = 0.0

    self._transit_lift_bias = torch.zeros(29, device=self.device)
    sp_idx = self._body_joint_names.index("right_shoulder_pitch_joint")
    el_idx = self._body_joint_names.index("right_elbow_joint")
    self._transit_lift_bias[sp_idx] = -0.50 / float(self._action_scale[sp_idx])
    self._transit_lift_bias[el_idx] = -0.40 / float(self._action_scale[el_idx])

    # Align Skill 2 joint_pos_rel reference with MorphMimic Skill 2 init posture
    s2_defaults = self._entity.data.default_joint_pos[0].clone()
    s2_overrides = {
      "right_shoulder_pitch_joint": -0.80,
      "right_shoulder_roll_joint": -0.15,
      "right_elbow_joint": 0.70,
      "right_wrist_roll_joint": 1.50,
      **RIGHT_HAND_CLOSED_TARGETS,
    }
    for jname, val in s2_overrides.items():
      if jname in self._entity.joint_names:
        s2_defaults[self._entity.joint_names.index(jname)] = float(val)
    self._default_joint_pos_s2_all = s2_defaults

    self._mm_hist = MorphMimicProprioHistory(num_envs=self.num_envs, device=self.device)
    self._mm_adapter = MotionCommandAdapter(
      num_envs=self.num_envs,
      step_dt=env.step_dt,
      default_joint_pos=self._mm_base.default_joint_pos,
      device=self.device,
    )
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

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    self._sample_speed_scale(env_ids)
    if env_ids is None or isinstance(env_ids, slice):
      self._mm_hist.reset(None)
      self._mm_adapter.reset(None)
    else:
      self._mm_hist.reset(env_ids)
      self._mm_adapter.reset(env_ids)

  def _build_stage1_obs_frame(self) -> torch.Tensor:
    q_c = self._entity.data.joint_pos[:, self._body_joint_ids]
    qd_c = self._entity.data.joint_vel[:, self._body_joint_ids]
    return build_morphmimic_proprio_frame(
      q_canon=q_c,
      qd_canon=qd_c,
      default_joint_pos=self._mm_base.default_joint_pos,
      imu_ang_vel_b=self._entity.data.root_link_ang_vel_b,
      projected_gravity_b=self._entity.data.projected_gravity_b,
      last_action=self._base_actions,
    )

  def _update_history(self, obs_frame: torch.Tensor) -> None:
    self._mm_obs_hist = self._mm_hist.push(obs_frame)

  def process_actions(self, actions: torch.Tensor) -> None:
    # Run parent phase machine, gates, residuals, and 21D human_goal computation;
    # parent's dummy self._base writes zeros to self._base_actions, which we immediately
    # replace with FrozenMorphMimicMotionBase(930D history, 670D goal_motion).
    prev_base = self._base_actions.clone()
    super().process_actions(actions)

    # Rebuild proprio frame with the real previous MorphMimic base action
    pelvis_pos_w = self._entity.data.body_link_pos_w[:, self._pelvis_body_id]
    pelvis_quat_w = self._entity.data.body_link_quat_w[:, self._pelvis_body_id]
    anchor_quat_w = self._entity.data.body_link_quat_w[:, self._anchor_body_id]

    # Keep Copilot's observed human_teleop_goal[:, :3] aligned with the actual
    # speed-scaled velocity command sent to the MorphMimic base.
    self._human_goal[:, :3] = self._human_goal[:, :3] * self._env_speed_scale.unsqueeze(-1)
    goal_670d = self._mm_adapter.compute(
      goal_21d=self._human_goal,
      pelvis_pos_w=pelvis_pos_w,
      pelvis_quat_w=pelvis_quat_w,
      robot_anchor_quat_w=anchor_quat_w,
      speed_scale=self._env_speed_scale,
    )
    # Note: super().process_actions already pushed a frame using prev_base (before zeroing)
    # because _build_stage1_obs_frame ran before self._base(...) overwrote self._base_actions.
    del prev_base
    self._base_actions[:] = self._mm_base(self._mm_obs_hist, goal_670d)
    self._total_actions[:] = self._base_actions + self._residual_actions


def g1_basket_morphmimic_e2e_copilot_v1_env_cfg(
  *,
  morphmimic_pt_path: str | None = None,
  copilot_enabled: bool = True,
  human_noise_scale: float = 1.0,
  episode_length_s: float = 36.0,
  handoff_min_lift_m: float = 0.06,
  handoff_max_dist_m: float = 0.08,
  handoff_dwell_s: float = 0.30,
  handoff_goal_blend_s: float = 0.60,
  handoff_residual_blend_s: float = 0.30,
  transit_upper_scale: float = 0.50,
  transit_lower_scale: float = 0.0,
  max_carry_s: float = 5.5,
  skill1_alpha_upper: float = 0.60,
  speed_scale_range: tuple[float, float] = (1.0, 1.0),
) -> ManagerBasedRlEnvCfg:
  """Create E2E Skill 1 -> Transit -> Skill 2 env cfg backed by MorphMimic v0.1."""
  cfg = g1_basket_e2e_copilot_v1_env_cfg(
    stage1_checkpoint_dir=None,
    copilot_enabled=copilot_enabled,
    human_noise_scale=human_noise_scale,
    episode_length_s=episode_length_s,
    handoff_min_lift_m=handoff_min_lift_m,
    handoff_max_dist_m=handoff_max_dist_m,
    handoff_dwell_s=handoff_dwell_s,
    handoff_goal_blend_s=handoff_goal_blend_s,
    handoff_residual_blend_s=handoff_residual_blend_s,
    transit_upper_scale=transit_upper_scale,
    transit_lower_scale=transit_lower_scale,
    max_carry_s=max_carry_s,
  )
  robot_cfg = get_g1_dex3_morphmimic_robot_cfg()
  robot_cfg.init_state.pos = (0.35, 0.28, 0.76)
  robot_cfg.init_state.rot = (0.7071068, 0.0, 0.0, -0.7071068)
  cfg.sim.mujoco.ls_iterations = 40
  cfg.scene.entities["robot"] = robot_cfg

  old_act = cfg.actions["body_residual"]
  old_act.skill1_human_cfg.standoff_offset_y = 0.36
  old_act.skill1_human_cfg.walk_kp_xy = 2.0
  old_act.skill1_human_cfg.max_vx = 0.65
  old_act.skill1_human_cfg.max_wz = 0.80
  old_act.skill2_human_cfg.walk_kp_xy = 1.5
  old_act.skill2_human_cfg.max_vx = 0.55
  old_act.skill2_human_cfg.max_wz = 0.70

  cfg.actions = {
    "body_residual": ResidualMorphMimicE2EBodyActionCfg(
      entity_name="robot",
      basket_name="basket",
      palm_site_name="right_palm_grasp",
      handle_site_name="basket_handle_center",
      morphmimic_pt_path=morphmimic_pt_path,
      speed_scale_range=speed_scale_range,
      skill1_alpha_upper=skill1_alpha_upper,
      alpha_upper=0.35,
      alpha_lower=0.10,
      copilot_enabled=copilot_enabled,
      handoff_min_lift_m=handoff_min_lift_m,
      handoff_max_dist_m=handoff_max_dist_m,
      handoff_dwell_s=handoff_dwell_s,
      handoff_goal_blend_s=handoff_goal_blend_s,
      handoff_residual_blend_s=handoff_residual_blend_s,
      transit_target_x=1.68,
      transit_target_y=0.50,
      transit_entry_radius=0.24,
      transit_fallback_min_x=1.50,
      transit_facing_yaw_tol=0.20,
      transit_upper_scale=transit_upper_scale,
      transit_lower_scale=transit_lower_scale,
      skill1_human_cfg=old_act.skill1_human_cfg,
      skill2_human_cfg=old_act.skill2_human_cfg,
    )
  }
  return cfg
