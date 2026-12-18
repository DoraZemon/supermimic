"""Simulation bindings for the shared frozen MorphMimic policy."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import (
  G1_ACTUATOR_4010,
  G1_ACTUATOR_5020,
  G1_ACTUATOR_7520_14,
  G1_ACTUATOR_7520_22,
  G1_ACTUATOR_ANKLE,
)
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_inv, quat_mul, yaw_quat

from supermimic.copilot.motion_policy import (  # noqa: F401 - preserve the simulation API
  MORPHMIMIC_GOAL_DIM,
  MORPHMIMIC_GOAL_FRAME_DIM,
  MORPHMIMIC_GOAL_K,
  MORPHMIMIC_HIST_LEN,
  MORPHMIMIC_MORPH_DIM,
  MORPHMIMIC_NORM_EPS,
  MORPHMIMIC_NUM_JOINTS,
  MORPHMIMIC_OBS_HIST_DIM,
  MORPHMIMIC_PROPRIO_DIM,
  FrozenMorphMimicMotionBase,
)

from .assets import (
  DEX3_FINGER_ACTUATOR,
  DEX3_THUMB0_ACTUATOR,
  get_g1_dex3_spec,
)


def rot6d_from_quat_torch(q: torch.Tensor) -> torch.Tensor:
  """First two rotation-matrix columns, row-major ``[r00, r01, r10, r11, r20, r21]``.

  Mirrors MorphMimic ``deploy/sim2sim/obs.py::rot6d`` (wxyz quaternion convention).
  """
  r, i, j, k = q.unbind(dim=-1)
  s = 2.0 / torch.sum(q * q, dim=-1).clamp(min=1e-12)
  return torch.stack(
    (
      1.0 - s * (j * j + k * k),
      s * (i * j - k * r),
      s * (i * j + k * r),
      1.0 - s * (i * i + k * k),
      s * (i * k - j * r),
      s * (j * k + i * r),
    ),
    dim=-1,
  )


def build_morphmimic_proprio_frame(
  *,
  q_canon: torch.Tensor,
  qd_canon: torch.Tensor,
  default_joint_pos: torch.Tensor,
  imu_ang_vel_b: torch.Tensor,
  projected_gravity_b: torch.Tensor,
  last_action: torch.Tensor,
) -> torch.Tensor:
  """Build batched 93D MorphMimic proprioception frame ``[B, 93]``."""
  q_rel = q_canon - default_joint_pos.unsqueeze(0)
  return torch.cat(
    (q_rel, qd_canon, imu_ang_vel_b, projected_gravity_b, last_action), dim=-1
  )


def build_morphmimic_goal_motion(
  *,
  ref_q: torch.Tensor,
  ref_qd: torch.Tensor,
  ref_root_pos_w: torch.Tensor,
  ref_root_quat_w: torch.Tensor,
  ref_anchor_pos_w: torch.Tensor,
  ref_anchor_quat_w: torch.Tensor,
  robot_anchor_quat_w: torch.Tensor,
) -> torch.Tensor:
  """Build batched 670D MorphMimic ``goal_motion`` (``anchor='reference'``).

  Args:
    ref_q: ``[B, K, 29]`` reference canonical joint positions.
    ref_qd: ``[B, K, 29]`` reference canonical joint velocities.
    ref_root_pos_w: ``[B, K, 3]`` reference pelvis world positions.
    ref_root_quat_w: ``[B, K, 4]`` reference pelvis world quaternions (wxyz).
    ref_anchor_pos_w: ``[B, K, 3]`` reference torso_link world positions.
    ref_anchor_quat_w: ``[B, K, 4]`` reference torso_link world quaternions (wxyz).
    robot_anchor_quat_w: ``[B, 4]`` current robot torso_link world quaternion (wxyz).

  Returns:
    ``[B, K * 67]`` float32 motion goal tensor.
  """
  bsz, k_steps, _ = ref_q.shape
  ref_yaw = yaw_quat(ref_root_quat_w[:, 0, :])  # [B, 4]
  origin = torch.zeros_like(ref_root_pos_w[:, 0, :])
  origin[:, :2] = ref_root_pos_w[:, 0, :2]

  delta_pos = ref_anchor_pos_w - origin.unsqueeze(1)  # [B, K, 3]
  ref_yaw_exp = ref_yaw.unsqueeze(1).expand(bsz, k_steps, 4)
  anchor_pos = quat_apply_inverse(
    ref_yaw_exp.reshape(-1, 4), delta_pos.reshape(-1, 3)
  ).reshape(bsz, k_steps, 3)

  inv_robot_q = quat_inv(robot_anchor_quat_w).unsqueeze(1).expand(bsz, k_steps, 4)
  anchor_rel = quat_mul(
    inv_robot_q.reshape(-1, 4), ref_anchor_quat_w.reshape(-1, 4)
  ).reshape(bsz, k_steps, 4)
  anchor_rot6d = rot6d_from_quat_torch(anchor_rel)  # [B, K, 6]

  frames = torch.cat((ref_q, ref_qd, anchor_pos, anchor_rot6d), dim=-1)
  return frames.reshape(bsz, k_steps * MORPHMIMIC_GOAL_FRAME_DIM)


class MorphMimicProprioHistory:
  """Batched GPU proprioception history buffer (10 frames, oldest first).

  Matches MorphMimic ``ObsHistory.reset`` / ``deploy/sim2sim/obs.py::History``:
  on reset for ``env_ids``, the first pushed frame fills all 10 slots.
  """

  def __init__(
    self,
    num_envs: int,
    device: str | torch.device,
    length: int = MORPHMIMIC_HIST_LEN,
    frame_dim: int = MORPHMIMIC_PROPRIO_DIM,
  ) -> None:
    self.num_envs = num_envs
    self.length = length
    self.frame_dim = frame_dim
    self.device = torch.device(device)
    self._buf = torch.zeros((num_envs, length, frame_dim), device=self.device)
    self._needs_fill = torch.ones(num_envs, dtype=torch.bool, device=self.device)

  def reset(self, env_ids: torch.Tensor | None = None) -> None:
    if env_ids is None:
      self._buf.zero_()
      self._needs_fill.fill_(True)
    elif env_ids.numel() > 0:
      self._buf[env_ids] = 0.0
      self._needs_fill[env_ids] = True

  def push(self, frame: torch.Tensor) -> torch.Tensor:
    """Push ``[B, 93]`` frame and return flattened ``[B, 930]`` history (oldest first)."""
    if self._needs_fill.any():
      fill_ids = torch.nonzero(self._needs_fill, as_tuple=False).flatten()
      self._buf[fill_ids] = frame[fill_ids].unsqueeze(1).expand(-1, self.length, -1)
      self._needs_fill[fill_ids] = False
      keep_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
      keep_mask[fill_ids] = False
      if keep_mask.any():
        keep_ids = torch.nonzero(keep_mask, as_tuple=False).flatten()
        self._buf[keep_ids, :-1] = self._buf[keep_ids, 1:].clone()
        self._buf[keep_ids, -1] = frame[keep_ids]
    else:
      self._buf[:, :-1] = self._buf[:, 1:].clone()
      self._buf[:, -1] = frame
    return self._buf.reshape(self.num_envs, self.length * self.frame_dim)


@dataclass(frozen=True)
class MorphMimicRobotConstants:
  """Robot constants extracted from ``g1_amber.json``."""

  robot_name: str
  canonical_joint_names: tuple[str, ...]
  default_joint_pos: tuple[float, ...]
  action_scale: tuple[float, ...]
  kp: tuple[float, ...]
  kd: tuple[float, ...]
  effort_limit: tuple[float, ...]
  physics_dt: float
  decimation: int
  anchor_body: str
  imu_body: str
  root_body: str


def load_morphmimic_robot_constants(json_path: str | Path) -> MorphMimicRobotConstants:
  """Load ``g1_amber.json`` robot constants."""
  data = json.loads(Path(json_path).read_text())
  r = data["robot"]
  return MorphMimicRobotConstants(
    robot_name=str(r["robot"]),
    canonical_joint_names=tuple(r["canonical_joint_names"]),
    default_joint_pos=tuple(float(x) for x in r["default_joint_pos"]),
    action_scale=tuple(float(x) for x in r["action_scale"]),
    kp=tuple(float(x) for x in r["pd"]["kp"]),
    kd=tuple(float(x) for x in r["pd"]["kd"]),
    effort_limit=tuple(float(x) for x in r["pd"]["effort_limit"]),
    physics_dt=float(r["timing"]["physics_dt"]),
    decimation=int(r["timing"]["decimation"]),
    anchor_body=str(r["anchor_body"]),
    imu_body=str(r["imu_body"]),
    root_body=str(r["root_body"]),
  )


# ---------------------------------------------------------------------------
# G1 + Dex3-1 articulation aligned with ``g1_amber.json`` PD parameters
# ---------------------------------------------------------------------------

# In ``g1_amber.json``, waist_roll & waist_pitch have kd=3.0 (vs 1.8144 in standard mjlab G1).
G1_AMBER_WAIST_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=(r"waist_pitch_joint", r"waist_roll_joint"),
  stiffness=28.50124619574858,
  damping=3.0,
  effort_limit=50.0,
  armature=0.00721945,
)

G1_DEX3_MORPHMIMIC_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    G1_ACTUATOR_5020,
    G1_ACTUATOR_7520_14,
    G1_ACTUATOR_7520_22,
    G1_ACTUATOR_4010,
    G1_AMBER_WAIST_ACTUATOR,
    G1_ACTUATOR_ANKLE,
    DEX3_THUMB0_ACTUATOR,
    DEX3_FINGER_ACTUATOR,
  ),
  soft_joint_pos_limit_factor=0.9,
)

G1_MORPHMIMIC_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.76),
  rot=(1.0, 0.0, 0.0, 0.0),
  joint_pos={
    ".*_hip_pitch_joint": -0.312,
    ".*_knee_joint": 0.669,
    ".*_ankle_pitch_joint": -0.363,
    ".*_elbow_joint": 0.60,
    "left_shoulder_roll_joint": 0.20,
    "left_shoulder_pitch_joint": 0.20,
    "right_shoulder_roll_joint": -0.20,
    "right_shoulder_pitch_joint": 0.20,
    ".*_hand_.*_joint": 0.0,
  },
  joint_vel={".*": 0.0},
)


def get_g1_dex3_morphmimic_robot_cfg() -> EntityCfg:
  """Create G1 29-DoF + Dex3-1 ``EntityCfg`` aligned with MorphMimic ``g1_amber.json``."""
  return EntityCfg(
    init_state=copy.deepcopy(G1_MORPHMIMIC_INIT_STATE),
    spec_fn=get_g1_dex3_spec,
    articulation=G1_DEX3_MORPHMIMIC_ARTICULATION,
  )
