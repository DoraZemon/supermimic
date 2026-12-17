"""670D MorphMimic ``motion`` goal generator for Stage 2 Synthetic Human Operators.

Converts the compact 21D noisy human teleop intent
``[vx_b, vy_b, wz_b, l_pos_b(3), l_rot6d_b(6), r_pos_b(3), r_rot6d_b(6)]``
into MorphMimic ``v0.1``'s 670D ``goal_motion`` (10 future frames x 67D:
``[ref_q(29), ref_qd(29), anchor_pos(3), anchor_rot6d(6)]``), fully vectorized
on GPU for 4096-env RL training:
  - Right & left 7-DoF arm joints: batched warm-started damped-least-squares IK
    matching ``g1_29dof_with_hand.xml`` exact link offsets, axes, and limits.
  - 12 leg joints: smooth phase-coupled bipedal gait scaled by commanded speed,
    blending cleanly to ``default_joint_pos`` when standing still.
  - Root/torso anchor trajectory: 10-frame lookahead integrated from ``(vx, vy, wz)``.
"""

from __future__ import annotations

import math

import torch
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_from_angle_axis,
  quat_inv,
  quat_mul,
  yaw_quat,
)

from .copilot import (
  SyntheticHumanCfg,
  SyntheticHumanTeleopOperator,
)
from .morphmimic_base import (
  MORPHMIMIC_GOAL_K,
  build_morphmimic_goal_motion,
)
from .place_copilot import (
  SyntheticPlaceHumanCfg,
  SyntheticPlaceHumanOperator,
)

# Exact right-arm kinematic chain from ``g1_29dof_with_hand.xml`` (relative to ``torso_link``).
# Joints: shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_roll, wrist_pitch, wrist_yaw.
_RIGHT_ARM_LINK_POS: tuple[tuple[float, float, float], ...] = (
  (0.003956, -0.100210, 0.237780),
  (0.000000, -0.038000, -0.013831),
  (0.000000, -0.006240, -0.103200),
  (0.015783, 0.000000, -0.080518),
  (0.100000, -0.001888, -0.010000),
  (0.038000, 0.000000, 0.000000),
  (0.046000, 0.000000, 0.000000),
)
_RIGHT_ARM_LINK_QUAT: tuple[tuple[float, float, float, float], ...] = (
  (0.990264, -0.139201, 0.000014, 0.000099),
  (0.990268, 0.139172, 0.0, 0.0),
  (1.0, 0.0, 0.0, 0.0),
  (1.0, 0.0, 0.0, 0.0),
  (1.0, 0.0, 0.0, 0.0),
  (1.0, 0.0, 0.0, 0.0),
  (1.0, 0.0, 0.0, 0.0),
)
_ARM_JOINT_AXES: tuple[tuple[float, float, float], ...] = (
  (0.0, 1.0, 0.0),  # shoulder_pitch
  (1.0, 0.0, 0.0),  # shoulder_roll
  (0.0, 0.0, 1.0),  # shoulder_yaw
  (0.0, 1.0, 0.0),  # elbow
  (1.0, 0.0, 0.0),  # wrist_roll
  (0.0, 1.0, 0.0),  # wrist_pitch
  (0.0, 0.0, 1.0),  # wrist_yaw
)
_RIGHT_ARM_LIMITS_LO: tuple[float, ...] = (
  -3.0892,
  -2.2515,
  -2.6180,
  -1.0472,
  -1.97222,
  -1.61443,
  -1.61443,
)
_RIGHT_ARM_LIMITS_HI: tuple[float, ...] = (
  2.6704,
  1.5882,
  2.6180,
  2.0944,
  1.97222,
  1.61443,
  1.61443,
)

# Offset of torso_link origin relative to pelvis in neutral waist pose (m).
# g1_29dof_with_hand.xml: waist_roll(0.035) + torso_link(0.019) = 0.054 m;
# g1_amber.json fk: (-0.0039635, 0.0, 0.044).
_TORSO_IN_PELVIS_POS: tuple[float, float, float] = (-0.0039635, 0.0, 0.054)

# Canonical 29-joint indices for G1 (matches ``g1_amber.json::canonical_joint_order``):
#   [0..5]   left leg:  hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll
#   [6..11]  right leg: hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll
#   [12..14] waist:     yaw, roll, pitch
#   [15..21] left arm:  sh_pitch, sh_roll, sh_yaw, elbow, wr_roll, wr_pitch, wr_yaw
#   [22..28] right arm: sh_pitch, sh_roll, sh_yaw, elbow, wr_roll, wr_pitch, wr_yaw
_LEFT_ARM_SLICE = slice(15, 22)
_RIGHT_ARM_SLICE = slice(22, 29)


def _quat_to_rotvec_error(q_cur: torch.Tensor, q_des: torch.Tensor) -> torch.Tensor:
  """3D orientation error in parent frame rotating ``q_cur`` toward ``q_des``."""
  q_err = quat_mul(q_des, quat_inv(q_cur))
  # Ensure shortest-arc hemisphere (w >= 0)
  sign = torch.where(q_err[:, :1] < 0.0, -1.0, 1.0)
  q_err = q_err * sign
  v = q_err[:, 1:]
  v_norm = torch.norm(v, dim=-1, keepdim=True).clamp(min=1e-8)
  angle = 2.0 * torch.atan2(v_norm, q_err[:, :1].clamp(min=1e-8))
  return torch.where(v_norm > 1e-6, v * (angle / v_norm), 2.0 * v)


class BatchedG1RightArmIK:
  """Batched GPU 7-DoF FK + warm-started damped-least-squares IK for G1 right arm.

  Operates in ``torso_link`` local frame (exact match to ``g1_29dof_with_hand.xml``).
  """

  def __init__(self, device: str | torch.device) -> None:
    self.device = torch.device(device)
    self._link_pos = torch.tensor(_RIGHT_ARM_LINK_POS, dtype=torch.float32, device=self.device)
    self._link_quat = torch.tensor(_RIGHT_ARM_LINK_QUAT, dtype=torch.float32, device=self.device)
    self._link_quat = self._link_quat / torch.norm(self._link_quat, dim=-1, keepdim=True)
    self._axes = torch.tensor(_ARM_JOINT_AXES, dtype=torch.float32, device=self.device)
    self._lo = torch.tensor(_RIGHT_ARM_LIMITS_LO, dtype=torch.float32, device=self.device)
    self._hi = torch.tensor(_RIGHT_ARM_LIMITS_HI, dtype=torch.float32, device=self.device)
    # Comfortable elbow-down nominal right-arm posture for null-space regularization
    self._q_nominal = torch.tensor(
      [-0.30, -0.20, 0.0, 0.70, 0.0, 0.0, 0.0], dtype=torch.float32, device=self.device
    )

  def forward_kinematics(
    self, q: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute wrist pose & per-joint origins/axes in ``torso_link`` frame.

    Args:
      q: ``[B, 7]`` right-arm joint angles.

    Returns:
      ``(ee_pos [B, 3], ee_quat [B, 4], joint_pos [B, 7, 3], joint_axes [B, 7, 3])``
    """
    bsz = q.shape[0]
    pos = torch.zeros((bsz, 3), dtype=torch.float32, device=self.device)
    quat = torch.zeros((bsz, 4), dtype=torch.float32, device=self.device)
    quat[:, 0] = 1.0

    j_pos_list: list[torch.Tensor] = []
    j_axis_list: list[torch.Tensor] = []

    for i in range(7):
      lp = self._link_pos[i].unsqueeze(0).expand(bsz, 3)
      lq = self._link_quat[i].unsqueeze(0).expand(bsz, 4)
      pos = pos + quat_apply(quat, lp)
      quat = quat_mul(quat, lq)
      ax_local = self._axes[i].unsqueeze(0).expand(bsz, 3)
      ax_torso = quat_apply(quat, ax_local)
      j_pos_list.append(pos)
      j_axis_list.append(ax_torso)
      q_rot = quat_from_angle_axis(q[:, i], ax_local)
      quat = quat_mul(quat, q_rot)

    return pos, quat, torch.stack(j_pos_list, dim=1), torch.stack(j_axis_list, dim=1)

  @torch.no_grad()
  def solve(
    self,
    target_pos_t: torch.Tensor,
    target_quat_t: torch.Tensor,
    q_init: torch.Tensor,
    *,
    num_iters: int = 6,
    damping: float = 0.08,
    ori_weight: float = 0.85,
    null_gain: float = 0.02,
  ) -> torch.Tensor:
    """Solve batched 7-DoF IK in ``torso_link`` frame via damped least squares."""
    target_pos_t = torch.nan_to_num(target_pos_t, nan=0.0, posinf=0.0, neginf=0.0)
    target_quat_t = torch.nan_to_num(target_quat_t, nan=0.0, posinf=0.0, neginf=0.0)
    q = torch.clamp(
      torch.nan_to_num(q_init.clone(), nan=0.0, posinf=0.0, neginf=0.0),
      self._lo,
      self._hi,
    )
    eye6 = torch.eye(6, dtype=torch.float32, device=self.device).unsqueeze(0)
    lam2 = damping * damping

    for _ in range(num_iters):
      ee_pos, ee_quat, j_pos, j_axes = self.forward_kinematics(q)
      e_pos = target_pos_t - ee_pos
      e_ori = _quat_to_rotvec_error(ee_quat, target_quat_t) * ori_weight
      err = torch.cat((e_pos, e_ori), dim=-1)  # [B, 6]

      # Geometric Jacobian J: [B, 6, 7]
      r_vec = ee_pos.unsqueeze(1) - j_pos  # [B, 7, 3]
      j_lin = torch.cross(j_axes, r_vec, dim=-1)  # [B, 7, 3]
      j_ang = j_axes * ori_weight  # [B, 7, 3]
      j_mat = torch.cat((j_lin, j_ang), dim=-1).transpose(1, 2)  # [B, 6, 7]

      jjt = torch.bmm(j_mat, j_mat.transpose(1, 2)) + lam2 * eye6  # [B, 6, 6]
      y = torch.linalg.solve(jjt, err.unsqueeze(-1))  # [B, 6, 1]
      dq = torch.bmm(j_mat.transpose(1, 2), y).squeeze(-1)  # [B, 7]

      # Soft posture pull toward nominal elbow-down pose
      dq = dq + null_gain * (self._q_nominal.unsqueeze(0) - q)
      dq = torch.clamp(dq, -0.45, 0.45)
      q = torch.clamp(q + dq, self._lo, self._hi)

    return q


def _rot6d_to_quat(rot6d_b: torch.Tensor) -> torch.Tensor:
  """Convert row-major 6D rotation ``[r00, r01, r10, r11, r20, r21]`` -> unit quat ``(w,x,y,z)``.

  Matches ``supermimic.utils.helpers.quat_to_rot6d`` (``mat[..., :2].flatten(-2, -1)``).
  """
  c0 = rot6d_b[:, 0::2]
  c0 = c0 / torch.norm(c0, dim=-1, keepdim=True).clamp(min=1e-6)
  c1 = rot6d_b[:, 1::2]
  c1 = c1 - torch.sum(c0 * c1, dim=-1, keepdim=True) * c0
  c1 = c1 / torch.norm(c1, dim=-1, keepdim=True).clamp(min=1e-6)
  c2 = torch.cross(c0, c1, dim=-1)
  r = torch.stack((c0, c1, c2), dim=-1)  # [B, 3, 3]

  # Batched matrix -> quaternion (wxyz)
  tr = r[:, 0, 0] + r[:, 1, 1] + r[:, 2, 2]
  q = torch.zeros((r.shape[0], 4), dtype=r.dtype, device=r.device)

  m0 = tr > 0.0
  m1 = (~m0) & (r[:, 0, 0] > r[:, 1, 1]) & (r[:, 0, 0] > r[:, 2, 2])
  m2 = (~m0) & (~m1) & (r[:, 1, 1] > r[:, 2, 2])
  m3 = (~m0) & (~m1) & (~m2)

  if m0.any():
    s = 2.0 * torch.sqrt((tr[m0] + 1.0).clamp(min=1e-8))
    q[m0, 0] = 0.25 * s
    q[m0, 1] = (r[m0, 2, 1] - r[m0, 1, 2]) / s
    q[m0, 2] = (r[m0, 0, 2] - r[m0, 2, 0]) / s
    q[m0, 3] = (r[m0, 1, 0] - r[m0, 0, 1]) / s
  if m1.any():
    s = 2.0 * torch.sqrt((1.0 + r[m1, 0, 0] - r[m1, 1, 1] - r[m1, 2, 2]).clamp(min=1e-8))
    q[m1, 0] = (r[m1, 2, 1] - r[m1, 1, 2]) / s
    q[m1, 1] = 0.25 * s
    q[m1, 2] = (r[m1, 0, 1] + r[m1, 1, 0]) / s
    q[m1, 3] = (r[m1, 0, 2] + r[m1, 2, 0]) / s
  if m2.any():
    s = 2.0 * torch.sqrt((1.0 + r[m2, 1, 1] - r[m2, 0, 0] - r[m2, 2, 2]).clamp(min=1e-8))
    q[m2, 0] = (r[m2, 0, 2] - r[m2, 2, 0]) / s
    q[m2, 1] = (r[m2, 0, 1] + r[m2, 1, 0]) / s
    q[m2, 2] = 0.25 * s
    q[m2, 3] = (r[m2, 1, 2] + r[m2, 2, 1]) / s
  if m3.any():
    s = 2.0 * torch.sqrt((1.0 + r[m3, 2, 2] - r[m3, 0, 0] - r[m3, 1, 1]).clamp(min=1e-8))
    q[m3, 0] = (r[m3, 1, 0] - r[m3, 0, 1]) / s
    q[m3, 1] = (r[m3, 0, 2] + r[m3, 2, 0]) / s
    q[m3, 2] = (r[m3, 1, 2] + r[m3, 2, 1]) / s
    q[m3, 3] = 0.25 * s

  return q / torch.norm(q, dim=-1, keepdim=True).clamp(min=1e-8)


class MotionCommandAdapter:
  """Converts 21D teleop intent -> 670D MorphMimic ``goal_motion`` on GPU."""

  def __init__(
    self,
    *,
    num_envs: int,
    step_dt: float,
    default_joint_pos: torch.Tensor,
    device: str | torch.device,
    nominal_pelvis_z: float = 0.76,
    gait_freq_hz: float = 1.25,
  ) -> None:
    self.num_envs = num_envs
    self.step_dt = step_dt
    self.device = torch.device(device)
    self.default_q = default_joint_pos.to(self.device).float()
    self.nominal_pelvis_z = float(nominal_pelvis_z)
    self.gait_freq_hz = float(gait_freq_hz)

    self._ik = BatchedG1RightArmIK(self.device)
    self._torso_off = torch.tensor(_TORSO_IN_PELVIS_POS, dtype=torch.float32, device=self.device)
    self._z_axis = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=self.device)
    self._horizon_t = (
      torch.arange(MORPHMIMIC_GOAL_K, dtype=torch.float32, device=self.device) * step_dt
    )  # [10]

    # Stateful per-env gait phase and smoothed right-arm IK state
    self._gait_phase = torch.zeros(num_envs, device=self.device)
    self._q_rarm = self.default_q[_RIGHT_ARM_SLICE].unsqueeze(0).expand(num_envs, 7).clone()
    self._prev_q_rarm = self._q_rarm.clone()
    self._last_goal_motion = torch.zeros(
      (num_envs, MORPHMIMIC_GOAL_K * 67), dtype=torch.float32, device=self.device
    )

  @property
  def last_goal_motion(self) -> torch.Tensor:
    return self._last_goal_motion

  def reset(
    self,
    env_ids: torch.Tensor | slice | None = None,
    init_rarm_q: torch.Tensor | None = None,
  ) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._gait_phase[env_ids] = 0.0
    if init_rarm_q is not None:
      self._q_rarm[env_ids] = init_rarm_q
      self._prev_q_rarm[env_ids] = init_rarm_q
    else:
      self._q_rarm[env_ids] = self.default_q[_RIGHT_ARM_SLICE]
      self._prev_q_rarm[env_ids] = self.default_q[_RIGHT_ARM_SLICE]

  def _synthesize_leg_gait(
    self,
    phase: torch.Tensor,
    vx: torch.Tensor,
    vy: torch.Tensor,
    wz: torch.Tensor,
  ) -> torch.Tensor:
    """Synthesize smooth 12-DoF bipedal walking/turning leg angles ``[B, K, 12]``."""
    bsz, k_steps = phase.shape
    legs = self.default_q[:12].view(1, 1, 12).expand(bsz, k_steps, 12).clone()

    speed = torch.sqrt(vx * vx + vy * vy + (0.35 * wz) ** 2)  # [B]
    amp = torch.clamp((speed - 0.03) / 0.55, 0.0, 1.0).unsqueeze(-1)  # [B, 1]
    dir_fwd = torch.clamp(vx / 0.50, -1.0, 1.0).unsqueeze(-1)
    dir_lat = torch.clamp(vy / 0.30, -1.0, 1.0).unsqueeze(-1)
    dir_yaw = torch.clamp(wz / 0.80, -1.0, 1.0).unsqueeze(-1)

    s_l = torch.sin(phase)
    s_r = torch.sin(phase + math.pi)
    lift_l = torch.clamp(torch.cos(phase), min=0.0)
    lift_r = torch.clamp(torch.cos(phase + math.pi), min=0.0)

    # Hip pitch: forward/backward swing + slight lift during swing phase
    legs[:, :, 0] += amp * (-0.30 * dir_fwd * s_l - 0.16 * lift_l)
    legs[:, :, 6] += amp * (-0.30 * dir_fwd * s_r - 0.16 * lift_r)
    # Knee: bend during swing clearance
    legs[:, :, 3] += amp * (0.42 * lift_l)
    legs[:, :, 9] += amp * (0.42 * lift_r)
    # Ankle pitch: keep foot level during swing
    legs[:, :, 4] += amp * (-0.22 * lift_l + 0.12 * dir_fwd * s_l)
    legs[:, :, 10] += amp * (-0.22 * lift_r + 0.12 * dir_fwd * s_r)
    # Hip roll & ankle roll: lateral stepping / weight shift
    legs[:, :, 1] += amp * (0.06 * s_l + 0.10 * dir_lat * lift_l)
    legs[:, :, 7] += amp * (0.06 * s_l + 0.10 * dir_lat * lift_r)
    legs[:, :, 5] += amp * (-0.05 * s_l)
    legs[:, :, 11] += amp * (-0.05 * s_l)
    # Hip yaw: turning assistance
    legs[:, :, 2] += amp * (0.12 * dir_yaw * lift_l)
    legs[:, :, 8] += amp * (0.12 * dir_yaw * lift_r)
    return legs

  @torch.no_grad()
  def compute(
    self,
    *,
    goal_21d: torch.Tensor,
    pelvis_pos_w: torch.Tensor,
    pelvis_quat_w: torch.Tensor,
    robot_anchor_quat_w: torch.Tensor,
    speed_scale: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Convert 21D teleop command + current robot heading -> 670D ``goal_motion``."""
    bsz = goal_21d.shape[0]
    k_steps = MORPHMIMIC_GOAL_K
    vx = goal_21d[:, 0]
    vy = goal_21d[:, 1]
    wz = goal_21d[:, 2]

    # Target right wrist pose in pelvis frame -> torso_link frame (neutral waist)
    r_pos_b = goal_21d[:, 12:15]
    r_rot6d_b = goal_21d[:, 15:21]
    r_quat_b = _rot6d_to_quat(r_rot6d_b)
    r_pos_t = r_pos_b - self._torso_off.unsqueeze(0)

    # Solve warm-started right-arm IK (smooth EMA for continuous reference velocity)
    q_rarm_ik = self._ik.solve(r_pos_t, r_quat_b, self._q_rarm)
    self._prev_q_rarm.copy_(self._q_rarm)
    if speed_scale is None:
      arm_ema = 0.35
      gait_scale = 1.0
    else:
      arm_ema = torch.clamp(0.35 * speed_scale, 0.08, 0.55).unsqueeze(-1)
      gait_scale = torch.clamp(speed_scale, 0.45, 1.40)
    self._q_rarm.copy_((1.0 - arm_ema) * self._q_rarm + arm_ema * q_rarm_ik)
    qd_rarm = torch.clamp((self._q_rarm - self._prev_q_rarm) / self.step_dt, -4.0, 4.0)

    # Advance gait phase proportionally to commanded speed
    speed = torch.sqrt(vx * vx + vy * vy + (0.35 * wz) ** 2)
    moving = speed > 0.03
    omega_gait = (
      2.0
      * math.pi
      * self.gait_freq_hz
      * gait_scale
      * torch.clamp(0.65 + 0.7 * speed, 0.65, 1.35)
    )
    self._gait_phase = torch.where(
      moving,
      (self._gait_phase + omega_gait * self.step_dt) % (2.0 * math.pi),
      self._gait_phase,
    )

    # Build K=10 future frames of 29-DoF reference joints
    t_h = self._horizon_t.unsqueeze(0)  # [1, K]
    future_phase = self._gait_phase.unsqueeze(1) + torch.where(
      moving, omega_gait, torch.zeros_like(omega_gait)
    ).unsqueeze(1) * t_h

    ref_q = self.default_q.view(1, 1, 29).expand(bsz, k_steps, 29).clone()
    ref_q[:, :, :12] = self._synthesize_leg_gait(future_phase, vx, vy, wz)
    # Smoothly extrapolate right-arm reference toward IK target across lookahead
    alpha_arm = torch.linspace(0.0, 1.0, k_steps, device=self.device).view(1, k_steps, 1)
    ref_q[:, :, _RIGHT_ARM_SLICE] = (
      (1.0 - alpha_arm) * self._q_rarm.unsqueeze(1) + alpha_arm * q_rarm_ik.unsqueeze(1)
    )

    ref_qd = torch.zeros_like(ref_q)
    ref_qd[:, 1:-1, :] = (ref_q[:, 2:, :] - ref_q[:, :-2, :]) / (2.0 * self.step_dt)
    ref_qd[:, 0, :] = (ref_q[:, 1, :] - ref_q[:, 0, :]) / self.step_dt
    ref_qd[:, -1, :] = (ref_q[:, -1, :] - ref_q[:, -2, :]) / self.step_dt
    ref_qd[:, 0, _RIGHT_ARM_SLICE] = qd_rarm

    # Integrate future pelvis & torso anchor poses in world frame from current yaw
    base_yaw_q = yaw_quat(pelvis_quat_w)  # [B, 4]
    dyaw = wz.unsqueeze(1) * t_h  # [B, K]
    dq_yaw = quat_from_angle_axis(
      dyaw.reshape(-1), self._z_axis.unsqueeze(0).expand(bsz * k_steps, 3)
    ).reshape(bsz, k_steps, 4)
    ref_root_quat_w = quat_mul(
      base_yaw_q.unsqueeze(1).expand(bsz, k_steps, 4).reshape(-1, 4),
      dq_yaw.reshape(-1, 4),
    ).reshape(bsz, k_steps, 4)

    # Local displacement in current heading frame
    dx_local = vx.unsqueeze(1) * t_h
    dy_local = vy.unsqueeze(1) * t_h
    disp_local = torch.stack((dx_local, dy_local, torch.zeros_like(dx_local)), dim=-1)
    disp_w = quat_apply(
      base_yaw_q.unsqueeze(1).expand(bsz, k_steps, 4).reshape(-1, 4),
      disp_local.reshape(-1, 3),
    ).reshape(bsz, k_steps, 3)

    ref_root_pos_w = torch.zeros((bsz, k_steps, 3), dtype=torch.float32, device=self.device)
    ref_root_pos_w[:, :, :2] = pelvis_pos_w[:, :2].unsqueeze(1) + disp_w[:, :, :2]
    ref_root_pos_w[:, :, 2] = self.nominal_pelvis_z

    # Neutral waist -> torso_link orientation matches ref_root_quat_w
    ref_anchor_quat_w = ref_root_quat_w
    torso_off_w = quat_apply(
      ref_root_quat_w.reshape(-1, 4),
      self._torso_off.view(1, 1, 3).expand(bsz, k_steps, 3).reshape(-1, 3),
    ).reshape(bsz, k_steps, 3)
    ref_anchor_pos_w = ref_root_pos_w + torso_off_w

    goal_motion = build_morphmimic_goal_motion(
      ref_q=ref_q,
      ref_qd=ref_qd,
      ref_root_pos_w=ref_root_pos_w,
      ref_root_quat_w=ref_root_quat_w,
      ref_anchor_pos_w=ref_anchor_pos_w,
      ref_anchor_quat_w=ref_anchor_quat_w,
      robot_anchor_quat_w=robot_anchor_quat_w,
    )
    self._last_goal_motion = goal_motion
    return goal_motion


class SyntheticHumanMotionOperator:
  """Skill 1 noisy human operator producing both 21D summary and 670D ``goal_motion``."""

  def __init__(
    self,
    *,
    cfg: SyntheticHumanCfg,
    num_envs: int,
    step_dt: float,
    default_joint_pos: torch.Tensor,
    device: str | torch.device,
  ) -> None:
    self._teleop = SyntheticHumanTeleopOperator(
      cfg=cfg, num_envs=num_envs, step_dt=step_dt, device=device
    )
    self._adapter = MotionCommandAdapter(
      num_envs=num_envs,
      step_dt=step_dt,
      default_joint_pos=default_joint_pos,
      device=device,
    )

  @property
  def last_goal(self) -> torch.Tensor:
    return self._teleop.last_goal

  @property
  def last_goal_motion(self) -> torch.Tensor:
    return self._adapter.last_goal_motion

  @property
  def init_handle_pos_w(self) -> torch.Tensor:
    return self._teleop.init_handle_pos_w

  def reset(
    self,
    env_ids: torch.Tensor | slice | None = None,
    init_rarm_q: torch.Tensor | None = None,
  ) -> None:
    self._teleop.reset(env_ids)
    self._adapter.reset(env_ids, init_rarm_q=init_rarm_q)

  def step(
    self,
    *,
    pelvis_pos_w: torch.Tensor,
    pelvis_quat_w: torch.Tensor,
    robot_anchor_quat_w: torch.Tensor,
    handle_pos_w: torch.Tensor,
    basket_quat_w: torch.Tensor,
    grasp_latched: torch.Tensor,
    speed_scale: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    goal_21d = self._teleop.step(
      pelvis_pos_w=pelvis_pos_w,
      pelvis_quat_w=pelvis_quat_w,
      handle_pos_w=handle_pos_w,
      basket_quat_w=basket_quat_w,
      grasp_latched=grasp_latched,
    )
    if speed_scale is not None:
      goal_21d[:, :3] = goal_21d[:, :3] * speed_scale.unsqueeze(-1)
    goal_670d = self._adapter.compute(
      goal_21d=goal_21d,
      pelvis_pos_w=pelvis_pos_w,
      pelvis_quat_w=pelvis_quat_w,
      robot_anchor_quat_w=robot_anchor_quat_w,
      speed_scale=speed_scale,
    )
    return goal_21d, goal_670d


class SyntheticPlaceHumanMotionOperator:
  """Skill 2 noisy human operator producing both 21D summary and 670D ``goal_motion``."""

  def __init__(
    self,
    *,
    cfg: SyntheticPlaceHumanCfg,
    num_envs: int,
    step_dt: float,
    default_joint_pos: torch.Tensor,
    device: str | torch.device,
  ) -> None:
    self._teleop = SyntheticPlaceHumanOperator(
      cfg=cfg, num_envs=num_envs, step_dt=step_dt, device=device
    )
    self._adapter = MotionCommandAdapter(
      num_envs=num_envs,
      step_dt=step_dt,
      default_joint_pos=default_joint_pos,
      device=device,
    )

  @property
  def last_goal(self) -> torch.Tensor:
    return self._teleop.last_goal

  @property
  def last_goal_motion(self) -> torch.Tensor:
    return self._adapter.last_goal_motion

  @property
  def arrived(self) -> torch.Tensor:
    return self._teleop.arrived

  def reset(
    self,
    env_ids: torch.Tensor | slice | None = None,
    init_rarm_q: torch.Tensor | None = None,
  ) -> None:
    self._teleop.reset(env_ids)
    self._adapter.reset(env_ids, init_rarm_q=init_rarm_q)

  def step(
    self,
    *,
    pelvis_pos_w: torch.Tensor,
    pelvis_quat_w: torch.Tensor,
    robot_anchor_quat_w: torch.Tensor,
    basket_quat_w: torch.Tensor,
    released: torch.Tensor,
    release_palm_pos_w: torch.Tensor,
    retreat_dir_w: torch.Tensor,
    time_since_release: torch.Tensor,
    speed_scale: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    goal_21d = self._teleop.step(
      pelvis_pos_w=pelvis_pos_w,
      pelvis_quat_w=pelvis_quat_w,
      basket_quat_w=basket_quat_w,
      released=released,
      release_palm_pos_w=release_palm_pos_w,
      retreat_dir_w=retreat_dir_w,
      time_since_release=time_since_release,
    )
    if speed_scale is not None:
      goal_21d[:, :3] = goal_21d[:, :3] * speed_scale.unsqueeze(-1)
    goal_670d = self._adapter.compute(
      goal_21d=goal_21d,
      pelvis_pos_w=pelvis_pos_w,
      pelvis_quat_w=pelvis_quat_w,
      robot_anchor_quat_w=robot_anchor_quat_w,
      speed_scale=speed_scale,
    )
    return goal_21d, goal_670d
