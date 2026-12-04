"""Per-task specs for the multi-encoder actor.

A ``TaskSpec`` bundles everything needed to route one task through the actor:
the goal width and two pure functions that turn either a motion clip
(training) or a user-supplied command (inference) into the ``goal_obs``
tensor the encoder consumes. Reward is motion-tracking for every
task and lives in the WM env, not here.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import (
  euler_xyz_from_quat,
  quat_apply_inverse,
  quat_box_plus,
  quat_from_euler_xyz,
  subtract_frame_transforms,
)
from tensordict import TensorDict

from supermimic.representations import actor_goal_dim
from supermimic.utils.helpers import quat_to_rot6d

if TYPE_CHECKING:
  from mjlab.tasks.tracking.mdp.commands import MotionLoader

  from supermimic.representations import StateRepresentation


@dataclass(frozen=True)
class ContinuousGoalSpec:
  """Slider control for one raw-goal dim (viewer UI)."""

  name: str
  min: float
  max: float
  step: float
  default: float


@dataclass(frozen=True)
class DiscreteGoalSpec:
  """Dropdown control for one raw-goal dim with a fixed value set."""

  name: str
  choices: tuple[float, ...]
  default: float


type GoalSpec = ContinuousGoalSpec | DiscreteGoalSpec


ExtractFromMotion = Callable[["MotionLoader", torch.Tensor, torch.Tensor], torch.Tensor]
BuildInferenceGoalObs = Callable[[torch.Tensor], torch.Tensor]
PrecomputeReplayGoal = Callable[["MotionLoader"], torch.Tensor]


@dataclass(frozen=True)
class TaskSpec:
  """Contract for one task slot of the multi-encoder actor."""

  name: str
  goal_dim: int
  extract_training_goal: ExtractFromMotion
  goal_specs: tuple[GoalSpec, ...] = ()
  build_inference_goal_obs: BuildInferenceGoalObs | None = None
  raw_goal_dim: int = 0
  precompute_replay_goal: PrecomputeReplayGoal | None = None
  """Optional noise-free per-frame command table for ONNX-export sanity
  checks and viewer replay mode. Returns shape ``(num_frames, raw_goal_dim)``."""


def build_actor_obs_td(
  goals_by_name: dict[str, torch.Tensor],
  history: torch.Tensor,
  critic: torch.Tensor | None = None,
) -> TensorDict:
  """``history`` (B, H, obs_dim) (+ optional ``critic``) plus one ``goal_<name>``
  key per task. The newest frame ``history[:, -1]`` is the current obs."""
  obs: dict[str, torch.Tensor] = {"history": history}
  if critic is not None:
    obs["critic"] = critic
  obs.update({f"goal_{name}": goal for name, goal in goals_by_name.items()})
  return TensorDict(obs, batch_size=[history.shape[0]], device=history.device)


def make_motion_task(representation: "StateRepresentation", num_goals: int) -> TaskSpec:
  """Motion-tracking task: goal is the full motion target (actor side)."""

  def extract(motion, motion_times, aux_state):
    _, actor_goal = representation.compute_wm_goal(motion, motion_times, aux_state)
    return actor_goal

  return TaskSpec(
    name="motion",
    goal_dim=actor_goal_dim(num_goals),
    extract_training_goal=extract,
  )


def make_velocity_task(
  lin_vel_x_range: tuple[float, float],
  lin_vel_y_range: tuple[float, float],
  ang_vel_z_range: tuple[float, float],
  window_frames: int,
  command_noise: tuple[float, float, float],
  device: str = "cpu",
) -> TaskSpec:
  """Velocity-command task: 3D body-frame ``[vx_b, vy_b, wz_b]``.

  Matches mjlab's velocity-tracking command convention: linear x/y in the
  root body frame, yaw rate about the body z-axis. At training time the
  command is projected from the motion's root velocity into the body frame
  and perturbed by fresh per-step uniform noise (``command_noise``,
  per-axis half-width) clamped to the configured ranges; at inference time
  the slider widgets supply it directly.

  ``window_frames`` controls a centered mean over N motion frames around
  ``t`` (``0`` or ``1`` = raw instantaneous). The reference motion is
  known offline, so there is no causality constraint — centering avoids
  the ~N/2 * dt lag a causal window would introduce. The window clamps to
  the concatenated motion array (not per clip), so frames within ~N/2 of a
  clip boundary average in a neighbouring clip's velocity.
  """
  lo = torch.tensor(
    [lin_vel_x_range[0], lin_vel_y_range[0], ang_vel_z_range[0]], device=device
  )
  hi = torch.tensor(
    [lin_vel_x_range[1], lin_vel_y_range[1], ang_vel_z_range[1]], device=device
  )
  noise_half = torch.tensor(command_noise, device=device)

  def _clamp(cmd):
    return torch.clamp(cmd, lo.to(cmd.device), hi.to(cmd.device))

  def _centered_mean(track, motion_times):
    if window_frames <= 1:
      return track[motion_times]
    half = window_frames // 2
    offsets = (
      torch.arange(window_frames, device=motion_times.device, dtype=motion_times.dtype)
      - half
    )
    idx = (motion_times.unsqueeze(-1) + offsets).clamp(min=0, max=track.shape[0] - 1)
    return track[idx].mean(dim=1)

  def _body_frame_cmd(motion, times, quat):
    v_b = quat_apply_inverse(quat, _centered_mean(motion.root_lin_vel_w, times))
    w_b = quat_apply_inverse(quat, _centered_mean(motion.root_ang_vel_w, times))
    return torch.stack([v_b[:, 0], v_b[:, 1], w_b[:, 2]], dim=-1)

  def extract(motion, motion_times, aux_state):
    cmd = _body_frame_cmd(motion, motion_times, aux_state[:, 3:7])
    noise = (torch.rand_like(cmd) * 2 - 1) * noise_half.to(cmd.device)
    return _clamp(cmd + noise)

  def precompute_replay_goal(motion):
    """Project each frame's centered-mean world velocity into the body frame
    using the motion's reference root quat (on-manifold assumption); no noise
    added, but cfg range clamping is preserved so the encoder sees the same
    value distribution as training.
    """
    device = motion.root_lin_vel_w.device
    times = torch.arange(motion.root_lin_vel_w.shape[0], device=device)
    cmd = _body_frame_cmd(motion, times, motion.root_quat_w)
    return _clamp(cmd)

  return TaskSpec(
    name="velocity",
    goal_dim=3,
    extract_training_goal=extract,
    goal_specs=(
      ContinuousGoalSpec("Lin Vel X (m/s)", *lin_vel_x_range, step=0.1, default=0.0),
      ContinuousGoalSpec("Lin Vel Y (m/s)", *lin_vel_y_range, step=0.1, default=0.0),
      ContinuousGoalSpec("Ang Vel Z (rad/s)", *ang_vel_z_range, step=0.1, default=0.0),
    ),
    build_inference_goal_obs=lambda raw: raw,
    raw_goal_dim=3,
    precompute_replay_goal=precompute_replay_goal,
  )


@dataclass(frozen=True)
class VelocityTaskCfg:
  """Body-frame velocity-command task."""

  lin_vel_x_range: tuple[float, float] = (-1.5, 1.5)
  lin_vel_y_range: tuple[float, float] = (-0.5, 0.5)
  ang_vel_z_range: tuple[float, float] = (-3.14, 3.14)
  window_frames: int = 25
  """Centered-mean window over motion-velocity command. 0/1 = raw instantaneous."""
  command_noise: tuple[float, float, float] = (0.5, 0.5, 0.785)
  """Uniform noise half-width per axis (lin_x, lin_y, ang_z) added to the
  velocity command each step, then clamped to the configured ranges."""


def build_teleop_goal_from_poses(
  vel_b: torch.Tensor,
  left_pos_b: torch.Tensor,
  left_quat_b: torch.Tensor,
  right_pos_b: torch.Tensor,
  right_quat_b: torch.Tensor,
) -> torch.Tensor:
  """Pack 21D bimanual teleop goal:
  ``[vx_b, vy_b, wz_b, l_pos(3), l_rot6d(6), r_pos(3), r_rot6d(6)]``.
  """
  left_rot6d = quat_to_rot6d(left_quat_b)
  right_rot6d = quat_to_rot6d(right_quat_b)
  return torch.cat(
    [vel_b, left_pos_b, left_rot6d, right_pos_b, right_rot6d], dim=-1
  )


@dataclass(frozen=True)
class TeleopTaskCfg:
  """21D bimanual teleop-command task (Plan B).

  Goal layout (21D):
    - ``[vx_b, vy_b, wz_b]`` (3D): body-frame linear x/y velocity and yaw rate
    - ``[lx, ly, lz, l_rot6d(6)]`` (9D): left wrist pose in pelvis frame
    - ``[rx, ry, rz, r_rot6d(6)]`` (9D): right wrist pose in pelvis frame
  """

  enabled: bool = False
  lin_vel_x_range: tuple[float, float] = (-1.5, 1.5)
  lin_vel_y_range: tuple[float, float] = (-0.5, 0.5)
  ang_vel_z_range: tuple[float, float] = (-3.14, 3.14)
  vel_window_frames: int = 25
  """Centered-mean window over motion-velocity command. 0/1 = raw instantaneous."""
  vel_noise: tuple[float, float, float] = (0.25, 0.25, 0.5)
  """Uniform noise half-width per velocity axis (lin_x, lin_y, ang_z)."""
  pelvis_body: str = "pelvis"
  left_wrist_body: str = "left_wrist_yaw_link"
  right_wrist_body: str = "right_wrist_yaw_link"
  wrist_pos_x_range: tuple[float, float] = (-0.25, 0.70)
  wrist_pos_y_range: tuple[float, float] = (-0.65, 0.65)
  wrist_pos_z_range: tuple[float, float] = (-0.35, 0.70)
  wrist_pos_noise: tuple[float, float, float] = (0.03, 0.03, 0.03)
  """Uniform noise half-width (m) per wrist position axis in pelvis frame."""
  wrist_ori_noise: float = 0.15
  """Uniform noise half-width (rad) per axis for SO(3) axis-angle wrist noise."""


def make_teleop_task(
  cfg: TeleopTaskCfg,
  body_names: tuple[str, ...],
  device: str = "cpu",
) -> TaskSpec:
  """Bimanual teleop task: 3D body-frame velocity + L/R pelvis-frame wrist poses (21D).

  During training, wrist poses are expressed in the reference pelvis frame
  (invariant to global root drift) and cached per ``MotionLoader`` instance so
  BPTT imagination pays only an O(1) tensor lookup per step. Viewer/inference
  uses 15D raw sliders ``[vx, vy, wz, l_xyz, l_rpy, r_xyz, r_rpy]`` converted
  to 21D via ``build_inference_goal_obs``.
  """
  missing = [
    name
    for name in (cfg.pelvis_body, cfg.left_wrist_body, cfg.right_wrist_body)
    if name not in body_names
  ]
  if missing:
    raise ValueError(
      f"Teleop task body(s) {missing} not found in tracked body_names={body_names}"
    )
  pelvis_idx = body_names.index(cfg.pelvis_body)
  left_idx = body_names.index(cfg.left_wrist_body)
  right_idx = body_names.index(cfg.right_wrist_body)

  vel_lo = torch.tensor(
    [cfg.lin_vel_x_range[0], cfg.lin_vel_y_range[0], cfg.ang_vel_z_range[0]],
    device=device,
  )
  vel_hi = torch.tensor(
    [cfg.lin_vel_x_range[1], cfg.lin_vel_y_range[1], cfg.ang_vel_z_range[1]],
    device=device,
  )
  vel_noise_half = torch.tensor(cfg.vel_noise, device=device)

  pos_lo = torch.tensor(
    [cfg.wrist_pos_x_range[0], cfg.wrist_pos_y_range[0], cfg.wrist_pos_z_range[0]],
    device=device,
  )
  pos_hi = torch.tensor(
    [cfg.wrist_pos_x_range[1], cfg.wrist_pos_y_range[1], cfg.wrist_pos_z_range[1]],
    device=device,
  )
  pos_noise_half = torch.tensor(cfg.wrist_pos_noise, device=device)
  ori_noise_half = float(cfg.wrist_ori_noise)
  window_frames = cfg.vel_window_frames

  def _clamp_vel(cmd: torch.Tensor) -> torch.Tensor:
    return torch.clamp(cmd, vel_lo.to(cmd.device), vel_hi.to(cmd.device))

  def _clamp_pos(pos: torch.Tensor) -> torch.Tensor:
    return torch.clamp(pos, pos_lo.to(pos.device), pos_hi.to(pos.device))

  def _centered_mean(track: torch.Tensor, motion_times: torch.Tensor) -> torch.Tensor:
    if window_frames <= 1:
      return track[motion_times]
    half = window_frames // 2
    offsets = (
      torch.arange(
        window_frames, device=motion_times.device, dtype=motion_times.dtype
      )
      - half
    )
    idx = (motion_times.unsqueeze(-1) + offsets).clamp(min=0, max=track.shape[0] - 1)
    return track[idx].mean(dim=1)

  def _body_frame_vel(
    motion: "MotionLoader", times: torch.Tensor, quat: torch.Tensor
  ) -> torch.Tensor:
    v_b = quat_apply_inverse(quat, _centered_mean(motion.root_lin_vel_w, times))
    w_b = quat_apply_inverse(quat, _centered_mean(motion.root_ang_vel_w, times))
    return torch.stack([v_b[:, 0], v_b[:, 1], w_b[:, 2]], dim=-1)

  cached_motion: list[object] = [None]
  cached_wrists: list[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
  ] = [None]

  def _get_wrist_table(
    motion: "MotionLoader",
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if motion is cached_motion[0] and cached_wrists[0] is not None:
      return cached_wrists[0]
    total = motion.root_lin_vel_w.shape[0]
    m_device = motion.root_lin_vel_w.device
    chunk_size = 4096
    l_pos_chunks, l_quat_chunks = [], []
    r_pos_chunks, r_quat_chunks = [], []
    with torch.no_grad():
      for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        frames = torch.arange(start, end, device=m_device, dtype=torch.long)
        body_pos_w, body_quat_w, _, _ = motion.body_state(frames)
        p_pos = body_pos_w[:, pelvis_idx]
        p_quat = body_quat_w[:, pelvis_idx]
        lp, lq = subtract_frame_transforms(
          p_pos, p_quat, body_pos_w[:, left_idx], body_quat_w[:, left_idx]
        )
        rp, rq = subtract_frame_transforms(
          p_pos, p_quat, body_pos_w[:, right_idx], body_quat_w[:, right_idx]
        )
        l_pos_chunks.append(lp.detach())
        l_quat_chunks.append(lq.detach())
        r_pos_chunks.append(rp.detach())
        r_quat_chunks.append(rq.detach())
    table = (
      torch.cat(l_pos_chunks, dim=0),
      torch.cat(l_quat_chunks, dim=0),
      torch.cat(r_pos_chunks, dim=0),
      torch.cat(r_quat_chunks, dim=0),
    )
    cached_motion[0] = motion
    cached_wrists[0] = table
    return table

  def _perturb_quat(quat: torch.Tensor) -> torch.Tensor:
    if ori_noise_half <= 0.0:
      return quat
    delta = (torch.rand(quat.shape[0], 3, device=quat.device) * 2 - 1) * ori_noise_half
    return quat_box_plus(quat, delta)

  def extract(
    motion: "MotionLoader", motion_times: torch.Tensor, aux_state: torch.Tensor
  ) -> torch.Tensor:
    vel_cmd = _body_frame_vel(motion, motion_times, aux_state[:, 3:7])
    vel_noise = (torch.rand_like(vel_cmd) * 2 - 1) * vel_noise_half.to(vel_cmd.device)
    vel_cmd = _clamp_vel(vel_cmd + vel_noise)

    l_pos_tab, l_quat_tab, r_pos_tab, r_quat_tab = _get_wrist_table(motion)
    idx = motion_times.to(l_pos_tab.device)
    l_pos = l_pos_tab[idx].to(vel_cmd.device)
    l_quat = l_quat_tab[idx].to(vel_cmd.device)
    r_pos = r_pos_tab[idx].to(vel_cmd.device)
    r_quat = r_quat_tab[idx].to(vel_cmd.device)

    pos_noise_dev = pos_noise_half.to(vel_cmd.device)
    l_pos = _clamp_pos(l_pos + (torch.rand_like(l_pos) * 2 - 1) * pos_noise_dev)
    r_pos = _clamp_pos(r_pos + (torch.rand_like(r_pos) * 2 - 1) * pos_noise_dev)
    l_quat = _perturb_quat(l_quat)
    r_quat = _perturb_quat(r_quat)

    return build_teleop_goal_from_poses(vel_cmd, l_pos, l_quat, r_pos, r_quat)

  def build_inference_goal_obs(raw: torch.Tensor) -> torch.Tensor:
    """Convert 15D raw command ``[vx, vy, wz, l_xyz, l_rpy, r_xyz, r_rpy]`` to 21D."""
    vel_cmd = _clamp_vel(raw[:, 0:3])
    l_pos = _clamp_pos(raw[:, 3:6])
    l_quat = quat_from_euler_xyz(raw[:, 6], raw[:, 7], raw[:, 8])
    r_pos = _clamp_pos(raw[:, 9:12])
    r_quat = quat_from_euler_xyz(raw[:, 12], raw[:, 13], raw[:, 14])
    return build_teleop_goal_from_poses(vel_cmd, l_pos, l_quat, r_pos, r_quat)

  def precompute_replay_goal(motion: "MotionLoader") -> torch.Tensor:
    """Noise-free per-frame 15D command table ``[vx, vy, wz, l_xyz, l_rpy, r_xyz, r_rpy]``."""
    m_device = motion.root_lin_vel_w.device
    times = torch.arange(motion.root_lin_vel_w.shape[0], device=m_device)
    vel_cmd = _clamp_vel(_body_frame_vel(motion, times, motion.root_quat_w))
    l_pos_tab, l_quat_tab, r_pos_tab, r_quat_tab = _get_wrist_table(motion)
    l_pos = _clamp_pos(l_pos_tab)
    r_pos = _clamp_pos(r_pos_tab)
    l_rpy = torch.stack(euler_xyz_from_quat(l_quat_tab), dim=-1)
    r_rpy = torch.stack(euler_xyz_from_quat(r_quat_tab), dim=-1)
    return torch.cat([vel_cmd, l_pos, l_rpy, r_pos, r_rpy], dim=-1)

  pi = round(math.pi, 2)
  return TaskSpec(
    name="teleop",
    goal_dim=21,
    extract_training_goal=extract,
    goal_specs=(
      ContinuousGoalSpec("Lin Vel X (m/s)", *cfg.lin_vel_x_range, step=0.05, default=0.0),
      ContinuousGoalSpec("Lin Vel Y (m/s)", *cfg.lin_vel_y_range, step=0.05, default=0.0),
      ContinuousGoalSpec("Ang Vel Z (rad/s)", *cfg.ang_vel_z_range, step=0.1, default=0.0),
      ContinuousGoalSpec("L Wrist X (m)", *cfg.wrist_pos_x_range, step=0.02, default=0.20),
      ContinuousGoalSpec("L Wrist Y (m)", *cfg.wrist_pos_y_range, step=0.02, default=0.20),
      ContinuousGoalSpec("L Wrist Z (m)", *cfg.wrist_pos_z_range, step=0.02, default=0.10),
      ContinuousGoalSpec("L Wrist Roll (rad)", -pi, pi, step=0.1, default=0.0),
      ContinuousGoalSpec("L Wrist Pitch (rad)", -pi, pi, step=0.1, default=0.0),
      ContinuousGoalSpec("L Wrist Yaw (rad)", -pi, pi, step=0.1, default=0.0),
      ContinuousGoalSpec("R Wrist X (m)", *cfg.wrist_pos_x_range, step=0.02, default=0.20),
      ContinuousGoalSpec("R Wrist Y (m)", *cfg.wrist_pos_y_range, step=0.02, default=-0.20),
      ContinuousGoalSpec("R Wrist Z (m)", *cfg.wrist_pos_z_range, step=0.02, default=0.10),
      ContinuousGoalSpec("R Wrist Roll (rad)", -pi, pi, step=0.1, default=0.0),
      ContinuousGoalSpec("R Wrist Pitch (rad)", -pi, pi, step=0.1, default=0.0),
      ContinuousGoalSpec("R Wrist Yaw (rad)", -pi, pi, step=0.1, default=0.0),
    ),
    build_inference_goal_obs=build_inference_goal_obs,
    raw_goal_dim=15,
    precompute_replay_goal=precompute_replay_goal,
  )


@dataclass(frozen=True)
class TasksCfg:
  """Per-task hyperparameters. Field order defines slot block ordering."""

  velocity: VelocityTaskCfg = field(default_factory=VelocityTaskCfg)
  teleop: TeleopTaskCfg = field(default_factory=TeleopTaskCfg)


def resolve_task_specs(
  tasks: TasksCfg,
  representation: "StateRepresentation",
  num_goals: int,
  device: str = "cpu",
  *,
  include_teleop: bool = False,
) -> list[TaskSpec]:
  specs = [
    make_motion_task(representation, num_goals),
    make_velocity_task(
      tasks.velocity.lin_vel_x_range,
      tasks.velocity.lin_vel_y_range,
      tasks.velocity.ang_vel_z_range,
      tasks.velocity.window_frames,
      tasks.velocity.command_noise,
      device,
    ),
  ]
  if tasks.teleop.enabled or include_teleop:
    body_names = getattr(representation, "body_names", ())
    specs.append(make_teleop_task(tasks.teleop, body_names, device))
  return specs
