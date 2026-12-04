"""Tests for TaskSpec velocity extraction and registry resolution."""

from __future__ import annotations

import math
from unittest.mock import MagicMock

import torch

from supermimic.tasks.task_spec import (
  TasksCfg,
  TeleopTaskCfg,
  make_teleop_task,
  make_velocity_task,
  resolve_task_specs,
)
from tests.conftest import identity_aux


class FakeMotion:
  """Minimal MotionLoader stand-in: just needs root_lin_vel_w + root_ang_vel_w."""

  def __init__(
    self, root_lin_vel_w: torch.Tensor, root_ang_vel_w: torch.Tensor
  ) -> None:
    self.root_lin_vel_w = root_lin_vel_w
    self.root_ang_vel_w = root_ang_vel_w


def _velocity_task(
  window_frames: int = 0,
  command_noise: tuple[float, float, float] = (0.0, 0.0, 0.0),
):
  """make_velocity_task with permissive ranges so projection/noise tests
  exercise the math without hitting cfg clamps."""
  return make_velocity_task(
    lin_vel_x_range=(-10.0, 10.0),
    lin_vel_y_range=(-10.0, 10.0),
    ang_vel_z_range=(-10.0, 10.0),
    window_frames=window_frames,
    command_noise=command_noise,
  )


class TestVelocityExtraction:
  def test_body_frame_passthrough_when_robot_aligned_with_world(self):
    """Identity quaternion → body frame == world frame; cmd = [vx_w, vy_w, wz_w]."""
    lin = torch.zeros(5, 3)
    ang = torch.zeros(5, 3)
    lin[2] = torch.tensor([1.0, 0.5, 0.7])  # z-component should be dropped
    ang[2] = torch.tensor([0.2, 0.3, 1.5])  # only z used for yaw rate
    motion = FakeMotion(lin, ang)

    velocity_task = _velocity_task()
    motion_times = torch.tensor([2])
    aux = identity_aux(1)
    goal = velocity_task.extract_training_goal(motion, motion_times, aux)
    assert goal.shape == (1, 3)
    assert torch.allclose(goal[0], torch.tensor([1.0, 0.5, 1.5]), atol=1e-5)

  def test_yawed_robot_projects_into_body_frame(self):
    """Robot facing +y, motion lin vel in +x → body-frame x = 0, body-frame y = -1."""
    lin = torch.zeros(5, 3)
    ang = torch.zeros(5, 3)
    lin[0] = torch.tensor([1.0, 0.0, 0.0])
    ang[0] = torch.tensor([0.0, 0.0, 0.8])  # world yaw rate = body yaw rate
    motion = FakeMotion(lin, ang)

    velocity_task = _velocity_task()
    aux = torch.zeros(1, 7)
    # yaw = +π/2 about z: quat (w, x, y, z) = (cos π/4, 0, 0, sin π/4).
    aux[0, 3] = math.cos(math.pi / 4)
    aux[0, 6] = math.sin(math.pi / 4)
    motion_times = torch.tensor([0])
    goal = velocity_task.extract_training_goal(motion, motion_times, aux)
    # World +x rotated into body frame of a +π/2-yawed robot → body -y.
    assert torch.allclose(goal[0], torch.tensor([0.0, -1.0, 0.8]), atol=1e-5)


class TestCenteredWindow:
  def test_window_averages_centered_motion_velocity(self):
    """window_frames=3 at time 4 averages frames {3, 4, 5} of root_lin_vel_w."""
    lin = torch.zeros(10, 3)
    ang = torch.zeros(10, 3)
    lin[3] = torch.tensor([1.0, 0.0, 0.0])
    lin[4] = torch.tensor([2.0, 0.0, 0.0])
    lin[5] = torch.tensor([3.0, 0.0, 0.0])
    motion = FakeMotion(lin, ang)

    task = _velocity_task(window_frames=3)
    goal = task.extract_training_goal(motion, torch.tensor([4]), identity_aux(1))
    # mean of {1, 2, 3} = 2 on the x-axis.
    assert torch.allclose(goal[0, 0], torch.tensor(2.0), atol=1e-5)

  def test_window_clamps_at_clip_start(self):
    """Indices before t=0 clamp to frame 0."""
    lin = torch.zeros(5, 3)
    ang = torch.zeros(5, 3)
    # window=3 at t=0 → indices {-1, 0, 1} → clamped {0, 0, 1}.
    # lin[0]=3, lin[1]=0 → mean = (3+3+0)/3 = 2.0.
    lin[0] = torch.tensor([3.0, 0.0, 0.0])
    motion = FakeMotion(lin, ang)

    task = _velocity_task(window_frames=3)
    goal = task.extract_training_goal(motion, torch.tensor([0]), identity_aux(1))
    assert torch.allclose(goal[0, 0], torch.tensor(2.0), atol=1e-5)

  def test_window_clamps_at_clip_end(self):
    """Indices past the last frame clamp to the last frame."""
    lin = torch.zeros(5, 3)
    ang = torch.zeros(5, 3)
    # 5 frames (0..4). window=3 at t=4 → indices {3, 4, 5} → clamped {3, 4, 4}.
    # lin[3]=0, lin[4]=3 → mean = (0+3+3)/3 = 2.0.
    lin[4] = torch.tensor([3.0, 0.0, 0.0])
    motion = FakeMotion(lin, ang)

    task = _velocity_task(window_frames=3)
    goal = task.extract_training_goal(motion, torch.tensor([4]), identity_aux(1))
    assert torch.allclose(goal[0, 0], torch.tensor(2.0), atol=1e-5)


class TestCommandNoise:
  def test_zero_motion_with_noise_stays_in_half_width(self):
    """With reference = 0 and noise half-width h, output is in [-h, +h]."""
    motion = FakeMotion(torch.zeros(2, 3), torch.zeros(2, 3))
    task = _velocity_task(command_noise=(0.4, 0.2, 0.6))
    motion_times = torch.zeros(64, dtype=torch.long)
    cmd = task.extract_training_goal(motion, motion_times, identity_aux(64))
    assert cmd[:, 0].min() >= -0.4 - 1e-6 and cmd[:, 0].max() <= 0.4 + 1e-6
    assert cmd[:, 1].min() >= -0.2 - 1e-6 and cmd[:, 1].max() <= 0.2 + 1e-6
    assert cmd[:, 2].min() >= -0.6 - 1e-6 and cmd[:, 2].max() <= 0.6 + 1e-6

  def test_clamped_to_cfg_ranges(self):
    """Huge noise still bounded by configured ranges (cfg lo/hi clamp)."""
    motion = FakeMotion(torch.zeros(2, 3), torch.zeros(2, 3))
    task = make_velocity_task(
      lin_vel_x_range=(-1.0, 1.0),
      lin_vel_y_range=(-0.5, 0.5),
      ang_vel_z_range=(-1.0, 1.0),
      window_frames=0,
      command_noise=(100.0, 100.0, 100.0),
    )
    motion_times = torch.zeros(64, dtype=torch.long)
    cmd = task.extract_training_goal(motion, motion_times, identity_aux(64))
    assert cmd[:, 0].min() >= -1.0 and cmd[:, 0].max() <= 1.0
    assert cmd[:, 1].min() >= -0.5 and cmd[:, 1].max() <= 0.5
    assert cmd[:, 2].min() >= -1.0 and cmd[:, 2].max() <= 1.0


class TestInferenceHelpers:
  def test_build_inference_goal_obs_is_identity(self):
    """Raw goal is already body-frame; build_obs is a passthrough."""
    velocity_task = _velocity_task()
    raw = torch.tensor([[0.5, -0.2, 0.3]])
    obs = velocity_task.build_inference_goal_obs(raw)
    assert obs.shape == (1, 3)
    assert torch.allclose(obs[0], raw[0])


class TestResolveTaskSpecs:
  def test_motion_and_velocity(self):
    rep = MagicMock()
    specs = resolve_task_specs(TasksCfg(), rep, num_goals=87)
    names = [s.name for s in specs]
    assert names == ["motion", "velocity"]
    # motion goal_dim = num_goals - rel_pos_dim (3 * NUM_GOAL_FRAMES = 30) = 57
    assert specs[0].goal_dim == 57
    assert specs[1].goal_dim == 3
    assert specs[1].raw_goal_dim == 3

  def test_teleop_opt_in(self):
    rep = MagicMock()
    rep.body_names = ("pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link")
    specs = resolve_task_specs(
      TasksCfg(teleop=TeleopTaskCfg(enabled=True)), rep, num_goals=87
    )
    assert [s.name for s in specs] == ["motion", "velocity", "teleop"]
    assert specs[2].goal_dim == 21
    assert specs[2].raw_goal_dim == 15
    assert len(specs[2].goal_specs) == 15

    specs_flag = resolve_task_specs(
      TasksCfg(), rep, num_goals=87, include_teleop=True
    )
    assert [s.name for s in specs_flag] == ["motion", "velocity", "teleop"]


class FakeTeleopMotion:
  """Minimal MotionLoader stand-in with body_state() for teleop extraction tests."""

  def __init__(
    self,
    root_lin_vel_w: torch.Tensor,
    root_ang_vel_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    body_pos_w: torch.Tensor,
    body_quat_w: torch.Tensor,
  ) -> None:
    self.root_lin_vel_w = root_lin_vel_w
    self.root_ang_vel_w = root_ang_vel_w
    self.root_quat_w = root_quat_w
    self._body_pos_w = body_pos_w
    self._body_quat_w = body_quat_w

  def body_state(self, frames: torch.Tensor):
    zeros = torch.zeros_like(self._body_pos_w[frames])
    return self._body_pos_w[frames], self._body_quat_w[frames], zeros, zeros


class TestTeleopExtraction:
  BODY_NAMES = ("pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link")

  def _make_yawed_motion(self) -> FakeTeleopMotion:
    """Pelvis translated to (10, -5, 0.75) and yawed +90 deg about Z.
    In pelvis frame:
      left wrist  at (+0.30, +0.20, +0.10), identity rel rot
      right wrist at (+0.35, -0.25, +0.15), identity rel rot
    """
    t = 4
    c, s = math.cos(math.pi / 4), math.sin(math.pi / 4)
    q_yaw90 = torch.tensor([c, 0.0, 0.0, s]).expand(t, 4).clone()

    pelvis_pos = torch.tensor([10.0, -5.0, 0.75]).expand(t, 3).clone()
    # Rotating (x, y, z) by +90 deg about Z gives (-y, x, z).
    left_pos_w = pelvis_pos + torch.tensor([-0.20, 0.30, 0.10])
    right_pos_w = pelvis_pos + torch.tensor([0.25, 0.35, 0.15])

    body_pos_w = torch.stack([pelvis_pos, left_pos_w, right_pos_w], dim=1)
    body_quat_w = torch.stack([q_yaw90, q_yaw90, q_yaw90], dim=1)

    lin = torch.zeros(t, 3)
    ang = torch.zeros(t, 3)
    lin[:, 1] = 0.6  # world +y == body +x when yawed +90 deg
    ang[:, 2] = 0.4
    return FakeTeleopMotion(lin, ang, q_yaw90, body_pos_w, body_quat_w)

  def test_pelvis_frame_invariance_and_layout(self):
    motion = self._make_yawed_motion()
    cfg = TeleopTaskCfg(
      enabled=True,
      vel_window_frames=1,
      vel_noise=(0.0, 0.0, 0.0),
      wrist_pos_noise=(0.0, 0.0, 0.0),
      wrist_ori_noise=0.0,
    )
    task = make_teleop_task(cfg, self.BODY_NAMES)

    aux = torch.zeros(2, 7)
    aux[:, 3:7] = motion.root_quat_w[:2]
    goal = task.extract_training_goal(motion, torch.tensor([0, 2]), aux)

    assert goal.shape == (2, 21)
    # Velocity in body frame: [0.6, 0.0, 0.4]
    assert torch.allclose(goal[0, 0:3], torch.tensor([0.6, 0.0, 0.4]), atol=1e-5)
    # Left wrist pos in pelvis frame: [0.30, 0.20, 0.10]
    assert torch.allclose(goal[0, 3:6], torch.tensor([0.30, 0.20, 0.10]), atol=1e-5)
    # Left wrist identity rot6d (first two columns of I_3 flattened row-major)
    id_rot6d = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    assert torch.allclose(goal[0, 6:12], id_rot6d, atol=1e-5)
    # Right wrist pos in pelvis frame: [0.35, -0.25, 0.15]
    assert torch.allclose(goal[0, 12:15], torch.tensor([0.35, -0.25, 0.15]), atol=1e-5)
    assert torch.allclose(goal[0, 15:21], id_rot6d, atol=1e-5)

  def test_replay_roundtrip_matches_noise_free_training_goal(self):
    motion = self._make_yawed_motion()
    cfg = TeleopTaskCfg(
      enabled=True,
      vel_window_frames=1,
      vel_noise=(0.0, 0.0, 0.0),
      wrist_pos_noise=(0.0, 0.0, 0.0),
      wrist_ori_noise=0.0,
    )
    task = make_teleop_task(cfg, self.BODY_NAMES)
    assert task.precompute_replay_goal is not None
    assert task.build_inference_goal_obs is not None

    replay_raw = task.precompute_replay_goal(motion)
    assert replay_raw.shape == (4, 15)
    replay_goal = task.build_inference_goal_obs(replay_raw)

    aux = torch.zeros(4, 7)
    aux[:, 3:7] = motion.root_quat_w
    train_goal = task.extract_training_goal(motion, torch.arange(4), aux)
    assert torch.allclose(replay_goal, train_goal, atol=1e-4)

  def test_noise_stays_bounded_and_rot6d_orthonormal(self):
    motion = self._make_yawed_motion()
    cfg = TeleopTaskCfg(
      enabled=True,
      vel_window_frames=1,
      vel_noise=(0.2, 0.2, 0.3),
      wrist_pos_noise=(0.05, 0.05, 0.05),
      wrist_ori_noise=0.2,
    )
    task = make_teleop_task(cfg, self.BODY_NAMES)
    times = torch.zeros(64, dtype=torch.long)
    aux = torch.zeros(64, 7)
    aux[:, 3:7] = motion.root_quat_w[0]
    goal = task.extract_training_goal(motion, times, aux)
    assert goal.shape == (64, 21)
    assert torch.isfinite(goal).all()

    # Check both rot6d blocks remain unit-norm & orthogonal columns.
    for sl in (slice(6, 12), slice(15, 21)):
      cols = goal[:, sl].unflatten(-1, (3, 2))
      c0, c1 = cols[..., 0], cols[..., 1]
      assert torch.allclose(c0.norm(dim=-1), torch.ones(64), atol=1e-4)
      assert torch.allclose(c1.norm(dim=-1), torch.ones(64), atol=1e-4)
      assert torch.allclose((c0 * c1).sum(dim=-1), torch.zeros(64), atol=1e-4)
