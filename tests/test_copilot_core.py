"""Unit tests for the task-agnostic ``supermimic.copilot`` core package."""

from __future__ import annotations

import torch

from supermimic.copilot import (
  EgocentricVisionStudent,
  JointTargetSmoother,
  OneWayDwellLatch,
  VisionEstimateEMA,
  compose_residual_action,
  compute_linear_spatial_gate,
)


def test_linear_spatial_gate_and_force_on() -> None:
  dist = torch.tensor([0.10, 0.30, 0.375, 0.45, 0.80])
  gate = compute_linear_spatial_gate(dist, dist_on=0.30, dist_off=0.45)
  torch.testing.assert_close(gate, torch.tensor([1.0, 1.0, 0.5, 0.0, 0.0]))

  forced = compute_linear_spatial_gate(
    dist, dist_on=0.30, dist_off=0.45, force_on=torch.tensor([False, False, False, False, True])
  )
  assert float(forced[-1]) == 1.0


def test_compose_residual_action_bounds() -> None:
  base = torch.ones(2, 4)
  raw = torch.full((2, 4), 100.0)
  gate = torch.tensor([0.0, 0.5])
  alpha = torch.tensor([0.2, 0.4, 0.6, 0.8])
  total, res = compose_residual_action(base, raw, gate, alpha)
  torch.testing.assert_close(res[0], torch.zeros(4))
  torch.testing.assert_close(res[1], 0.5 * alpha, atol=1e-5, rtol=1e-5)
  torch.testing.assert_close(total, base + res)


def test_vision_ema_and_one_way_dwell_latch() -> None:
  ema = VisionEstimateEMA(alpha=0.5)
  v1 = ema.update(torch.tensor([[2.0, 4.0], [1.0, 1.0]]))
  assert v1 is not None
  v2 = ema.update(torch.tensor([[4.0, 6.0], [3.0, 5.0]]))
  assert v2 is not None
  torch.testing.assert_close(v2[0], torch.tensor([3.0, 5.0]))
  ema.reset(torch.tensor([1]))
  assert float(ema.value[1].abs().max()) == 0.0

  latch = OneWayDwellLatch(num_envs=2, dwell_s=0.06, step_dt=0.02, ramp_time_s=0.04)
  latch.step(torch.tensor([True, True]))
  latch.step(torch.tensor([True, False]))
  assert not bool(latch.latched.any())
  cmd = latch.step(torch.tensor([True, False]))
  assert bool(latch.latched[0]) and not bool(latch.latched[1])
  assert float(cmd[0]) == 0.5
  # Remains latched even if ready flips False (e.g. post-grasp occlusion)
  cmd2 = latch.step(torch.tensor([False, False]))
  assert bool(latch.latched[0]) and float(cmd2[0]) == 1.0


def test_egocentric_vision_student_arbitrary_task_dims() -> None:
  # Arbitrary new task: e.g. drawer opening with 160D proprio, 12D aux state, 29D action
  net = EgocentricVisionStudent(
    in_channels=1, image_size=64, proprio_dim=160, action_dim=29, priv_dim=12
  )
  img = torch.rand(3, 1, 64, 64)
  prop = torch.randn(3, 160)
  act, priv = net(img, prop)
  assert act.shape == (3, 29)
  assert priv.shape == (3, 12)


def test_joint_target_smoother_separates_upper_and_lower() -> None:
  upper_mask = torch.tensor([False, False, True, True])
  smoother = JointTargetSmoother(
    num_envs=2,
    upper_mask=upper_mask,
    step_dt=0.02,
    upper_ema=0.5,
    lower_ema=1.0,
    upper_max_vel_rad_s=2.0,  # max 0.04 rad per 0.02s step
  )
  q0 = torch.zeros(2, 4)
  q_tgt = torch.ones(2, 4)
  q1 = smoother.step(q_tgt, q_current=q0)
  # Lower joints pass through directly; upper joints are slew-limited to 0.04 rad
  torch.testing.assert_close(q1[:, :2], torch.ones(2, 2))
  torch.testing.assert_close(q1[:, 2:], torch.full((2, 2), 0.04))
