"""Unit tests for G1 head-mounted egocentric camera helpers."""

from __future__ import annotations

import math

import numpy as np

from supermimic.tasks.basket.egocentric import (
  G1_HEAD_CAM_NAME,
  G1_HEAD_CAM_PARENT_BODY,
  head_camera_quat_from_pitch,
  make_g1_head_camera_cfg,
)
from supermimic.tasks.basket.vision_student import (
  SKILL1_PRIV_DIM,
  SKILL1_STUDENT_PROPRIO_DIM,
  DepthNoiseCfg,
  DepthStream,
  Skill1VisionStudent,
  build_vision_input,
  split_skill1_teacher_obs,
)


def _quat_to_rotmat(q: tuple[float, float, float, float]) -> np.ndarray:
  w, x, y, z = q
  return np.array(
    [
      [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ],
    dtype=np.float64,
  )


def test_head_camera_quat_optical_axis_and_right_hand_frame() -> None:
  for pitch_deg in (0.0, 30.0, 47.6, 60.0):
    q = head_camera_quat_from_pitch(pitch_deg)
    assert math.isclose(sum(v * v for v in q), 1.0, rel_tol=1e-6, abs_tol=1e-6)
    r = _quat_to_rotmat(q)
    # Optical axis in MuJoCo is -Z_cam
    look_dir = -r[:, 2]
    p = math.radians(pitch_deg)
    expected_look = np.array([math.cos(p), 0.0, -math.sin(p)])
    assert np.allclose(look_dir, expected_look, atol=1e-6)
    # Image +X points to robot right (-Y_torso)
    assert np.allclose(r[:, 0], np.array([0.0, -1.0, 0.0]), atol=1e-6)
    # Proper right-handed rotation
    assert math.isclose(float(np.linalg.det(r)), 1.0, abs_tol=1e-6)


def test_make_g1_head_camera_cfg_defaults() -> None:
  cfg = make_g1_head_camera_cfg(width=64, height=64, data_types=("depth",))
  assert cfg.name == G1_HEAD_CAM_NAME
  assert cfg.parent_body == G1_HEAD_CAM_PARENT_BODY
  assert cfg.width == 64
  assert cfg.height == 64
  assert cfg.data_types == ("depth",)


def test_skill1_vision_student_shapes() -> None:
  import torch

  obs = torch.randn(4, 182)
  proprio, priv = split_skill1_teacher_obs(obs)
  assert proprio.shape == (4, SKILL1_STUDENT_PROPRIO_DIM)
  assert priv.shape == (4, SKILL1_PRIV_DIM)

  rgb = torch.randint(0, 255, (4, 64, 64, 3), dtype=torch.uint8)
  depth = torch.rand(4, 64, 64, 1) * 2.0
  x_depth = build_vision_input(modality="depth", rgb_bhw3=None, depth_bhw1=depth)
  x_rgbd = build_vision_input(modality="rgbd", rgb_bhw3=rgb, depth_bhw1=depth)
  assert x_depth.shape == (4, 1, 64, 64)
  assert x_rgbd.shape == (4, 4, 64, 64)

  net = Skill1VisionStudent(in_channels=4, image_size=64)
  act, priv_pred = net(x_rgbd, proprio)
  assert act.shape == (4, 29)
  assert priv_pred.shape == (4, SKILL1_PRIV_DIM)


def test_depth_delay_resets_only_finished_worlds() -> None:
  import torch

  stream = DepthStream(DepthNoiseCfg(delay_frames=2), 'cpu', 42)
  first = torch.ones(2, 3, 3, 1)
  stream.frame(first)
  stream.frame(first * 2)
  delayed = stream.frame(first * 3, torch.tensor([True, False]))
  torch.testing.assert_close(delayed[0], first[0] * 3)
  torch.testing.assert_close(delayed[1], first[1])


def test_depth_blind_range_and_seeded_noise() -> None:
  import torch

  depth = torch.tensor([0.0, float('nan'), 0.16, 0.70, 1.20]).reshape(1, 1, 5, 1)
  cfg = DepthNoiseCfg(blind_range_m=0.18, noise_std_m=0.004)
  first = DepthStream(cfg, 'cpu', 123).frame(depth)
  second = DepthStream(cfg, 'cpu', 123).frame(depth)
  torch.testing.assert_close(first, second)
  assert first.flatten()[:3].count_nonzero() == 0
  assert not torch.equal(first.flatten()[3:], depth.flatten()[3:])


def test_vision_quat_from_handle_axis_preserves_handle_and_upright() -> None:
  import torch
  from mjlab.utils.lab_api.math import quat_apply

  from supermimic.tasks.basket.e2e_copilot import _vision_quat_from_handle_axis

  palm_q = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
  # First: horizontal handle along +Y (upright=1.0); second: tilted 30 deg toward +Z (upright=cos 30 deg).
  axis = torch.tensor([[0.0, 1.0, 0.0], [0.0, math.cos(math.pi / 6), math.sin(math.pi / 6)]])
  q_hat = _vision_quat_from_handle_axis(palm_q, axis)
  y_w = quat_apply(q_hat, torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]))
  z_w = quat_apply(q_hat, torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]))
  torch.testing.assert_close(y_w, axis, atol=1e-5, rtol=1e-5)
  torch.testing.assert_close(
    z_w[:, 2], torch.tensor([1.0, math.cos(math.pi / 6)]), atol=1e-5, rtol=1e-5
  )
