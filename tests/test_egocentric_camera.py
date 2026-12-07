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
