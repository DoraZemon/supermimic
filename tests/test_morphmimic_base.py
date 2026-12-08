"""Unit tests & ONNX numerical parity checks for FrozenMorphMimicMotionBase."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from onnx.reference import ReferenceEvaluator

from supermimic.tasks.basket.morphmimic_base import (
  MORPHMIMIC_GOAL_DIM,
  MORPHMIMIC_OBS_HIST_DIM,
  FrozenMorphMimicMotionBase,
  MorphMimicProprioHistory,
  build_morphmimic_goal_motion,
  load_morphmimic_robot_constants,
  rot6d_from_quat_torch,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ONNX_PATH = _REPO_ROOT / "checkpoints" / "morphmimic_v01" / "morphmimic_policy" / "policy.onnx"
_JSON_PATH = _REPO_ROOT / "checkpoints" / "morphmimic_v01" / "morphmimic_policy" / "g1_amber.json"


def _np_rot6d(q: np.ndarray) -> np.ndarray:
  r, i, j, k = np.moveaxis(q, -1, 0)
  s = 2.0 / np.sum(q * q, axis=-1)
  return np.stack(
    (
      1 - s * (j * j + k * k),
      s * (i * j - k * r),
      s * (i * j + k * r),
      1 - s * (i * i + k * k),
      s * (i * k - j * r),
      s * (j * k + i * r),
    ),
    axis=-1,
  )


def test_rot6d_matches_morphmimic_obs_py() -> None:
  rng = np.random.default_rng(0)
  q = rng.normal(size=(8, 10, 4)).astype(np.float32)
  q /= np.linalg.norm(q, axis=-1, keepdims=True)
  expected = _np_rot6d(q)
  actual = rot6d_from_quat_torch(torch.from_numpy(q)).numpy()
  assert np.allclose(actual, expected, atol=1e-6)
  # Identity quaternion -> [1, 0, 0, 1, 0, 0]
  ident = rot6d_from_quat_torch(torch.tensor([[1.0, 0.0, 0.0, 0.0]])).numpy()[0]
  assert np.allclose(ident, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0], atol=1e-6)


def test_proprio_history_oldest_first_and_reset_fill() -> None:
  hist = MorphMimicProprioHistory(num_envs=2, device="cpu", length=3, frame_dim=4)
  f0 = torch.tensor([[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]])
  out0 = hist.push(f0).reshape(2, 3, 4)
  # First push fills all slots
  assert torch.allclose(out0[0], f0[0].unsqueeze(0).expand(3, 4))
  assert torch.allclose(out0[1], f0[1].unsqueeze(0).expand(3, 4))

  f1 = torch.tensor([[3.0, 3.0, 3.0, 3.0], [4.0, 4.0, 4.0, 4.0]])
  out1 = hist.push(f1).reshape(2, 3, 4)
  # Oldest first: [f0, f0, f1]
  assert torch.allclose(out1[0, 0], f0[0])
  assert torch.allclose(out1[0, 2], f1[0])

  # Reset only env 0
  hist.reset(torch.tensor([0]))
  f2 = torch.tensor([[9.0, 9.0, 9.0, 9.0], [5.0, 5.0, 5.0, 5.0]])
  out2 = hist.push(f2).reshape(2, 3, 4)
  assert torch.allclose(out2[0], f2[0].unsqueeze(0).expand(3, 4))
  assert torch.allclose(out2[1, 0], f0[1])
  assert torch.allclose(out2[1, 1], f1[1])
  assert torch.allclose(out2[1, 2], f2[1])


def test_build_morphmimic_goal_motion_shape_and_identity() -> None:
  bsz, k = 3, 10
  ref_q = torch.zeros(bsz, k, 29)
  ref_qd = torch.zeros(bsz, k, 29)
  ref_root_pos = torch.tensor([1.0, 2.0, 0.76]).view(1, 1, 3).expand(bsz, k, 3).clone()
  ref_root_quat = torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 1, 4).expand(bsz, k, 4).clone()
  ref_anchor_pos = torch.tensor([1.0, 2.0, 0.83]).view(1, 1, 3).expand(bsz, k, 3).clone()
  ref_anchor_quat = ref_root_quat.clone()
  robot_anchor_quat = torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 4).expand(bsz, 4).clone()

  goal = build_morphmimic_goal_motion(
    ref_q=ref_q,
    ref_qd=ref_qd,
    ref_root_pos_w=ref_root_pos,
    ref_root_quat_w=ref_root_quat,
    ref_anchor_pos_w=ref_anchor_pos,
    ref_anchor_quat_w=ref_anchor_quat,
    robot_anchor_quat_w=robot_anchor_quat,
  )
  assert goal.shape == (bsz, MORPHMIMIC_GOAL_DIM)
  frames = goal.reshape(bsz, k, 67)
  # XY relative to ref_root_pos[0] is 0, Z is absolute anchor Z (0.83)
  assert torch.allclose(frames[0, 0, 58:61], torch.tensor([0.0, 0.0, 0.83]), atol=1e-5)
  # Identity relative rotation -> [1, 0, 0, 1, 0, 0]
  assert torch.allclose(
    frames[0, 0, 61:67], torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]), atol=1e-5
  )


@pytest.mark.skipif(not (_ONNX_PATH.exists() and _JSON_PATH.exists()), reason="MorphMimic v0.1 not downloaded")
def test_onnx_parity_and_pt_roundtrip(tmp_path: Path) -> None:
  consts = load_morphmimic_robot_constants(_JSON_PATH)
  assert len(consts.canonical_joint_names) == 29
  assert consts.physics_dt == 0.005
  assert consts.decimation == 4

  base = FrozenMorphMimicMotionBase.from_onnx_and_json(_ONNX_PATH, _JSON_PATH, device="cpu")
  cfg = json.loads(_JSON_PATH.read_text())
  inp = cfg["inputs"]

  rng = np.random.default_rng(42)
  bsz = 16
  obs_hist = rng.normal(0.0, 0.5, size=(bsz, MORPHMIMIC_OBS_HIST_DIM)).astype(np.float32)
  goal_motion = rng.normal(0.0, 0.5, size=(bsz, MORPHMIMIC_GOAL_DIM)).astype(np.float32)

  # Run official ONNX ReferenceEvaluator
  model = onnx.load(str(_ONNX_PATH))
  sess = ReferenceEvaluator(model)
  onnx_feeds = {
    "obs_history": obs_hist,
    "goal_motion": goal_motion,
    "goal_human": np.zeros((bsz, 2160), dtype=np.float32),
    "human_point_mask": np.zeros((bsz, 24), dtype=bool),
    "human_frame_mask": np.zeros((bsz, 10), dtype=bool),
    "human_heading": np.zeros((bsz, 60), dtype=np.float32),
    "human_heading_mask": np.zeros((bsz,), dtype=bool),
    "obs_mean": np.asarray(inp["obs_mean"], dtype=np.float32),
    "obs_var": np.asarray(inp["obs_var"], dtype=np.float32),
    "goal_mean": np.asarray(inp["goal_mean"], dtype=np.float32),
    "goal_var": np.asarray(inp["goal_var"], dtype=np.float32),
    "human_mean": np.asarray(inp["human_mean"], dtype=np.float32),
    "human_var": np.asarray(inp["human_var"], dtype=np.float32),
    "heading_mean": np.asarray(inp["heading_mean"], dtype=np.float32),
    "heading_var": np.asarray(inp["heading_var"], dtype=np.float32),
    "morph": np.asarray(inp["morph"], dtype=np.float32),
  }
  onnx_action_motion = sess.run(["action_motion"], onnx_feeds)[0]

  torch_action_motion = base(
    torch.from_numpy(obs_hist), torch.from_numpy(goal_motion)
  ).numpy()

  max_abs_diff = float(np.max(np.abs(torch_action_motion - onnx_action_motion)))
  assert max_abs_diff < 1e-4, f"ONNX parity failed: max_abs_diff={max_abs_diff}"

  # Save & reload unpacked .pt roundtrip
  pt_file = tmp_path / "morphmimic_g1_motion.pt"
  base.save_unpacked(pt_file, json_path=_JSON_PATH)
  reloaded = FrozenMorphMimicMotionBase.from_unpacked_pt(pt_file, device="cpu")
  reloaded_out = reloaded(
    torch.from_numpy(obs_hist), torch.from_numpy(goal_motion)
  ).numpy()
  assert float(np.max(np.abs(reloaded_out - torch_action_motion))) < 1e-6
