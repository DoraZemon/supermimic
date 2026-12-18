"""Release/observation alignment and fail-closed offline replay."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import mjlab.tasks  # noqa: F401
import numpy as np
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv

import supermimic.tasks  # noqa: F401
from supermimic.deploy.basket import (
  BASE,
  DEFAULT_WEIGHTS,
  BasketShadow,
  DepthFrameGuard,
  build_observation,
  check_release,
  joint_indices,
)
from supermimic.deploy.preflight import replay
from supermimic.tasks.basket.e2e_morphmimic_copilot import (
  g1_basket_morphmimic_e2e_copilot_v1_env_cfg,
)
from supermimic.tasks.basket.vision_student import (
  split_skill1_teacher_obs,
  split_skill2_teacher_obs,
)

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / DEFAULT_WEIGHTS


def test_preflight_without_simulator():
  code = """
import sys
from supermimic.deploy.preflight import main
main()
assert not {'mjlab', 'mujoco', 'warp', 'onnx', 'unitree_sdk2py'}.intersection(sys.modules)
"""
  subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def test_corrupt_release_rejected(tmp_path):
  (tmp_path / "inference.json").write_text((WEIGHTS / "inference.json").read_text())
  (tmp_path / BASE).write_bytes(b"truncated")
  with pytest.raises(ValueError, match="SHA-256"):
    check_release(tmp_path)


def test_recording_errors_are_not_silently_accepted(tmp_path):
  model = BasketShadow(WEIGHTS)
  with np.load(WEIGHTS / "reference.npz") as f:
    arrays = {k: f[k][:1] for k in f.files}
  path = tmp_path / "bad.npz"
  arrays["aux1"][0, 0] += 1.0
  np.savez(path, **arrays)
  with pytest.raises(ValueError, match="aux1"):
    replay(model, path)
  arrays["depth_m"][:] = 0
  np.savez(path, **arrays)
  with pytest.raises(ValueError, match="Missing depth"):
    replay(model, path)


def test_manifest_and_previous_step_match_morphmimic_observations():
  manifest = json.loads((WEIGHTS / "inference.json").read_text())
  cfg = g1_basket_morphmimic_e2e_copilot_v1_env_cfg(
    morphmimic_pt_path=str(WEIGHTS / BASE), speed_scale_range=(0.75, 0.75)
  )
  cfg.scene.num_envs = 1
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  try:
    env.reset()
    term = env.action_manager.get_term("body_residual")
    robot = env.scene["robot"]
    assert list(robot.joint_names) == manifest["student_names"]
    assert list(term._body_joint_names) == manifest["body_names"]
    assert term._grasp.step_dt == env.physics_dt
    raw = torch.linspace(-0.3, 0.3, 29).reshape(1, 29)
    obs, *_ = env.step(raw)
    for skill, split, previous in (
      (1, split_skill1_teacher_obs, raw),
      (2, split_skill2_teacher_obs, torch.zeros_like(raw)),
    ):
      expected, _ = split(obs[f"skill{skill}_actor"])
      actual = build_observation(
        gravity_b=robot.data.projected_gravity_b,
        omega_b=robot.data.root_link_ang_vel_b,
        q=robot.data.joint_pos,
        qd=robot.data.joint_vel,
        q_default=torch.tensor(manifest[f"skill{skill}_default"]),
        previous_teleop=term.human_goal,
        previous_base=term.base_action,
        gripper=term.gripper_cmd,
        previous_raw=previous,
      )
      torch.testing.assert_close(actual, expected)
  finally:
    env.close()


def test_repeated_and_stale_camera_samples():
  guard = DepthFrameGuard(max_age_s=0.050)
  assert guard.check(now=1.00, captured=0.99)
  assert not guard.check(now=1.02, captured=0.99)
  with pytest.raises(ValueError, match="Stale"):
    guard.check(now=1.06, captured=0.99)
  with pytest.raises(ValueError, match="Out-of-order"):
    guard.check(now=1.08, captured=0.98)
  with pytest.raises(ValueError, match="Non-finite"):
    guard.check(now=1.10, captured=float("nan"))
  assert guard.check(now=1.12, captured=1.11)


def test_joint_order_mapping_rejects_missing_and_duplicate_names():
  order = ["b", "a", "c"]
  assert joint_indices(order, ["a", "c", "b"]) == [1, 2, 0]
  with pytest.raises(ValueError, match="Missing"):
    joint_indices(order, ["z"])
  with pytest.raises(ValueError, match="Duplicate"):
    joint_indices(["a", "a"], ["a"])
