"""CPU unit tests for MorphMimic Stage 2 Copilot (Skill 1 & Skill 2) integration."""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from supermimic.tasks.basket.assets import get_g1_dex3_spec
from supermimic.tasks.basket.e2e_morphmimic_copilot import (
  g1_basket_morphmimic_e2e_copilot_v1_env_cfg,
)
from supermimic.tasks.basket.morphmimic_base import MORPHMIMIC_GOAL_DIM
from supermimic.tasks.basket.morphmimic_copilot import (
  g1_basket_morphmimic_copilot_v1_env_cfg,
  g1_basket_morphmimic_place_copilot_v1_env_cfg,
)
from supermimic.tasks.basket.morphmimic_motion_human import (
  BatchedG1RightArmIK,
  MotionCommandAdapter,
)


def test_right_arm_fk_matches_mujoco_xml() -> None:
  """Verify BatchedG1RightArmIK FK matches compiled MuJoCo G1 XML to < 1 mm."""
  mj_model = get_g1_dex3_spec().compile()
  mj_data = mujoco.MjData(mj_model)

  r_jnames = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
  ]
  q_test = np.array([-0.55, -0.25, 0.15, 0.85, 0.90, -0.20, 0.10], dtype=np.float32)
  for name, val in zip(r_jnames, q_test, strict=True):
    jid = mj_model.joint(name).id
    mj_data.qpos[mj_model.jnt_qposadr[jid]] = float(val)
  mujoco.mj_forward(mj_model, mj_data)

  torso_id = mj_model.body("torso_link").id
  wrist_id = mj_model.body("right_wrist_yaw_link").id
  r_torso = mj_data.xmat[torso_id].reshape(3, 3)
  p_expected = r_torso.T @ (mj_data.xpos[wrist_id] - mj_data.xpos[torso_id])

  ik = BatchedG1RightArmIK("cpu")
  p_fk, q_fk, _, _ = ik.forward_kinematics(torch.from_numpy(q_test).unsqueeze(0))
  err_m = float(np.linalg.norm(p_fk[0].numpy() - p_expected))
  assert err_m < 1e-3, f"FK mismatch vs MuJoCo XML: {err_m:.6f} m"

  # Verify IK recovers target pose from a perturbed initial guess
  q_init = torch.from_numpy(q_test).unsqueeze(0) + torch.tensor([[0.25, -0.15, 0.1, -0.2, 0.2, 0.1, -0.1]])
  q_sol = ik.solve(p_fk, q_fk, q_init, num_iters=8)
  p_sol, _, _, _ = ik.forward_kinematics(q_sol)
  ik_err_m = float(torch.norm(p_sol - p_fk).item())
  assert ik_err_m < 0.005, f"IK position error too large: {ik_err_m:.4f} m"


def test_motion_command_adapter_670d_standing_and_walking() -> None:
  default_q = torch.zeros(29)
  adapter = MotionCommandAdapter(
    num_envs=4, step_dt=0.02, default_joint_pos=default_q, device="cpu"
  )
  pelvis_pos = torch.tensor([[0.0, 0.0, 0.76]]).expand(4, 3).clone()
  pelvis_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(4, 4).clone()

  # Standing goal (v=0) + valid row-major rot6d (identity = [1,0, 0,1, 0,0])
  goal_21 = torch.zeros(4, 21)
  goal_21[:, 6:12] = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
  goal_21[:, 12:15] = torch.tensor([0.28, -0.20, 0.18])
  goal_21[:, 15:21] = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
  g_stand = adapter.compute(
    goal_21d=goal_21,
    pelvis_pos_w=pelvis_pos,
    pelvis_quat_w=pelvis_quat,
    robot_anchor_quat_w=pelvis_quat,
  )
  assert g_stand.shape == (4, MORPHMIMIC_GOAL_DIM)
  assert torch.isfinite(g_stand).all()

  # Walking goal (vx=0.5, wz=-0.4) -> leg joints must depart from static default
  goal_21[:, 0] = 0.5
  goal_21[:, 2] = -0.4
  g_walk = adapter.compute(
    goal_21d=goal_21,
    pelvis_pos_w=pelvis_pos,
    pelvis_quat_w=pelvis_quat,
    robot_anchor_quat_w=pelvis_quat,
  )
  assert g_walk.shape == (4, MORPHMIMIC_GOAL_DIM)
  assert torch.isfinite(g_walk).all()
  assert not torch.allclose(g_walk[:, :12], g_stand[:, :12])


def test_morphmimic_stage2_env_cfgs_build_and_constraints() -> None:
  cfg1 = g1_basket_morphmimic_copilot_v1_env_cfg(play=False)
  cfg2 = g1_basket_morphmimic_place_copilot_v1_env_cfg(play=False)
  for cfg in (cfg1, cfg2):
    assert cfg.scene.env_spacing == 0.0
    assert cfg.sim.mujoco.iterations == 20
    assert "body_residual" in cfg.actions
    assert "actor" in cfg.observations
    assert "critic" in cfg.observations

  cfg_e2e = g1_basket_morphmimic_e2e_copilot_v1_env_cfg()
  assert cfg_e2e.scene.env_spacing == 0.0
  assert cfg_e2e.sim.mujoco.iterations == 20
  assert "body_residual" in cfg_e2e.actions
  assert "skill1_actor" in cfg_e2e.observations
  assert "skill2_actor" in cfg_e2e.observations
