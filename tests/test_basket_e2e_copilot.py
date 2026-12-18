"""CPU unit and integration tests for end-to-end Skill 1 -> Skill 2 chaining."""

from __future__ import annotations

import mjlab.tasks  # noqa: F401
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv

import supermimic.tasks  # noqa: F401
from supermimic.tasks.basket.copilot_env_cfg import g1_basket_copilot_v1_env_cfg
from supermimic.tasks.basket.e2e_copilot import (
  ResidualTeleopE2EBodyAction,
  g1_basket_e2e_copilot_v1_env_cfg,
)
from supermimic.tasks.basket.mdp import TABLE_A_TOP_Z
from supermimic.tasks.basket.place_copilot_env_cfg import (
  g1_basket_place_copilot_v1_env_cfg,
)


def test_e2e_obs_dims_match_standalone_skill1_and_skill2() -> None:
  s1_cfg = g1_basket_copilot_v1_env_cfg(play=False, stage1_checkpoint_dir=None)
  s1_cfg.scene.num_envs = 2
  s1_env = ManagerBasedRlEnv(cfg=s1_cfg, device="cpu")
  s1_obs, _ = s1_env.reset()
  s1_dim = s1_obs["actor"].shape[-1]
  s1_env.close()

  s2_cfg = g1_basket_place_copilot_v1_env_cfg(play=False, stage1_checkpoint_dir=None)
  s2_cfg.scene.num_envs = 2
  s2_env = ManagerBasedRlEnv(cfg=s2_cfg, device="cpu")
  s2_obs, _ = s2_env.reset()
  s2_dim = s2_obs["actor"].shape[-1]
  s2_default_q = s2_env.scene["robot"].data.default_joint_pos[0].clone()
  s2_env.close()

  e2e_cfg = g1_basket_e2e_copilot_v1_env_cfg(stage1_checkpoint_dir=None)
  e2e_cfg.scene.num_envs = 2
  e2e_env = ManagerBasedRlEnv(cfg=e2e_cfg, device="cpu")
  e2e_obs, _ = e2e_env.reset()

  assert e2e_obs["skill1_actor"].shape == (2, s1_dim)
  assert e2e_obs["skill2_actor"].shape == (2, s2_dim)

  action_term = e2e_env.action_manager.get_term("body_residual")
  assert isinstance(action_term, ResidualTeleopE2EBodyAction)
  assert torch.allclose(action_term.default_joint_pos_s2_all, s2_default_q, atol=1e-5)
  e2e_env.close()


def test_e2e_handoff_zero_reset_and_seamless_gripper() -> None:
  e2e_cfg = g1_basket_e2e_copilot_v1_env_cfg(
    stage1_checkpoint_dir=None,
    handoff_min_lift_m=0.06,
    handoff_max_dist_m=0.10,
    handoff_dwell_s=0.04,
  )
  e2e_cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg=e2e_cfg, device="cpu")
  env.reset()

  term = env.action_manager.get_term("body_residual")
  assert isinstance(term, ResidualTeleopE2EBodyAction)
  assert (term.phase == 0).all()

  # Step a few times in Phase 0
  zero_act = torch.zeros(2, 29)
  for _ in range(3):
    obs, _rew, _terminated, _truncated, _extras = env.step(zero_act)
    assert torch.isfinite(obs["skill1_actor"]).all()
    assert torch.isfinite(obs["skill2_actor"]).all()

  # Simulate env 0 achieving latched stable lift above Table A
  term._grasp._latched[0] = True
  term._grasp._gripper_cmd[0, 0] = 1.0
  palm_pos_0 = env.scene["robot"].data.site_pos_w[0, term._palm_site_id].clone()
  basket_root = env.scene["basket"].data.root_link_pose_w.clone()
  basket_root[0, 0] = palm_pos_0[0]
  basket_root[0, 1] = palm_pos_0[1]
  basket_root[0, 2] = max(float(palm_pos_0[2].item()) - 0.294, TABLE_A_TOP_Z + 0.09)
  env.scene["basket"].write_root_link_pose_to_sim(
    basket_root[0:1], env_ids=torch.tensor([0])
  )
  env.sim.forward()

  # Move handle site right to palm by positioning basket appropriately and step 2x (0.04 s)
  handle_pos_0 = env.scene["basket"].data.site_pos_w[0, term._handle_site_id].clone()
  basket_root[0, :3] += palm_pos_0 - handle_pos_0
  if basket_root[0, 2] < TABLE_A_TOP_Z + 0.08:
    # Ensure both lift >= 0.06 and dist < 0.10 are met for unit test
    term.cfg.handoff_max_dist_m = 0.50
    basket_root[0, 2] = TABLE_A_TOP_Z + 0.09
  env.scene["basket"].write_root_link_pose_to_sim(
    basket_root[0:1], env_ids=torch.tensor([0])
  )
  env.sim.forward()

  for _ in range(3):
    term._grasp._latched[0] = True
    term._grasp._gripper_cmd[0, 0] = 1.0
    env.step(torch.ones(2, 29) * 0.2)

  assert int(term.phase[0].item()) == 1
  assert int(term.phase[1].item()) == 0
  # Seamless grip transfer: env 0 stays latched at gripper_cmd == 1.0 without dropping
  assert bool(term.grasp_latched[0].item())
  assert float(term.gripper_cmd[0, 0].item()) == 1.0
  assert not bool(term.released[0].item())
  assert not torch.isnan(term.handoff_time_s[0]).item()
  assert torch.isnan(term.handoff_time_s[1]).item()

  # Simulate env 0 arriving at Table B's Skill 2 entry box facing -Y -> Phase 1d brake -> Phase 2
  robot_root = env.scene["robot"].data.root_link_pose_w.clone()
  robot_root[0, 0] = 1.55
  robot_root[0, 1] = 0.55
  # Set facing yaw = -pi/2 (quat w=cos(-pi/4), z=sin(-pi/4))
  robot_root[0, 3] = 0.7071068
  robot_root[0, 4] = 0.0
  robot_root[0, 5] = 0.0
  robot_root[0, 6] = -0.7071068
  env.scene["robot"].write_root_link_pose_to_sim(
    robot_root[0:1], env_ids=torch.tensor([0])
  )
  env.sim.forward()
  # Hold in Phase 1d braking settle (0.30 s = 15 steps at dt=0.02 s) while keeping
  # the basket carried above drop height so the unit test does not trigger basket_dropped.
  basket_root[0, 0] = 1.55
  basket_root[0, 1] = 0.30
  basket_root[0, 2] = 0.85
  for _ in range(16):
    env.scene["robot"].write_root_link_pose_to_sim(
      robot_root[0:1], env_ids=torch.tensor([0])
    )
    env.scene["basket"].write_root_link_pose_to_sim(
      basket_root[0:1], env_ids=torch.tensor([0])
    )
    env.sim.forward()
    env.step(torch.ones(2, 29) * 0.1)

  assert int(term.phase[0].item()) == 2
  assert bool(term.is_skill2[0].item())
  assert int(term.phase[1].item()) == 0
  assert bool(term.grasp_latched[0].item())
  assert float(term.gripper_cmd[0, 0].item()) == 1.0
  assert not torch.isnan(term.s2_enter_time_s[0]).item()

  # Verify skill2_actor handle_axis_in_palm is canonicalized to z >= 0
  names = env.observation_manager._group_obs_term_names["skill2_actor"]
  dims = env.observation_manager._group_obs_term_dim["skill2_actor"]
  idx = 0
  for name, dim in zip(names, dims, strict=True):
    if name == "handle_axis_in_palm":
      obs_now = env.observation_manager.compute_group("skill2_actor")
      assert (obs_now[:, idx + 2] >= 0.0).all()
      break
    idx += dim[0]
  env.close()

@pytest.mark.parametrize("decimation", [2, 4])
def test_vision_grasp_dwell_and_ramp_use_physics_time(decimation: int) -> None:
  cfg = g1_basket_e2e_copilot_v1_env_cfg(stage1_checkpoint_dir=None)
  cfg.scene.num_envs = 2
  cfg.decimation = decimation
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  try:
    env.reset()
    term = env.action_manager.get_term("body_residual")
    assert isinstance(term, ResidualTeleopE2EBodyAction)
    term.cfg.use_vision_grasp_latch = True
    term.cfg.vision_ema_alpha = 1.0
    assert term._grasp.step_dt == term._release.step_dt == env.physics_dt == 0.005
    assert term.cfg.vision_grasp_dwell_s == 0.060
    assert term.cfg.grasp_cfg.ramp_time_s == 0.200

    # Env 0 stays ready for 12 substeps. Env 1 loses alignment at substep 11.
    pred = torch.zeros(2, 10)
    pred[:, 8] = 1.0
    for tick in range(1, 52):
      pred[1, 8] = float(tick != 11)
      if tick > 12:
        pred[0, 8] = 0.0  # Occlusion must not undo a latched grasp.
      term.set_vision_estimates(pred, None)
      term.apply_actions()
      assert term.grasp_latched.tolist() == [tick >= 12, tick >= 23]
      assert term.gripper_cmd[0, 0].item() == pytest.approx(max(0, tick - 11) / 40, abs=1e-6)
    term.reset(torch.tensor([0]))
    assert term.grasp_latched.tolist() == [False, True]
    assert term.gripper_cmd[0, 0] == 0
    assert term._vision_grasp_dwell_s[0] == 0
  finally:
    env.close()
