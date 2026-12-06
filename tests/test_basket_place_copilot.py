"""CPU unit and integration tests for Stage 2 Skill 2 (Carry & Table B Place)."""

from __future__ import annotations

import mjlab.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

import supermimic.tasks  # noqa: F401
from supermimic.tasks.basket.mdp import TABLE_B_CENTER_XY, TABLE_B_TOP_Z
from supermimic.tasks.basket.place_copilot import (
  AutoReleaseLatchCfg,
  AutoReleaseLatchController,
  ResidualTeleopPlaceBodyAction,
  SyntheticPlaceHumanCfg,
  SyntheticPlaceHumanOperator,
)
from supermimic.tasks.basket.place_copilot_env_cfg import (
  g1_basket_place_copilot_v1_env_cfg,
)


class _DummyRobot:
  def __init__(self, device: torch.device) -> None:
    self.device = device
    self.last_rh_targets: torch.Tensor | None = None

  def find_joints_by_actuator_names(self, names: list[str] | tuple[str, ...]):
    if any("left_hand" in n for n in names):
      return [10, 11], ["left_hand_0", "left_hand_1"]
    return list(range(len(names))), list(names)

  def set_joint_position_target(
    self, targets: torch.Tensor, joint_ids: torch.Tensor
  ) -> None:
    if int(joint_ids[0].item()) == 0:
      self.last_rh_targets = targets.clone()


def test_auto_release_dwell_and_retreat_direction() -> None:
  device = torch.device("cpu")
  robot = _DummyRobot(device)
  ctrl = AutoReleaseLatchController(
    cfg=AutoReleaseLatchCfg(release_dwell_s=0.10, ramp_time_s=0.04),
    robot=robot,  # type: ignore[arg-type]
    num_envs=2,
    step_dt=0.02,
    device=device,
  )
  ctrl.reset()
  assert ctrl.latched.all()
  assert not ctrl.released.any()

  # Env 0: stable upright basket centered on Table B; Env 1: still airborne
  basket_pos = torch.tensor(
    [
      [TABLE_B_CENTER_XY[0], TABLE_B_CENTER_XY[1], TABLE_B_TOP_Z + 0.005],
      [TABLE_B_CENTER_XY[0], TABLE_B_CENTER_XY[1], TABLE_B_TOP_Z + 0.15],
    ]
  )
  basket_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
  zero_vel = torch.zeros(2, 3)
  palm_pos = basket_pos.clone()
  palm_pos[:, 2] += 0.294
  # Index passed through arch to -X side, thumb on +X side -> withdraw along +X
  index_pos = palm_pos + torch.tensor([[-0.03, 0.0, -0.01], [-0.03, 0.0, -0.01]])
  thumb_pos = palm_pos + torch.tensor([[+0.03, 0.0, 0.0], [+0.03, 0.0, 0.0]])
  pelvis_pos = palm_pos + torch.tensor([[0.18, 0.52, -0.10], [0.18, 0.52, -0.10]])

  # Dwell 5 steps (0.10 s) -> env 0 releases, env 1 stays latched
  for _ in range(5):
    ctrl.update_and_apply(
      basket_pos_w=basket_pos,
      basket_quat_w=basket_quat,
      basket_lin_vel_w=zero_vel,
      basket_ang_vel_w=zero_vel,
      palm_pos_w=palm_pos,
      index_pos_w=index_pos,
      thumb_pos_w=thumb_pos,
      pelvis_pos_w=pelvis_pos,
    )

  assert bool(ctrl.released[0].item())
  assert not bool(ctrl.latched[0].item())
  assert not bool(ctrl.released[1].item())
  assert bool(ctrl.latched[1].item())

  # Retreat direction for env 0 must point horizontally along +X (perpendicular to Y bar)
  retreat_dir_0 = ctrl.retreat_dir_w[0]
  assert torch.allclose(retreat_dir_0, torch.tensor([1.0, 0.0, 0.0]), atol=1e-4)

  # After 2 more steps, gripper_cmd[0] ramps cleanly down to 0.0
  for _ in range(3):
    ctrl.update_and_apply(
      basket_pos_w=basket_pos,
      basket_quat_w=basket_quat,
      basket_lin_vel_w=zero_vel,
      basket_ang_vel_w=zero_vel,
      palm_pos_w=palm_pos,
      index_pos_w=index_pos,
      thumb_pos_w=thumb_pos,
      pelvis_pos_w=pelvis_pos,
    )
  assert float(ctrl.gripper_cmd[0].item()) == 0.0
  assert float(ctrl.gripper_cmd[1].item()) == 1.0


def test_synthetic_place_human_two_step_retreat() -> None:
  cfg = SyntheticPlaceHumanCfg(
    noise_scale=0.0,
    retreat_drop_z=0.020,
    retreat_drop_s=0.30,
    retreat_horiz_dist=0.14,
    retreat_withdraw_s=0.60,
  )
  op = SyntheticPlaceHumanOperator(cfg=cfg, num_envs=1, step_dt=0.02, device="cpu")
  op.reset()

  # Facing -Y at stand-off in front of Table B
  pelvis_pos = torch.tensor([[1.68, 0.28, 0.785]])
  pelvis_quat = torch.tensor([[0.7071068, 0.0, 0.0, -0.7071068]])
  basket_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
  release_palm = torch.tensor([[1.50, -0.24, TABLE_B_TOP_Z + 0.294]])
  retreat_dir = torch.tensor([[0.0, 1.0, 0.0]])  # horizontal toward pelvis

  # Sub-step 1 (t = 0.30 s): vertical drop only (r_pos_b z decreases, no lift)
  g_t0 = op.step(
    pelvis_pos_w=pelvis_pos,
    pelvis_quat_w=pelvis_quat,
    basket_quat_w=basket_quat,
    released=torch.tensor([True]),
    release_palm_pos_w=release_palm,
    retreat_dir_w=retreat_dir,
    time_since_release=torch.tensor([0.0]),
  ).clone()
  g_drop = op.step(
    pelvis_pos_w=pelvis_pos,
    pelvis_quat_w=pelvis_quat,
    basket_quat_w=basket_quat,
    released=torch.tensor([True]),
    release_palm_pos_w=release_palm,
    retreat_dir_w=retreat_dir,
    time_since_release=torch.tensor([0.30]),
  ).clone()
  g_withdraw = op.step(
    pelvis_pos_w=pelvis_pos,
    pelvis_quat_w=pelvis_quat,
    basket_quat_w=basket_quat,
    released=torch.tensor([True]),
    release_palm_pos_w=release_palm,
    retreat_dir_w=retreat_dir,
    time_since_release=torch.tensor([0.90]),
  ).clone()

  # In goal layout [vx, vy, wz, l_pos(3), l_rot6d(6), r_pos(3), r_rot6d(6)],
  # r_pos_b is indices [12:15].
  r_pos_t0 = g_t0[0, 12:15]
  r_pos_drop = g_drop[0, 12:15]
  r_pos_withdraw = g_withdraw[0, 12:15]

  # Vertical drop lowers z by ~2 cm without changing forward x
  assert float(r_pos_drop[2] - r_pos_t0[2]) < -0.015
  assert abs(float(r_pos_drop[0] - r_pos_t0[0])) < 1e-4
  # Horizontal withdrawal pulls back toward pelvis (negative x in pelvis frame)
  assert float(r_pos_withdraw[0] - r_pos_drop[0]) < -0.05


def test_place_copilot_env_reset_basket_in_hand_and_step_cpu() -> None:
  # Verify registry registration
  reg_env_cfg = load_env_cfg("SuperMimic-Basket-Place-Copilot-V1")
  reg_rl_cfg = load_rl_cfg("SuperMimic-Basket-Place-Copilot-V1")
  assert reg_env_cfg is not None
  assert reg_rl_cfg.experiment_name == "g1_basket_place_copilot_v1"

  # Check three-tier reward decomposition keys are all present
  for key in (
    "upright_torso",
    "minimal_intervention",
    "residual_rate_l2",
    "table_contact",
    "basket_upright_carry",
    "grasp_continuity",
    "place_xy_coarse",
    "place_xy_fine",
    "place_z_approach",
    "place_soft_touchdown",
    "steady_stance",
    "auto_release_placed",
    "post_release_retreat",
  ):
    assert key in reg_env_cfg.rewards

  cfg = g1_basket_place_copilot_v1_env_cfg(
    play=False,
    stage1_checkpoint_dir=None,
    copilot_enabled=True,
    human_noise_scale=1.0,
  )
  cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  vec_env = RslRlVecEnvWrapper(env, clip_actions=reg_rl_cfg.clip_actions)

  obs, _ = vec_env.reset()
  action_term = env.action_manager.get_term("body_residual")
  assert isinstance(action_term, ResidualTeleopPlaceBodyAction)

  # Right after reset, basket handle must be seated inside right_palm_grasp,
  # strictly perpendicular to the forearm/fingers, with index & middle underneath
  # the bar opposite the thumb.
  from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

  robot = env.scene["robot"]
  basket = env.scene["basket"]
  palm_id = robot.site_names.index("right_palm_grasp")
  handle_id = basket.site_names.index("basket_handle_center")
  palm_pos = robot.data.site_pos_w[:, palm_id]
  palm_quat = robot.data.site_quat_w[:, palm_id]
  handle_pos = basket.data.site_pos_w[:, handle_id]
  basket_quat = basket.data.root_link_quat_w
  init_dist = torch.norm(handle_pos - palm_pos, dim=-1)
  assert (init_dist < 0.015).all(), f"Basket handle not seated in palm: {init_dist}"
  assert action_term.grasp_latched.all()

  x_local = torch.tensor([[1.0, 0.0, 0.0]]).expand(2, -1)
  y_local = torch.tensor([[0.0, 1.0, 0.0]]).expand(2, -1)
  z_local = torch.tensor([[0.0, 0.0, 1.0]]).expand(2, -1)
  palm_x_w = quat_apply(palm_quat, x_local)
  palm_z_w = quat_apply(palm_quat, z_local)
  bar_y_w = quat_apply(basket_quat, y_local)
  # Handle bar perpendicular to fingers & aligned with palm grip axis
  assert (torch.abs(torch.sum(palm_x_w * bar_y_w, dim=-1)) < 0.15).all()
  assert (torch.abs(torch.sum(palm_z_w * bar_y_w, dim=-1)) > 0.90).all()

  # Both index & middle fingers below handle bar on opposite X side from thumb
  idx_pos = robot.data.body_link_pos_w[:, robot.body_names.index("right_hand_index_1_link")]
  mid_pos = robot.data.body_link_pos_w[:, robot.body_names.index("right_hand_middle_1_link")]
  thb_pos = robot.data.body_link_pos_w[:, robot.body_names.index("right_hand_thumb_2_link")]
  idx_rel = quat_apply_inverse(basket_quat, idx_pos - handle_pos)
  mid_rel = quat_apply_inverse(basket_quat, mid_pos - handle_pos)
  thb_rel = quat_apply_inverse(basket_quat, thb_pos - handle_pos)
  assert (idx_rel[:, 2] < 0.0).all() and (mid_rel[:, 2] < 0.0).all()
  assert ((idx_rel[:, 0] * mid_rel[:, 0]) > 0.0).all()
  assert ((thb_rel[:, 0] * idx_rel[:, 0]) < 0.0).all()

  # Step 10 steps with zero residual (dummy base); check direct-contact gate on step 1
  # and verify finite obs/rewards across stepping & any auto-resets.
  zeros = torch.zeros(2, 29)
  obs, rew, dones, _extras = vec_env.step(zeros)
  assert torch.isfinite(obs["actor"]).all()
  assert torch.isfinite(rew).all()
  assert (action_term.activation_gate == 1.0).all()

  for _ in range(9):
    obs, rew, dones, _extras = vec_env.step(zeros)
    assert torch.isfinite(obs["actor"]).all()
    assert torch.isfinite(rew).all()

  vec_env.close()
