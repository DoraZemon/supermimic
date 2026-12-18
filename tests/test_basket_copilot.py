"""CPU unit and integration tests for Stage 2 SuperMimic-Basket-Copilot-V1."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mjlab.tasks  # noqa: F401
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from tensordict import TensorDict

import supermimic.tasks  # noqa: F401
from supermimic.models import MultiEncoderAE
from supermimic.tasks.basket.copilot import (
  AutoGraspLatchCfg,
  AutoGraspLatchController,
  FrozenStage1TeleopBase,
  ResidualTeleopBodyAction,
  SyntheticHumanCfg,
  SyntheticHumanTeleopOperator,
)
from supermimic.tasks.basket.copilot_env_cfg import g1_basket_copilot_v1_env_cfg


@dataclass
class _StubTaskSpec:
  name: str
  goal_dim: int


def _save_fake_stage1_checkpoint(
  ckpt_dir: Path,
  *,
  obs_dim: int,
  history_length: int,
  actor_obs_mode: str,
  latent_dim: int = 16,
  hidden_dims: tuple[int, ...] = (64, 32),
) -> MultiEncoderAE:
  """Create and save a real MultiEncoderAE with motion + teleop encoders."""
  torch.manual_seed(123)
  task_specs = [_StubTaskSpec("motion", 640), _StubTaskSpec("teleop", 21)]
  ae = MultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=29,
    task_specs=task_specs,  # type: ignore[arg-type]
    slot_mix={"motion": 0.0, "teleop": 1.0},
    latent_dim=latent_dim,
    hidden_dims=hidden_dims,
    latent_bc_weight=0.0,
    history_length=history_length,
  )
  # Populate non-trivial normalizer stats
  ae.obs_normalizer._mean.copy_(torch.randn(obs_dim) * 0.1)
  ae.obs_normalizer._std.copy_(torch.rand(obs_dim) + 0.5)
  ae.goal_normalizers["teleop"]._mean.copy_(torch.randn(21) * 0.1)
  ae.goal_normalizers["teleop"]._std.copy_(torch.rand(21) + 0.5)
  ae.eval()

  ckpt_dir.mkdir(parents=True, exist_ok=True)
  torch.save(ae.state_dict(), ckpt_dir / "actor.pt")
  (ckpt_dir / "runner_cfg.json").write_text(
    json.dumps(
      {
        "actor_obs": actor_obs_mode,
        "history_length": history_length,
        "latent_dim": latent_dim,
        "actor_hidden_dims": list(hidden_dims),
      }
    )
  )
  return ae


@pytest.mark.parametrize(
  ("obs_dim", "history_length", "actor_obs_mode"),
  [
    (93, 4, "proprio"),
    (68, 1, "rep_state"),
  ],
)
def test_frozen_stage1_base_matches_multi_encoder_ae(
  tmp_path: Path, obs_dim: int, history_length: int, actor_obs_mode: str
) -> None:
  ae = _save_fake_stage1_checkpoint(
    tmp_path,
    obs_dim=obs_dim,
    history_length=history_length,
    actor_obs_mode=actor_obs_mode,
  )
  base = FrozenStage1TeleopBase.from_checkpoint_dir(tmp_path, device="cpu")

  assert base.obs_dim == obs_dim
  assert base.goal_dim == 21
  assert base.action_dim == 29
  assert base.history_length == history_length
  assert base.actor_obs_mode == actor_obs_mode
  assert not base.training
  assert all(not p.requires_grad for p in base.parameters())

  B = 5
  hist = torch.randn(B, history_length, obs_dim)
  teleop_goal = torch.randn(B, 21)
  obs_td = TensorDict(
    {
      "history": hist,
      "goal_motion": torch.zeros(B, 640),
      "goal_teleop": teleop_goal,
    },
    batch_size=[B],
  )
  with torch.no_grad():
    expected = ae(obs_td)
    actual = base(hist, teleop_goal)

  assert torch.allclose(actual, expected, atol=1e-6)


def test_synthetic_human_operator_phases_and_noise() -> None:
  op_clean = SyntheticHumanTeleopOperator(
    cfg=SyntheticHumanCfg(noise_scale=0.0),
    num_envs=2,
    step_dt=0.02,
    device="cpu",
  )
  op_clean.reset()

  # Start far behind Table A (walk-in phase): expect positive forward vx_b & raised wrist
  pelvis_far = torch.tensor([[0.50, 0.85, 0.78], [0.50, 0.85, 0.78]])
  pelvis_quat = torch.tensor([[0.7071, 0.0, 0.0, -0.7071]] * 2)
  handle_pos = torch.tensor([[0.325, -0.16, 1.03], [0.325, -0.16, 1.03]])
  basket_quat = torch.tensor([[0.7071, 0.0, 0.0, 0.7071]] * 2)
  not_latched = torch.zeros(2, dtype=torch.bool)

  # Start far behind Table A (walk-in phase): smooth ramp-in from 0 velocity,
  # ramping up to positive forward vx_b & raised wrist over ~0.8 s.
  g_t0 = op_clean.step(pelvis_far, pelvis_quat, handle_pos, basket_quat, not_latched)
  assert g_t0.shape == (2, 21)
  assert torch.isfinite(g_t0).all()
  assert torch.allclose(g_t0[:, :3], torch.zeros(2, 3))
  for _ in range(40):
    g_walk = op_clean.step(pelvis_far, pelvis_quat, handle_pos, basket_quat, not_latched)
  assert (g_walk[:, 0] > 0.1).all()  # forward walk-in vx_b > 0
  assert (g_walk[:, 14] > 0.25).all()  # raised right wrist z during walk-in

  # Arrive at stand-off pose: vel_b smoothly decays to 0 and pregrasp -> descend begins
  pelvis_near = torch.tensor([[0.505, 0.32, 0.78], [0.505, 0.32, 0.78]])
  for _ in range(35):
    g_pre = op_clean.step(pelvis_near, pelvis_quat, handle_pos, basket_quat, not_latched)
  assert (g_pre[:, :3].abs() < 0.01).all()

  # Advance through descend (1.4 s = 70 steps)
  for _ in range(70):
    g_desc = op_clean.step(
      pelvis_near, pelvis_quat, handle_pos, basket_quat, not_latched
    )
  # Right wrist z in pelvis frame (index 14) should be lower after descending
  assert (g_desc[:, 14] < g_pre[:, 14] - 0.05).all()

  # Trigger lift via grasp_latched=True and advance 1.0 s
  latched = torch.ones(2, dtype=torch.bool)
  for _ in range(50):
    g_lift = op_clean.step(pelvis_near, pelvis_quat, handle_pos, basket_quat, latched)
  assert (g_lift[:, 14] > g_desc[:, 14] + 0.05).all()

  # Noisy operator produces non-zero diversity across envs once blended into stand-off
  torch.manual_seed(7)
  op_noisy = SyntheticHumanTeleopOperator(
    cfg=SyntheticHumanCfg(noise_scale=1.0),
    num_envs=8,
    step_dt=0.02,
    device="cpu",
  )
  op_noisy.reset()
  for _ in range(35):
    g_noisy = op_noisy.step(
      pelvis_near[:1].expand(8, -1),
      pelvis_quat[:1].expand(8, -1),
      handle_pos[:1].expand(8, -1),
      basket_quat[:1].expand(8, -1),
      torch.zeros(8, dtype=torch.bool),
    )
  assert g_noisy[:, 12:15].std(dim=0).sum() > 1e-3


class _DummyRobot:
  def __init__(self) -> None:
    self.last_targets: dict[tuple[int, ...], torch.Tensor] = {}

  def find_joints_by_actuator_names(self, patterns):
    if any("left_hand" in p for p in patterns):
      return [10, 11], ["left_hand_0_joint", "left_hand_1_joint"]
    names = list(patterns)
    return list(range(len(names))), names

  def set_joint_position_target(self, targets: torch.Tensor, joint_ids: torch.Tensor):
    self.last_targets[tuple(joint_ids.tolist())] = targets.clone()


def test_auto_grasp_latch_controller_alignment_and_hysteresis() -> None:
  robot = _DummyRobot()
  ctrl = AutoGraspLatchController(
    cfg=AutoGraspLatchCfg(
      close_dist=0.045, min_alignment=0.85, release_dist=0.10, ramp_time_s=0.10
    ),
    robot=robot,  # type: ignore[arg-type]
    num_envs=3,
    step_dt=0.02,
    device="cpu",
  )
  ctrl.reset()

  # Basket +Y in world is (0, 1, 0) for identity quat
  basket_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3)
  handle_pos = torch.zeros(3, 3)

  # Env 0: close (0.02 m) & aligned (palm +Z == world +Y -> rotate +90 deg around X?
  # Actually rot_x(-90 deg) maps local +Z to +Y: quat = [cos(-pi/4), sin(-pi/4), 0, 0])
  aligned_q = torch.tensor([0.7071068, -0.7071068, 0.0, 0.0])
  misaligned_q = torch.tensor([1.0, 0.0, 0.0, 0.0])  # palm +Z == world +Z (dot=0)

  palm_pos = torch.tensor(
    [
      [0.02, 0.0, 0.0],  # env 0: close & aligned -> SHOULD trigger
      [0.02, 0.0, 0.0],  # env 1: close & misaligned -> should NOT trigger
      [0.08, 0.0, 0.0],  # env 2: far & aligned -> should NOT trigger
    ]
  )
  palm_quat = torch.stack([aligned_q, misaligned_q, aligned_q], dim=0)

  ctrl.update_and_apply(palm_pos, palm_quat, handle_pos, basket_quat)
  assert ctrl.latched.tolist() == [True, False, False]
  assert pytest.approx(float(ctrl.gripper_cmd[0, 0]), abs=1e-5) == 0.2
  assert float(ctrl.gripper_cmd[1, 0]) == 0.0
  assert float(ctrl.gripper_cmd[2, 0]) == 0.0

  # Step 4 more times -> ramps smoothly to 1.0
  for _ in range(4):
    ctrl.update_and_apply(palm_pos, palm_quat, handle_pos, basket_quat)
  assert pytest.approx(float(ctrl.gripper_cmd[0, 0]), abs=1e-5) == 1.0

  # Hysteresis: pull env 0 to 0.07 m (< 0.10 m release) -> must STAY latched
  palm_pos[0, 0] = 0.07
  ctrl.update_and_apply(palm_pos, palm_quat, handle_pos, basket_quat)
  assert ctrl.latched[0].item() is True

  # Pull env 0 to 0.12 m (> 0.10 m release) -> must UNLATCH and start opening
  palm_pos[0, 0] = 0.12
  ctrl.update_and_apply(palm_pos, palm_quat, handle_pos, basket_quat)
  assert ctrl.latched[0].item() is False
  assert float(ctrl.gripper_cmd[0, 0]) < 1.0

  # Through-arch verification:
  # env 0: BOTH index & middle inside arch (+X), thumb opposing (-X) -> SHOULD latch
  # env 1: middle finger outside arch (y = -0.09 m > 0.065 m) -> must NOT latch
  # env 2: fingers straddle handle bar (idx_x > 0, mid_x < 0) -> must NOT latch
  ctrl.reset()
  palm_pos_ta = torch.tensor([[0.01, 0.0, 0.0]] * 3)
  palm_quat_ta = torch.stack([aligned_q, aligned_q, aligned_q], dim=0)
  idx_pos = torch.tensor(
    [[0.05, 0.028, -0.01], [0.05, 0.028, -0.01], [0.05, 0.028, -0.01]]
  )
  mid_pos = torch.tensor(
    [[0.05, -0.028, -0.01], [0.05, -0.090, -0.01], [-0.05, -0.028, -0.01]]
  )
  thb_pos = torch.tensor(
    [[-0.04, 0.0, 0.01], [-0.04, 0.0, 0.01], [-0.04, 0.0, 0.01]]
  )
  ctrl.update_and_apply(
    palm_pos_ta, palm_quat_ta, handle_pos, basket_quat, idx_pos, mid_pos, thb_pos
  )
  assert ctrl.through_arch.tolist() == [True, False, False]
  assert ctrl.latched.tolist() == [True, False, False]


def test_copilot_env_cpu_smoke_and_ablation(tmp_path: Path) -> None:
  # Registry check
  reg_env_cfg = load_env_cfg("SuperMimic-Basket-Copilot-V1", play=True)
  reg_rl_cfg = load_rl_cfg("SuperMimic-Basket-Copilot-V1")
  assert reg_env_cfg.scene.env_spacing == 0.0
  assert reg_env_cfg.sim.mujoco.iterations == 20
  assert reg_rl_cfg.experiment_name == "g1_basket_copilot_v1"

  # Save a fake Stage 1 proprio checkpoint and run full CPU env
  _save_fake_stage1_checkpoint(
    tmp_path, obs_dim=93, history_length=4, actor_obs_mode="proprio"
  )
  env_cfg = g1_basket_copilot_v1_env_cfg(
    play=False,
    stage1_checkpoint_dir=str(tmp_path),
    copilot_enabled=True,
    human_noise_scale=1.0,
  )
  env_cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu")
  vec_env = RslRlVecEnvWrapper(env)

  try:
    term = env.action_manager.get_term("body_residual")
    assert isinstance(term, ResidualTeleopBodyAction)
    assert term._grasp.step_dt == env.physics_dt
    # Verify asymmetric alpha: 12 leg joints = 0.10, 17 upper+waist joints = 0.35
    assert int((term.alpha == 0.10).sum().item()) == 12
    assert int((term.alpha == 0.35).sum().item()) == 17

    obs, _ = vec_env.reset()
    assert obs["actor"].shape[0] == 2
    assert torch.isfinite(obs["actor"]).all()

    # Step with large raw residual actions during walk-in (far from handle > 0.45 m):
    # spatial activation gate must strictly mute residual to 0.
    large_act = torch.full((2, 29), 10.0)
    for _ in range(3):
      obs, rew, dones, _extras = vec_env.step(large_act)
      assert torch.isfinite(obs["actor"]).all()
      assert torch.isfinite(rew).all()
      assert torch.allclose(term.activation_gate, torch.zeros_like(term.activation_gate))
      assert torch.allclose(term.residual_action, torch.zeros_like(term.residual_action))

    # Inside activation window: gate ramps to 1 and residual stays bounded by alpha
    term.cfg.gate_dist_on = 2.0
    term.cfg.gate_dist_off = 2.5
    for _ in range(2):
      obs, rew, dones, _extras = vec_env.step(large_act)
      assert torch.allclose(term.activation_gate, torch.ones_like(term.activation_gate))
      assert (term.residual_action.abs() <= term.alpha.unsqueeze(0) + 1e-6).all()
      assert float(torch.norm(term.residual_action).item()) > 0.5

    # Base-Only ablation: copilot_enabled=False forces exact zero residual
    term.cfg.copilot_enabled = False
    vec_env.step(large_act)
    assert torch.allclose(term.residual_action, torch.zeros_like(term.residual_action))
    assert float(torch.norm(term.residual_action).item()) == 0.0
  finally:
    vec_env.close()
