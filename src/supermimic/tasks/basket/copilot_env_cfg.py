"""Environment configuration for Stage 2: SuperMimic-Basket-Copilot-V1."""

from __future__ import annotations

import mjlab.envs.mdp as mdp
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from . import copilot as copilot_mdp
from . import mdp as basket_mdp
from .assets import (
  get_basket_cfg,
  get_g1_dex3_robot_cfg,
  get_table_a_cfg,
  get_table_b_cfg,
)


def build_shared_humanoid_copilot_rewards(
  *,
  palm_cfg: SceneEntityCfg | None = None,
  target_cfg: SceneEntityCfg | None = None,
  action_name: str = "body_residual",
  obstacle_sensor_name: str | None = "robot_table_a_contact",
  target_root_height: float = 0.78,
  near_dist: float = 0.18,
  far_dist: float = 0.30,
  w_near: float = 0.12,
  w_far: float = 0.25,
) -> dict[str, RewardTermCfg]:
  """Reusable shared humanoid teleoperation Copilot reward terms.

  Following the Residual Copilot reward decomposition, these terms are task-agnostic
  and shared across humanoid teleop Copilot tasks:
    - Humanoid balance & safety: ``upright_torso``, ``root_height``, ``root_vel_penalty``,
      ``joint_pos_limits``, and optional ``obstacle_contact``.
    - Human-authority & smoothness: ``minimal_intervention`` (spatial-gated),
      ``residual_rate_l2`` (effective gated residual smoothness), and ``action_rate_l2``.
  """
  shared: dict[str, RewardTermCfg] = {
    "upright_torso": RewardTermCfg(
      func=basket_mdp.upright_torso_reward,
      weight=1.0,
    ),
    "root_height": RewardTermCfg(
      func=basket_mdp.root_height_reward,
      weight=1.0,
      params={"target_height": target_root_height},
    ),
    "root_vel_penalty": RewardTermCfg(
      func=basket_mdp.root_vel_penalty,
      weight=-0.1,
    ),
    "joint_pos_limits": RewardTermCfg(
      func=mdp.joint_pos_limits,
      weight=-2.0,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    ),
    "action_rate_l2": RewardTermCfg(
      func=mdp.action_rate_l2,
      weight=-0.04,
    ),
    "residual_rate_l2": RewardTermCfg(
      func=copilot_mdp.copilot_residual_rate_penalty,
      weight=-2.0,
      params={"action_name": action_name},
    ),
    "minimal_intervention": RewardTermCfg(
      func=copilot_mdp.spatial_gated_minimal_intervention_penalty,
      weight=-1.0,
      params={
        "robot_cfg": palm_cfg,
        "basket_cfg": target_cfg,
        "sensor_name": obstacle_sensor_name or "",
        "action_name": action_name,
        "near_dist": near_dist,
        "far_dist": far_dist,
        "w_near": w_near,
        "w_far": w_far,
      },
    ),
  }
  if obstacle_sensor_name:
    shared["table_contact"] = RewardTermCfg(
      func=basket_mdp.table_contact_penalty,
      weight=-2.0,
      params={"sensor_name": obstacle_sensor_name},
    )
  return shared


def build_basket_grasp_task_rewards(
  *,
  palm_cfg: SceneEntityCfg,
  handle_cfg: SceneEntityCfg,
  action_name: str = "body_residual",
) -> dict[str, RewardTermCfg]:
  """Task-specific reward terms for fruit basket through-arch grasp and upright lift."""
  return {
    "reach_coarse": RewardTermCfg(
      func=basket_mdp.reach_handle_reward,
      weight=1.5,
      params={"robot_cfg": palm_cfg, "basket_cfg": handle_cfg, "std": 0.25},
    ),
    "reach_fine": RewardTermCfg(
      func=basket_mdp.reach_handle_reward,
      weight=2.0,
      params={"robot_cfg": palm_cfg, "basket_cfg": handle_cfg, "std": 0.06},
    ),
    "align_grip_axis": RewardTermCfg(
      func=basket_mdp.align_grip_axis_reward,
      weight=1.5,
      params={"robot_cfg": palm_cfg, "basket_cfg": handle_cfg, "near_dist": 0.14},
    ),
    "through_arch_grasp": RewardTermCfg(
      func=copilot_mdp.through_arch_grasp_reward,
      weight=2.0,
      params={
        "robot_cfg": palm_cfg,
        "basket_cfg": handle_cfg,
        "action_name": action_name,
        "near_dist": 0.14,
      },
    ),
    "auto_grasp_latch": RewardTermCfg(
      func=copilot_mdp.auto_grasp_bonus_reward,
      weight=1.5,
      params={"action_name": action_name},
    ),
    "lift_basket": RewardTermCfg(
      func=copilot_mdp.upright_lift_basket_reward,
      weight=8.0,
      params={
        "robot_cfg": palm_cfg,
        "basket_cfg": handle_cfg,
        "target_lift": 0.12,
        "upright_std": 0.15,
        "min_upright_factor": 0.20,
      },
    ),
    "lift_hold_bonus": RewardTermCfg(
      func=copilot_mdp.upright_lift_hold_bonus,
      weight=5.0,
      params={
        "robot_cfg": palm_cfg,
        "basket_cfg": handle_cfg,
        "min_lift": 0.08,
        "upright_std": 0.15,
      },
    ),
    "basket_upright": RewardTermCfg(
      func=copilot_mdp.basket_upright_reward,
      weight=2.5,
      params={
        "basket_cfg": handle_cfg,
        "std": 0.12,
        "lift_gate_min": 0.01,
        "lift_gate_full": 0.04,
      },
    ),
    "basket_xy_drift": RewardTermCfg(
      func=copilot_mdp.basket_xy_drift_penalty,
      weight=-3.0,
      params={
        "basket_cfg": handle_cfg,
        "action_name": action_name,
        "free_radius": 0.04,
      },
    ),
    "basket_ang_vel": RewardTermCfg(
      func=copilot_mdp.basket_ang_vel_penalty,
      weight=-0.35,
      params={"basket_cfg": handle_cfg, "max_sq": 25.0},
    ),
    "steady_stance": RewardTermCfg(
      func=copilot_mdp.copilot_steady_stance_reward,
      weight=1.5,
      params={
        "action_name": action_name,
        "root_vel_std": 0.12,
        "leg_vel_std": 0.60,
      },
    ),
  }


def g1_basket_copilot_v1_env_cfg(
  play: bool = False,
  stage1_checkpoint_dir: str | None = None,
  copilot_enabled: bool = True,
  human_noise_scale: float = 1.0,
) -> ManagerBasedRlEnvCfg:
  """Create Stage 2 Residual Copilot environment for G1 + Dex3-1 basket grasp-and-lift.

  Design choices:
    - Parameter 1 (Option A): 3-stage synthetic human teleop operator anchored to the
      randomized basket handle with ±6 cm XY / ±4 cm Z bias, ±0.25 rad orientation bias,
      and ±1.5 cm low-frequency drift.
    - Parameter 2 (Option A): Asymmetric bounded residual ``alpha`` (arms+waist 0.45,
      legs 0.15) + spatial-gated minimal-intervention penalty (w_far=0.25, w_near=0.02).
    - Parameter 3 (Option B): Geometry-aligned + hysteresis-latched automatic Dex3-1
      right-hand grasp trigger (close_dist=0.045 m, min_alignment=0.85, release=0.10 m).
  """
  palm_cfg = SceneEntityCfg("robot", site_names=("right_palm_grasp",))
  handle_cfg = SceneEntityCfg("basket", site_names=("basket_handle_center",))

  actor_terms = {
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity,
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "base_ang_vel": ObservationTermCfg(
      func=mdp.base_ang_vel,
      noise=Unoise(n_min=-0.2, n_max=0.2),
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      noise=Unoise(n_min=-0.01, n_max=0.01),
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel,
      noise=Unoise(n_min=-1.5, n_max=1.5),
    ),
    "handle_pos_in_palm": ObservationTermCfg(
      func=basket_mdp.handle_pos_in_palm,
      params={"robot_cfg": palm_cfg, "basket_cfg": handle_cfg},
      noise=Unoise(n_min=-0.005, n_max=0.005),
    ),
    "handle_pos_in_root": ObservationTermCfg(
      func=basket_mdp.handle_pos_in_root,
      params={"robot_cfg": palm_cfg, "basket_cfg": handle_cfg},
      noise=Unoise(n_min=-0.005, n_max=0.005),
    ),
    "handle_axis_in_palm": ObservationTermCfg(
      func=basket_mdp.handle_axis_in_palm,
      params={"robot_cfg": palm_cfg, "basket_cfg": handle_cfg},
      noise=Unoise(n_min=-0.02, n_max=0.02),
    ),
    "basket_height": ObservationTermCfg(
      func=basket_mdp.basket_height_above_table,
      noise=Unoise(n_min=-0.005, n_max=0.005),
    ),
    "human_teleop_goal": ObservationTermCfg(
      func=copilot_mdp.human_teleop_goal_obs,
      params={"action_name": "body_residual"},
    ),
    "base_action": ObservationTermCfg(
      func=copilot_mdp.base_policy_action_obs,
      params={"action_name": "body_residual"},
    ),
    "gripper_state": ObservationTermCfg(
      func=copilot_mdp.auto_gripper_state_obs,
      params={"action_name": "body_residual"},
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }

  critic_terms = {
    **actor_terms,
    "basket_lin_vel": ObservationTermCfg(
      func=basket_mdp.basket_lin_vel_in_root,
    ),
  }

  observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms, concatenate_terms=True, enable_corruption=not play
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms, concatenate_terms=True, enable_corruption=False
    ),
  }

  actions: dict[str, ActionTermCfg] = {
    "body_residual": copilot_mdp.ResidualTeleopBodyActionCfg(
      entity_name="robot",
      basket_name="basket",
      palm_site_name="right_palm_grasp",
      handle_site_name="basket_handle_center",
      stage1_checkpoint_dir=stage1_checkpoint_dir,
      alpha_upper=0.35,
      alpha_lower=0.10,
      copilot_enabled=copilot_enabled,
      human_cfg=copilot_mdp.SyntheticHumanCfg(noise_scale=human_noise_scale),
      grasp_cfg=copilot_mdp.AutoGraspLatchCfg(),
    ),
  }

  # Walk-in + grasp-and-lift resets matching basket_teleop_rand5:
  # - Robot default pos=(0.35, 0.28, 0.785), yaw=-pi/2 -> offsets place pelvis at
  #   x in [0.40, 0.60], y in [0.73, 0.93] (~0.40-0.60 m walk-in distance behind
  #   Table A stand-off y≈0.33 m), so Stage 1 walks forward while raising the right
  #   hand clear of Table A's rail in free space before reaching the basket.
  # - Basket default pos=(0.325, -0.18, 0.742) -> y offset +0.01..+0.05 brings handle
  #   into Stage 1's trained right_pos_b workspace without clipping Table A's front rail;
  #   yaw ≈ pi/2 ± 0.20 aligns handle bar left-to-right for natural right-hand grasping.
  events = {
    "reset_robot_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "pose_range": {
          "x": (0.05, 0.25),
          "y": (0.45, 0.65),
          "yaw": (-0.20, 0.20),
        },
        "velocity_range": {},
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        "position_range": (-0.03, 0.03),
        "velocity_range": (0.0, 0.0),
      },
    ),
    "reset_basket": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "asset_cfg": SceneEntityCfg("basket"),
        "pose_range": {
          "x": (-0.06, 0.06),
          "y": (0.01, 0.05),
          "yaw": (-0.20, 0.20),
        },
        "velocity_range": {},
      },
    ),
  }

  rewards = {
    **build_shared_humanoid_copilot_rewards(
      palm_cfg=palm_cfg,
      target_cfg=handle_cfg,
      action_name="body_residual",
      obstacle_sensor_name="robot_table_a_contact",
    ),
    **build_basket_grasp_task_rewards(
      palm_cfg=palm_cfg,
      handle_cfg=handle_cfg,
      action_name="body_residual",
    ),
  }

  metrics = {
    "palm_to_handle_dist": MetricsTermCfg(
      func=basket_mdp.palm_to_handle_dist,
      params={"robot_cfg": palm_cfg, "basket_cfg": handle_cfg},
      reduce="mean",
    ),
    "basket_max_lift_height": MetricsTermCfg(
      func=basket_mdp.basket_lift_height,
      reduce="max",
    ),
    "basket_upright_cos": MetricsTermCfg(
      func=copilot_mdp.basket_upright_cos,
      params={"basket_cfg": handle_cfg},
      reduce="mean",
    ),
    "through_arch_grasp_rate": MetricsTermCfg(
      func=copilot_mdp.through_arch_grasp_metric,
      params={"action_name": "body_residual"},
      reduce="mean",
    ),
    "lift_success": MetricsTermCfg(
      func=basket_mdp.lift_success,
      params={
        "robot_cfg": palm_cfg,
        "basket_cfg": handle_cfg,
        "min_lift": 0.08,
        "max_dist": 0.08,
      },
      reduce="max",
    ),
    "table_contact_rate": MetricsTermCfg(
      func=basket_mdp.table_contact_penalty,
      params={"sensor_name": "robot_table_a_contact"},
      reduce="mean",
    ),
    "copilot_residual_norm": MetricsTermCfg(
      func=copilot_mdp.copilot_residual_norm,
      params={"action_name": "body_residual"},
      reduce="mean",
    ),
  }

  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(func=basket_mdp.robot_fell_over),
    "basket_dropped": TerminationTermCfg(func=basket_mdp.basket_dropped),
  }

  robot_table_a_contact_cfg = ContactSensorCfg(
    name="robot_table_a_contact",
    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="table_a", entity="table_a"),
    fields=("found", "force"),
    reduce="maxforce",
    num_slots=1,
  )

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={
        "robot": get_g1_dex3_robot_cfg(),
        "table_a": get_table_a_cfg(),
        "table_b": get_table_b_cfg(),
        "basket": get_basket_cfg(),
      },
      sensors=(robot_table_a_contact_cfg,),
      num_envs=2048,
      env_spacing=0.0,
    ),
    observations=observations,
    actions=actions,
    commands={},
    events=events,
    rewards=rewards,
    metrics=metrics,
    terminations=terminations,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="torso_link",
      distance=2.0,
      elevation=-18.0,
      azimuth=135.0,
    ),
    sim=SimulationCfg(
      nconmax=120,
      njmax=800,
      mujoco=MujocoCfg(
        timestep=0.005,
        iterations=20,
        ls_iterations=20,
        impratio=10,
        cone="elliptic",
      ),
    ),
    decimation=4,  # 50 Hz control (matches Stage 1)
    episode_length_s=12.0,
  )

  if play:
    cfg.scene.num_envs = 1
    cfg.episode_length_s = 20.0
    cfg.observations["actor"].enable_corruption = False

  return cfg
