"""Environment configuration for Stage 2 Skill 2: SuperMimic-Basket-Place-Copilot-V1."""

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
from . import place_copilot as place_mdp
from .assets import (
  BODY_29_ACTUATOR_EXPRS,
  RIGHT_HAND_CLOSED_TARGETS,
  get_basket_cfg,
  get_g1_dex3_robot_cfg,
  get_table_a_cfg,
  get_table_b_cfg,
)
from .copilot_env_cfg import build_shared_humanoid_copilot_rewards


def build_basket_direct_contact_rewards(
  *,
  palm_cfg: SceneEntityCfg,
  handle_cfg: SceneEntityCfg,
  action_name: str = "body_residual",
) -> dict[str, RewardTermCfg]:
  """Tier 2 (Direct-Contact Object) rewards continuously active while holding basket."""
  return {
    "basket_upright_carry": RewardTermCfg(
      func=place_mdp.direct_contact_basket_upright_reward,
      weight=2.5,
      params={"basket_cfg": handle_cfg, "action_name": action_name, "std": 0.10},
    ),
    "grasp_continuity": RewardTermCfg(
      func=place_mdp.direct_contact_grasp_continuity_reward,
      weight=1.0,
      params={
        "robot_cfg": palm_cfg,
        "basket_cfg": handle_cfg,
        "action_name": action_name,
        "std": 0.05,
      },
    ),
    "basket_ang_vel_carry": RewardTermCfg(
      func=place_mdp.direct_contact_basket_ang_vel_penalty,
      weight=-0.35,
      params={"basket_cfg": handle_cfg, "action_name": action_name, "max_sq": 25.0},
    ),
  }


def build_basket_place_workstation_rewards(
  *,
  palm_cfg: SceneEntityCfg,
  handle_cfg: SceneEntityCfg,
  action_name: str = "body_residual",
) -> dict[str, RewardTermCfg]:
  """Tier 3 (Indirect-Contact Table B Workstation) rewards for centered placement
  and two-step post-release safe retreat (vertical drop -> horizontal ±X withdrawal)."""
  return {
    "carry_clearance_height": RewardTermCfg(
      func=place_mdp.carry_clearance_height_reward,
      weight=2.5,
      params={
        "basket_cfg": handle_cfg,
        "action_name": action_name,
        "clearance_height": 0.09,
        "fade_inner_xy": 0.12,
        "fade_outer_xy": 0.22,
        "std": 0.06,
      },
    ),
    "place_xy_coarse": RewardTermCfg(
      func=place_mdp.place_xy_align_reward,
      weight=3.0,
      params={
        "basket_cfg": handle_cfg,
        "action_name": action_name,
        "std": 0.40,
        "use_workstation_gate": False,
      },
    ),
    "place_xy_fine": RewardTermCfg(
      func=place_mdp.place_xy_align_reward,
      weight=3.0,
      params={
        "basket_cfg": handle_cfg,
        "action_name": action_name,
        "std": 0.06,
        "use_workstation_gate": True,
      },
    ),
    "place_z_approach": RewardTermCfg(
      func=place_mdp.place_z_approach_reward,
      weight=4.0,
      params={
        "basket_cfg": handle_cfg,
        "action_name": action_name,
        "xy_gate_radius": 0.22,
        "z_std": 0.05,
        "upright_std": 0.12,
      },
    ),
    "place_soft_touchdown": RewardTermCfg(
      func=place_mdp.place_soft_touchdown_reward,
      weight=3.0,
      params={
        "basket_cfg": handle_cfg,
        "xy_tol": 0.10,
        "z_tol": 0.03,
        "vel_std": 0.15,
        "upright_std": 0.08,
      },
    ),
    "steady_stance": RewardTermCfg(
      func=copilot_mdp.copilot_steady_stance_reward,
      weight=0.8,
      params={
        "action_name": action_name,
        "root_vel_std": 0.12,
        "leg_vel_std": 0.60,
      },
    ),
    "auto_release_placed": RewardTermCfg(
      func=place_mdp.auto_release_placed_bonus,
      weight=3.0,
      params={
        "basket_cfg": handle_cfg,
        "action_name": action_name,
        "xy_tol": 0.10,
        "z_tol": 0.03,
        "min_upright": 0.94,
      },
    ),
    "post_release_retreat": RewardTermCfg(
      func=place_mdp.post_release_two_step_retreat_reward,
      weight=6.0,
      params={
        "robot_cfg": palm_cfg,
        "basket_cfg": handle_cfg,
        "action_name": action_name,
        "drop_z": 0.020,
        "drop_clear_z": 0.012,
        "withdraw_dist": 0.14,
        "z_std": 0.015,
        "horiz_std": 0.08,
      },
    ),
  }


def g1_basket_place_copilot_v1_env_cfg(
  play: bool = False,
  stage1_checkpoint_dir: str | None = None,
  copilot_enabled: bool = True,
  human_noise_scale: float = 1.0,
) -> ManagerBasedRlEnvCfg:
  """Create Stage 2 Skill 2 environment: Carry & Table B Centered Place Copilot."""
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
    "handle_axis_in_palm": ObservationTermCfg(
      func=basket_mdp.handle_axis_in_palm,
      params={"robot_cfg": palm_cfg, "basket_cfg": handle_cfg},
      noise=Unoise(n_min=-0.02, n_max=0.02),
    ),
    "table_b_center_in_root": ObservationTermCfg(
      func=place_mdp.table_b_center_in_root,
      noise=Unoise(n_min=-0.005, n_max=0.005),
    ),
    "basket_to_table_b_in_root": ObservationTermCfg(
      func=place_mdp.basket_to_table_b_in_root,
      noise=Unoise(n_min=-0.005, n_max=0.005),
    ),
    "basket_height_table_b": ObservationTermCfg(
      func=place_mdp.basket_height_above_table_b,
      noise=Unoise(n_min=-0.005, n_max=0.005),
    ),
    "release_retreat_state": ObservationTermCfg(
      func=place_mdp.release_retreat_state_obs,
      params={"action_name": "body_residual"},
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
    "body_residual": place_mdp.ResidualTeleopPlaceBodyActionCfg(
      entity_name="robot",
      basket_name="basket",
      palm_site_name="right_palm_grasp",
      handle_site_name="basket_handle_center",
      stage1_checkpoint_dir=stage1_checkpoint_dir,
      alpha_upper=0.35,
      alpha_lower=0.10,
      table_b_gate_dist_on=0.22,
      table_b_gate_dist_off=0.45,
      direct_contact_gate=1.0,
      copilot_enabled=copilot_enabled,
      human_cfg=place_mdp.SyntheticPlaceHumanCfg(noise_scale=human_noise_scale),
      release_cfg=place_mdp.AutoReleaseLatchCfg(),
    ),
  }

  # Robot starts in a carry-ready posture with closed Dex3-1 right hand in front
  # of / approaching Table B, and ``reset_basket_in_hand`` seats the basket handle
  # inside ``right_palm_grasp`` immediately after robot reset.
  robot_cfg = get_g1_dex3_robot_cfg()
  robot_cfg.init_state.pos = (1.50, 0.65, 0.785)
  robot_cfg.init_state.joint_pos = {
    ".*_hip_pitch_joint": -0.20,
    ".*_knee_joint": 0.42,
    ".*_ankle_pitch_joint": -0.22,
    "left_shoulder_roll_joint": 0.20,
    "left_shoulder_pitch_joint": 0.20,
    "left_elbow_joint": 0.60,
    "right_shoulder_pitch_joint": -0.80,
    "right_shoulder_roll_joint": -0.15,
    "right_elbow_joint": 0.70,
    "right_wrist_roll_joint": 1.50,
    "left_hand_.*_joint": 0.0,
    **RIGHT_HAND_CLOSED_TARGETS,
  }

  events = {
    "reset_robot_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "pose_range": {
          "x": (-0.45, 0.35),
          "y": (-0.20, 0.20),
          "yaw": (-0.45, 1.05),
        },
        "velocity_range": {},
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=BODY_29_ACTUATOR_EXPRS),
        "position_range": (-0.02, 0.02),
        "velocity_range": (0.0, 0.0),
      },
    ),
    "reset_basket_in_hand": EventTermCfg(
      func=place_mdp.reset_basket_in_hand,
      mode="reset",
      params={
        "robot_cfg": palm_cfg,
        "basket_cfg": SceneEntityCfg("basket"),
      },
    ),
  }

  # Three-tier reward hierarchy:
  #   Tier 1: Shared task-agnostic humanoid teleop Copilot rewards (reused verbatim)
  #   Tier 2: Direct-contact object rewards (active continuously while held)
  #   Tier 3: Indirect-contact Table B workstation rewards (spatially gated + retreat)
  rewards = {
    **build_shared_humanoid_copilot_rewards(
      palm_cfg=None,
      target_cfg=None,
      action_name="body_residual",
      obstacle_sensor_name="robot_table_b_contact",
      w_near=0.08,
      w_far=0.25,
    ),
    **build_basket_direct_contact_rewards(
      palm_cfg=palm_cfg,
      handle_cfg=handle_cfg,
      action_name="body_residual",
    ),
    **build_basket_place_workstation_rewards(
      palm_cfg=palm_cfg,
      handle_cfg=handle_cfg,
      action_name="body_residual",
    ),
  }

  metrics = {
    "place_xy_error": MetricsTermCfg(
      func=place_mdp.place_xy_error,
      reduce="last",
    ),
    "basket_upright_cos": MetricsTermCfg(
      func=copilot_mdp.basket_upright_cos,
      params={"basket_cfg": handle_cfg},
      reduce="mean",
    ),
    "released_rate": MetricsTermCfg(
      func=place_mdp.released_metric,
      params={"action_name": "body_residual"},
      reduce="max",
    ),
    "place_success": MetricsTermCfg(
      func=place_mdp.place_success_metric,
      params={"basket_cfg": handle_cfg, "action_name": "body_residual"},
      reduce="max",
    ),
    "retreat_success": MetricsTermCfg(
      func=place_mdp.retreat_success_metric,
      params={
        "robot_cfg": palm_cfg,
        "basket_cfg": handle_cfg,
        "action_name": "body_residual",
      },
      reduce="max",
    ),
    "table_b_contact_rate": MetricsTermCfg(
      func=basket_mdp.table_contact_penalty,
      params={"sensor_name": "robot_table_b_contact"},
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
    "basket_dropped": TerminationTermCfg(func=place_mdp.basket_dropped_during_carry),
  }

  robot_table_b_contact_cfg = ContactSensorCfg(
    name="robot_table_b_contact",
    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="table_b", entity="table_b"),
    fields=("found", "force"),
    reduce="maxforce",
    num_slots=1,
  )

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={
        "robot": robot_cfg,
        "table_a": get_table_a_cfg(),
        "table_b": get_table_b_cfg(),
        "basket": get_basket_cfg(),
      },
      sensors=(robot_table_b_contact_cfg,),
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
      distance=2.2,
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
    decimation=4,
    episode_length_s=14.0,
  )

  if play:
    cfg.scene.num_envs = 1
    cfg.episode_length_s = 20.0
    cfg.observations["actor"].enable_corruption = False

  return cfg
