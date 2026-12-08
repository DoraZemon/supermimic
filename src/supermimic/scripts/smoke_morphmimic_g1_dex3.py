"""Step 2 smoke test: Zero-residual MorphMimic v0.1 (`motion` interface) on G1 + Dex3-1.

Verifies that the unpacked pure-PyTorch MorphMimic v0.1 base policy can stably drive
our ``Unitree G1 29-DoF + Dex3-1`` simulation model (with Dex3-1 hand mass attached,
zero Copilot residual) across 4 open-ground scenarios:
  1. ``stand``         : neutral standing posture (5 s)
  2. ``arm_reach``     : standing + bimanual arm reaching / basket-hold sweep (5 s)
  3. ``walk_lafan``    : tracking real LAFAN1 walking & turning clip (8 s)
  4. ``teleop_basket`` : tracking real G1 basket teleop clip (8 s)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import mediapy as media
import mjlab.envs.mdp as mdp
import numpy as np
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_mul
from mjlab.viewer import ViewerConfig
from PIL import Image, ImageDraw

from supermimic.tasks.basket.assets import BODY_29_ACTUATOR_EXPRS
from supermimic.tasks.basket.morphmimic_base import (
  MORPHMIMIC_GOAL_K,
  FrozenMorphMimicMotionBase,
  MorphMimicProprioHistory,
  build_morphmimic_goal_motion,
  build_morphmimic_proprio_frame,
  get_g1_dex3_morphmimic_robot_cfg,
  load_morphmimic_robot_constants,
)


@dataclass
class SmokeMorphMimicConfig:
  pt_path: str = "checkpoints/morphmimic_v01/morphmimic_g1_motion.pt"
  json_path: str = "checkpoints/morphmimic_v01/morphmimic_policy/g1_amber.json"
  walk_npz: str = "assets/motions/stage1_loco_teleop_v2/lafan_walk1_subject1.npz"
  teleop_npz: str = "assets/motions/stage1_loco_teleop_v2/teleop_episode_000005.npz"
  num_envs: int = 8
  device: str = "cuda:0"
  seed: int = 42
  record_video: bool = False
  video_dir: str = "videos/morphmimic_smoke"
  video_fps: int = 50


def _axis_angle_quat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
  half = angle.unsqueeze(-1) * 0.5
  return torch.cat((torch.cos(half), torch.sin(half) * axis.unsqueeze(0)), dim=-1)


def _compute_torso_fk_from_pelvis(
  root_pos_w: torch.Tensor,
  root_quat_w: torch.Tensor,
  q_canon: torch.Tensor,
  fk_bodies: list[dict],
) -> tuple[torch.Tensor, torch.Tensor]:
  """Exact pelvis -> waist_yaw -> waist_roll -> torso_link FK from ``g1_amber.json``."""
  device = root_pos_w.device
  t_len = root_pos_w.shape[0]
  rel_quats: list[torch.Tensor] = []
  rel_pos: list[torch.Tensor] = []

  ident = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).expand(t_len, 4)
  zeros = torch.zeros((t_len, 3), device=device)

  for b in fk_bodies:
    parent = int(b["parent"])
    if parent < 0:
      rot = ident
      pos = zeros
    else:
      q_off = torch.tensor(b["quat"], dtype=torch.float32, device=device).expand(t_len, 4)
      p_off = torch.tensor(b["pos"], dtype=torch.float32, device=device).expand(t_len, 3)
      rot = quat_mul(rel_quats[parent], q_off)
      pos = rel_pos[parent] + quat_apply(rel_quats[parent], p_off)
    for j in b["joints"]:
      axis = torch.tensor(j["axis"], dtype=torch.float32, device=device)
      ang = q_canon[:, int(j["native_index"])] - float(j["ref"])
      rot = quat_mul(rot, _axis_angle_quat(axis, ang))
    rel_quats.append(rot)
    rel_pos.append(pos)

  anchor_pos_w = root_pos_w + quat_apply(root_quat_w, rel_pos[-1])
  anchor_quat_w = quat_mul(root_quat_w, rel_quats[-1])
  return anchor_pos_w, anchor_quat_w


def _make_open_ground_env(
  num_envs: int, device: str, record_video: bool = False
) -> ManagerBasedRlEnv:
  """Minimal open-ground G1 + Dex3-1 env with MorphMimic ``g1_amber`` PD & timing."""
  robot_cfg = get_g1_dex3_morphmimic_robot_cfg()
  obs_terms = {
    "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
  }
  actions: dict[str, ActionTermCfg] = {
    "joint_pos": mdp.JointPositionActionCfg(
      entity_name="robot",
      actuator_names=BODY_29_ACTUATOR_EXPRS,
      scale=1.0,
      use_default_offset=False,
    ),
  }
  events = {
    "reset_robot": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)},
        "velocity_range": {},
      },
    ),
    "reset_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        "position_range": (0.0, 0.0),
        "velocity_range": (0.0, 0.0),
      },
    ),
  }
  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
  }
  cfg = ManagerBasedRlEnvCfg(
    decimation=4,
    episode_length_s=20.0,
    scene=SceneCfg(
      num_envs=num_envs,
      env_spacing=2.0,
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"robot": robot_cfg},
    ),
    observations={
      "actor": ObservationGroupCfg(terms=obs_terms, concatenate_terms=True, enable_corruption=False)
    },
    actions=actions,
    events=events,
    terminations=terminations,
    sim=SimulationCfg(
      njmax=300,
      mujoco=MujocoCfg(timestep=0.005, iterations=20, ls_iterations=20),
    ),
  )
  if record_video:
    cfg.viewer.width = 960
    cfg.viewer.height = 540
    cfg.viewer.origin_type = ViewerConfig.OriginType.ASSET_BODY
    cfg.viewer.entity_name = "robot"
    cfg.viewer.body_name = "torso_link"
    cfg.viewer.distance = 2.6
    cfg.viewer.elevation = -18.0
    cfg.viewer.azimuth = 135.0
  render_mode = "rgb_array" if record_video else None
  return ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=render_mode)


def _load_npz_trajectory(
  npz_path: str,
  canonical_joint_names: tuple[str, ...],
  fk_bodies: list[dict],
  device: str,
  max_frames: int,
  start_frame: int = 0,
) -> dict[str, torch.Tensor]:
  d = np.load(npz_path, allow_pickle=True)
  src_names = [str(x) for x in d["joint_names"]]
  perm = [src_names.index(n) for n in canonical_joint_names]
  end = min(len(d["joint_pos"]), start_frame + max_frames + MORPHMIMIC_GOAL_K + 2)
  q = torch.tensor(d["joint_pos"][start_frame:end, perm], dtype=torch.float32, device=device)
  qd = torch.tensor(d["joint_vel"][start_frame:end, perm], dtype=torch.float32, device=device)
  rpos = torch.tensor(d["root_pos_w"][start_frame:end], dtype=torch.float32, device=device)
  rquat = torch.tensor(d["root_quat_w"][start_frame:end], dtype=torch.float32, device=device)
  apos, aquat = _compute_torso_fk_from_pelvis(rpos, rquat, q, fk_bodies)
  return {
    "q": q,
    "qd": qd,
    "root_pos_w": rpos,
    "root_quat_w": rquat,
    "anchor_pos_w": apos,
    "anchor_quat_w": aquat,
  }


def _build_synthetic_stand_or_reach(
  default_q: torch.Tensor,
  canonical_joint_names: tuple[str, ...],
  fk_bodies: list[dict],
  device: str,
  num_frames: int,
  reach: bool,
) -> dict[str, torch.Tensor]:
  t_len = num_frames + MORPHMIMIC_GOAL_K + 2
  q = default_q.unsqueeze(0).expand(t_len, 29).clone()
  if reach:
    t = torch.linspace(0.0, t_len * 0.02, t_len, device=device)
    s = 0.5 * (1.0 - torch.cos(torch.clamp(t / 1.5, 0.0, 1.0) * math.pi))
    wave = torch.sin(torch.clamp(t - 1.5, min=0.0) * 1.5)
    # Raise both arms smoothly toward forward basket-grasp / carry posture
    idx = {n: i for i, n in enumerate(canonical_joint_names)}
    q[:, idx["right_shoulder_pitch_joint"]] = default_q[idx["right_shoulder_pitch_joint"]] - 0.85 * s + 0.15 * wave * s
    q[:, idx["right_shoulder_roll_joint"]] = default_q[idx["right_shoulder_roll_joint"]] + 0.05 * s
    q[:, idx["right_elbow_joint"]] = default_q[idx["right_elbow_joint"]] + 0.35 * s - 0.15 * wave * s
    q[:, idx["right_wrist_roll_joint"]] = 1.2 * s
    q[:, idx["left_shoulder_pitch_joint"]] = default_q[idx["left_shoulder_pitch_joint"]] - 0.55 * s
    q[:, idx["left_elbow_joint"]] = default_q[idx["left_elbow_joint"]] + 0.25 * s

  qd = torch.zeros_like(q)
  qd[1:-1] = (q[2:] - q[:-2]) / (2.0 * 0.02)
  rpos = torch.tensor([0.0, 0.0, 0.76], device=device).expand(t_len, 3).clone()
  rquat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).expand(t_len, 4).clone()
  apos, aquat = _compute_torso_fk_from_pelvis(rpos, rquat, q, fk_bodies)
  return {
    "q": q,
    "qd": qd,
    "root_pos_w": rpos,
    "root_quat_w": rquat,
    "anchor_pos_w": apos,
    "anchor_quat_w": aquat,
  }


def _annotate_frame(frame: np.ndarray, text: str) -> np.ndarray:
  pil = Image.fromarray(frame.copy())
  draw = ImageDraw.Draw(pil)
  draw.rectangle([(0, 0), (pil.width, 30)], fill=(0, 0, 0))
  draw.text((10, 7), text, fill=(255, 255, 255))
  return np.asarray(pil)


@torch.no_grad()
def _run_scenario(
  *,
  name: str,
  env: ManagerBasedRlEnv,
  base: FrozenMorphMimicMotionBase,
  traj: dict[str, torch.Tensor],
  canon_to_robot_jids: torch.Tensor,
  action_to_canon_perm: torch.Tensor,
  anchor_body_id: int,
  steps: int,
  device: str,
  frames_out: list[np.ndarray] | None = None,
  video_stride: int = 1,
) -> dict[str, float]:
  env.reset()
  robot = env.scene["robot"]
  num_envs = env.num_envs

  # Initialize robot root & canonical joints to frame 0 of reference trajectory
  init_root_pos = traj["root_pos_w"][0].unsqueeze(0).expand(num_envs, 3).clone()
  init_root_pos[:, :2] += env.scene.env_origins[:, :2]
  init_root_quat = traj["root_quat_w"][0].unsqueeze(0).expand(num_envs, 4).clone()
  init_root_vel = torch.zeros((num_envs, 6), device=device)
  robot.write_root_state_to_sim(torch.cat((init_root_pos, init_root_quat, init_root_vel), dim=-1))

  q_full = robot.data.default_joint_pos.clone()
  qd_full = torch.zeros_like(q_full)
  q_full[:, canon_to_robot_jids] = traj["q"][0].unsqueeze(0).expand(num_envs, 29)
  qd_full[:, canon_to_robot_jids] = traj["qd"][0].unsqueeze(0).expand(num_envs, 29)
  robot.write_joint_state_to_sim(q_full, qd_full)
  env.sim.forward()

  hist = MorphMimicProprioHistory(num_envs=num_envs, device=device)
  last_action = torch.zeros((num_envs, 29), device=device)

  min_z = torch.full((num_envs,), float("inf"), device=device)
  fell = torch.zeros(num_envs, dtype=torch.bool, device=device)
  tilt_sum = torch.zeros(num_envs, device=device)
  q_err_sum = torch.zeros(num_envs, device=device)
  start_xy = robot.data.root_link_pos_w[:, :2].clone()

  t_max = traj["q"].shape[0]
  for step in range(steps):
    q_c = robot.data.joint_pos[:, canon_to_robot_jids]
    qd_c = robot.data.joint_vel[:, canon_to_robot_jids]
    imu_ang = robot.data.root_link_ang_vel_b
    proj_g = robot.data.projected_gravity_b

    p_frame = build_morphmimic_proprio_frame(
      q_canon=q_c,
      qd_canon=qd_c,
      default_joint_pos=base.default_joint_pos,
      imu_ang_vel_b=imu_ang,
      projected_gravity_b=proj_g,
      last_action=last_action,
    )
    obs_hist = hist.push(p_frame)

    idx = torch.clamp(
      torch.arange(step, step + MORPHMIMIC_GOAL_K, device=device), max=t_max - 1
    )
    robot_anchor_quat = robot.data.body_link_quat_w[:, anchor_body_id]
    goal = build_morphmimic_goal_motion(
      ref_q=traj["q"][idx].unsqueeze(0).expand(num_envs, -1, -1),
      ref_qd=traj["qd"][idx].unsqueeze(0).expand(num_envs, -1, -1),
      ref_root_pos_w=traj["root_pos_w"][idx].unsqueeze(0).expand(num_envs, -1, -1),
      ref_root_quat_w=traj["root_quat_w"][idx].unsqueeze(0).expand(num_envs, -1, -1),
      ref_anchor_pos_w=traj["anchor_pos_w"][idx].unsqueeze(0).expand(num_envs, -1, -1),
      ref_anchor_quat_w=traj["anchor_quat_w"][idx].unsqueeze(0).expand(num_envs, -1, -1),
      robot_anchor_quat_w=robot_anchor_quat,
    )

    action_canon = base(obs_hist, goal)
    last_action = action_canon
    targets_canon = base.default_joint_pos.unsqueeze(0) + action_canon * base.action_scale.unsqueeze(0)
    # Reorder canonical targets to mjlab JointPositionAction order
    targets_act = targets_canon[:, action_to_canon_perm]

    env.step(targets_act)

    z_now = robot.data.root_link_pos_w[:, 2]
    g_xy = torch.norm(robot.data.projected_gravity_b[:, :2], dim=-1)
    q_err = torch.mean(torch.abs(robot.data.joint_pos[:, canon_to_robot_jids] - traj["q"][min(step, t_max - 1)]), dim=-1)

    min_z = torch.minimum(min_z, z_now)
    fell = fell | (z_now < 0.45) | (robot.data.projected_gravity_b[:, 2] > -0.5)
    tilt_sum = tilt_sum + g_xy
    q_err_sum = q_err_sum + q_err

    if frames_out is not None and (step % video_stride == 0):
      frame = env.render()
      if frame is not None:
        frames_out.append(
          _annotate_frame(
            frame,
            f"MorphMimic v0.1 Base Only (G1 + Dex3-1) | {name} | t={step*0.02:4.2f}s | "
            f"z={z_now[0].item():.2f}m | tilt={g_xy[0].item():.3f} | qMAE={q_err[0].item():.3f}rad",
          )
        )

  disp_xy = torch.norm(robot.data.root_link_pos_w[:, :2] - start_xy, dim=-1)
  ref_disp_xy = float(
    torch.norm(traj["root_pos_w"][min(steps - 1, t_max - 1), :2] - traj["root_pos_w"][0, :2]).item()
  )
  return {
    "name": name,
    "steps": float(steps),
    "survive_pct": float((~fell).float().mean().item() * 100.0),
    "min_z": float(min_z.mean().item()),
    "mean_tilt": float((tilt_sum / steps).mean().item()),
    "mean_q_mae": float((q_err_sum / steps).mean().item()),
    "disp_xy": float(disp_xy.mean().item()),
    "ref_disp_xy": ref_disp_xy,
  }


def main(cfg: SmokeMorphMimicConfig) -> None:
  torch.manual_seed(cfg.seed)
  consts = load_morphmimic_robot_constants(cfg.json_path)
  fk_bodies = json.loads(Path(cfg.json_path).read_text())["robot"]["fk"]["bodies"]
  base = FrozenMorphMimicMotionBase.from_unpacked_pt(cfg.pt_path, device=cfg.device)

  env = _make_open_ground_env(
    num_envs=cfg.num_envs, device=cfg.device, record_video=cfg.record_video
  )
  robot = env.scene["robot"]
  act_term = env.action_manager.get_term("joint_pos")

  # Map canonical joint order -> robot joint indices & action term order
  robot_jnames = list(robot.joint_names)
  canon_to_robot_jids = torch.tensor(
    [robot_jnames.index(n) for n in consts.canonical_joint_names],
    dtype=torch.long,
    device=cfg.device,
  )
  act_jnames = [robot_jnames[int(i)] for i in act_term._target_ids]
  action_to_canon_perm = torch.tensor(
    [consts.canonical_joint_names.index(n) for n in act_jnames],
    dtype=torch.long,
    device=cfg.device,
  )
  anchor_body_id = list(robot.body_names).index(consts.anchor_body)

  scenarios = [
    (
      "stand (5s)",
      250,
      _build_synthetic_stand_or_reach(
        base.default_joint_pos, consts.canonical_joint_names, fk_bodies, cfg.device, 250, reach=False
      ),
    ),
    (
      "arm_reach (5s)",
      250,
      _build_synthetic_stand_or_reach(
        base.default_joint_pos, consts.canonical_joint_names, fk_bodies, cfg.device, 250, reach=True
      ),
    ),
    (
      "walk_lafan (8s)",
      400,
      _load_npz_trajectory(
        cfg.walk_npz, consts.canonical_joint_names, fk_bodies, cfg.device, 400, start_frame=100
      ),
    ),
    (
      "teleop_basket (8s)",
      400,
      _load_npz_trajectory(
        cfg.teleop_npz, consts.canonical_joint_names, fk_bodies, cfg.device, 400, start_frame=0
      ),
    ),
  ]

  print(
    f"\n=== Step 2 Smoke Test: Frozen MorphMimic v0.1 (`motion`) on G1 + Dex3-1 "
    f"(zero residual, {cfg.num_envs} envs) ==="
  )
  header = (
    f"{'Scenario':<20} | {'Survive%':>8} | {'MinZ(m)':>7} | {'TiltXY':>7} | "
    f"{'JointMAE(rad)':>13} | {'DispXY(m)':>9} | {'RefDisp(m)':>10}"
  )
  print(header)
  print("-" * len(header))
  video_stride = max(1, round(50 / max(cfg.video_fps, 1)))
  all_frames: list[np.ndarray] = []
  out_dir = Path(cfg.video_dir)
  if cfg.record_video:
    out_dir.mkdir(parents=True, exist_ok=True)

  for name, steps, traj in scenarios:
    scen_frames: list[np.ndarray] | None = [] if cfg.record_video else None
    r = _run_scenario(
      name=name,
      env=env,
      base=base,
      traj=traj,
      canon_to_robot_jids=canon_to_robot_jids,
      action_to_canon_perm=action_to_canon_perm,
      anchor_body_id=anchor_body_id,
      steps=steps,
      device=cfg.device,
      frames_out=scen_frames,
      video_stride=video_stride,
    )
    print(
      f"{r['name']:<20} | {r['survive_pct']:7.1f}% | {r['min_z']:7.3f} | "
      f"{r['mean_tilt']:7.4f} | {r['mean_q_mae']:13.4f} | "
      f"{r['disp_xy']:9.3f} | {r['ref_disp_xy']:10.3f}"
    )
    if scen_frames:
      slug = name.split()[0]
      vpath = out_dir / f"morphmimic_g1_dex3_{slug}.mp4"
      media.write_video(str(vpath), scen_frames, fps=cfg.video_fps)
      print(f"  [VIDEO] saved {vpath} ({len(scen_frames)} frames)")
      all_frames.extend(scen_frames)

  if cfg.record_video and all_frames:
    combined = out_dir / "morphmimic_g1_dex3_all_4scenarios.mp4"
    media.write_video(str(combined), all_frames, fps=cfg.video_fps)
    print(f"\n[VIDEO] saved combined demo: {combined} ({len(all_frames)} frames)")

  env.close()


if __name__ == "__main__":
  main(tyro.cli(SmokeMorphMimicConfig))
