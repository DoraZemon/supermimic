"""Phase 0 egocentric vision diagnostic script for G1 + Dex3-1 E2E basket Copilot.

Mounts a simulated Unitree G1 head-mounted D435i RGB-D + segmentation camera onto
``robot/torso_link``, runs the verified State Teacher (Skill 1 -> Transit -> Skill 2),
and produces:
  1. Quantitative visibility & occlusion report across all task phases
     (handle pixels, basket pixels, Table A/B pixels, right-arm/hand occupancy).
  2. A 4-panel diagnostic MP4 video (env 0):
       [Third-person follow] | [Head RGB 160x120]
       [Head Depth 160x120]  | [Head Depth 64x64 (policy input preview)]
  3. A keyframe summary PNG grid at critical manipulation moments.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib
import mediapy as media
import mjlab.tasks  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.sensor import CameraSensor
from mjlab.viewer import ViewerConfig
from PIL import Image, ImageDraw

import supermimic.tasks  # noqa: F401
from supermimic.scripts.eval_basket_e2e_copilot import _load_rsl_rl_actor
from supermimic.tasks.basket.e2e_copilot import (
  ResidualTeleopE2EBodyAction,
  g1_basket_e2e_copilot_v1_env_cfg,
)
from supermimic.tasks.basket.egocentric import (
  G1_HEAD_CAM_FOVY_DEG,
  G1_HEAD_CAM_NAME,
  G1_HEAD_CAM_PITCH_DEG,
  make_g1_head_camera_cfg,
  resolve_segmentation_groups,
)
from supermimic.tasks.basket.mdp import TABLE_B_CENTER_XY

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass
class DiagnoseEgocentricConfig:
  stage1_checkpoint_dir: str = "checkpoints/stage1_bimanual_teleop_v2"
  skill1_checkpoint: str = "checkpoints/skill1_stage1v2_a060/model_1399.pt"
  skill2_checkpoint: str = "checkpoints/skill2_stage1v2/model_1399.pt"

  num_envs: int = 8
  human_noise_scale: float = 1.0
  episode_length_s: float = 28.0
  seed: int = 42
  device: str = "cuda:0"

  # Camera parameters (Unitree G1 D435i defaults)
  cam_width: int = 160
  cam_height: int = 120
  cam_pitch_deg: float = G1_HEAD_CAM_PITCH_DEG
  cam_fovy_deg: float = G1_HEAD_CAM_FOVY_DEG
  depth_cutoff_m: float = 2.0
  policy_depth_size: int = 64

  # E2E Copilot hyperparameters (verified Stage 1 v2 defaults)
  skill1_alpha_upper: float = 0.60
  skill1_standoff_y: float = 0.42
  transit_upper_scale: float = 0.50
  human_walk_kp_xy: float = 1.9
  human_max_vx: float = 0.65
  human_max_wz: float = 0.80

  # Outputs
  output_dir: str = "videos/egocentric_diag"
  prefix: str = "g1_head_d435i"
  record_video: bool = True
  video_fps: int = 25


def _colorize_depth(depth_hw: np.ndarray, cutoff_m: float) -> np.ndarray:
  """Convert raw depth (H, W) in meters to a turbo-colormapped uint8 RGB image."""
  valid = np.isfinite(depth_hw) & (depth_hw > 1e-4)
  clipped = np.where(valid, np.clip(depth_hw, 0.05, cutoff_m), cutoff_m)
  norm = np.clip((clipped - 0.05) / max(cutoff_m - 0.05, 1e-6), 0.0, 1.0)
  cmap = plt.get_cmap("turbo")
  # Invert so near objects are warm/bright and far background is dark blue.
  rgba = cmap(1.0 - norm)
  rgb = (rgba[:, :, :3] * 255.0).astype(np.uint8)
  return rgb


def _resize_rgb(img: np.ndarray, size_wh: tuple[int, int], nearest: bool = False) -> np.ndarray:
  resample = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
  return np.asarray(Image.fromarray(img).resize(size_wh, resample=resample))


def _annotate(img: np.ndarray, lines: list[str]) -> np.ndarray:
  pil = Image.fromarray(img.copy())
  draw = ImageDraw.Draw(pil)
  if lines:
    box_h = 6 + 15 * len(lines)
    draw.rectangle([(0, 0), (pil.width, box_h)], fill=(0, 0, 0))
    for i, line in enumerate(lines):
      draw.text((6, 3 + 15 * i), line, fill=(255, 255, 255))
  return np.asarray(pil)


def _compose_four_panel(
  *,
  third_person: np.ndarray,
  head_rgb: np.ndarray,
  head_depth_m: np.ndarray,
  depth_cutoff_m: float,
  policy_depth_size: int,
  status_lines: list[str],
  rgb_lines: list[str],
  depth_lines: list[str],
) -> np.ndarray:
  panel_w, panel_h = 320, 240
  tp = _annotate(_resize_rgb(third_person, (panel_w, panel_h)), status_lines)
  rgb_p = _annotate(_resize_rgb(head_rgb, (panel_w, panel_h)), rgb_lines)

  depth_rgb = _colorize_depth(head_depth_m, depth_cutoff_m)
  depth_p = _annotate(_resize_rgb(depth_rgb, (panel_w, panel_h)), depth_lines)

  # Downsample raw depth to policy_depth_size x policy_depth_size, then upsample nearest
  d_t = torch.from_numpy(head_depth_m).unsqueeze(0).unsqueeze(0)
  d_low = F.interpolate(
    d_t, size=(policy_depth_size, policy_depth_size), mode="bilinear", align_corners=False
  )[0, 0].numpy()
  low_rgb = _colorize_depth(d_low, depth_cutoff_m)
  low_p = _annotate(
    _resize_rgb(low_rgb, (panel_w, panel_h), nearest=True),
    [f"Policy Depth Preview ({policy_depth_size}x{policy_depth_size}, 0-{depth_cutoff_m:.1f}m)"],
  )

  top = np.concatenate([tp, rgb_p], axis=1)
  bot = np.concatenate([depth_p, low_p], axis=1)
  return np.concatenate([top, bot], axis=0)


def _phase_name(
  *,
  is_post_handoff: bool,
  is_skill2: bool,
  grasp_latched: bool,
  released: bool,
  palm_to_handle: float,
) -> str:
  if not is_post_handoff:
    if grasp_latched:
      return "P0_lift"
    if palm_to_handle < 0.25:
      return "P0_pregrasp"
    return "P0_walkin"
  if not is_skill2:
    return "P1_transit"
  if released:
    return "P2_retreat"
  return "P2_place"


def main(cfg: DiagnoseEgocentricConfig) -> None:
  out_dir = Path(cfg.output_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  torch.manual_seed(cfg.seed)
  env_cfg = g1_basket_e2e_copilot_v1_env_cfg(
    stage1_checkpoint_dir=cfg.stage1_checkpoint_dir,
    copilot_enabled=True,
    human_noise_scale=cfg.human_noise_scale,
    episode_length_s=cfg.episode_length_s,
    transit_upper_scale=cfg.transit_upper_scale,
  )
  env_cfg.scene.num_envs = cfg.num_envs
  act_cfg = env_cfg.actions["body_residual"]
  act_cfg.skill1_alpha_upper = cfg.skill1_alpha_upper
  act_cfg.skill1_human_cfg.standoff_offset_y = cfg.skill1_standoff_y
  act_cfg.skill1_human_cfg.walk_kp_xy = cfg.human_walk_kp_xy
  act_cfg.skill2_human_cfg.walk_kp_xy = cfg.human_walk_kp_xy
  act_cfg.skill1_human_cfg.max_vx = cfg.human_max_vx
  act_cfg.skill2_human_cfg.max_vx = cfg.human_max_vx
  act_cfg.skill1_human_cfg.max_wz = cfg.human_max_wz
  act_cfg.skill2_human_cfg.max_wz = cfg.human_max_wz

  # Attach head-mounted D435i camera sensor (RGB + Depth + Segmentation)
  head_cam_cfg = make_g1_head_camera_cfg(
    name=G1_HEAD_CAM_NAME,
    width=cfg.cam_width,
    height=cfg.cam_height,
    data_types=("rgb", "depth", "segmentation"),
    pitch_deg=cfg.cam_pitch_deg,
    fovy=cfg.cam_fovy_deg,
  )
  env_cfg.scene.sensors = tuple(env_cfg.scene.sensors or ()) + (head_cam_cfg,)

  if cfg.record_video:
    env_cfg.viewer.width = 480
    env_cfg.viewer.height = 360
    env_cfg.viewer.origin_type = ViewerConfig.OriginType.ASSET_BODY
    env_cfg.viewer.entity_name = "robot"
    env_cfg.viewer.body_name = "torso_link"
    env_cfg.viewer.distance = 2.2
    env_cfg.viewer.elevation = -22.0
    env_cfg.viewer.azimuth = 135.0

  render_mode = "rgb_array" if cfg.record_video else None
  env = ManagerBasedRlEnv(cfg=env_cfg, device=cfg.device, render_mode=render_mode)
  obs_dict, _ = env.reset(seed=cfg.seed)
  obs_s1 = obs_dict["skill1_actor"]
  obs_s2 = obs_dict["skill2_actor"]
  assert isinstance(obs_s1, torch.Tensor) and isinstance(obs_s2, torch.Tensor)

  policy_s1 = _load_rsl_rl_actor(
    cfg.skill1_checkpoint, obs_dim=obs_s1.shape[-1], action_dim=29, device=cfg.device
  )
  policy_s2 = _load_rsl_rl_actor(
    cfg.skill2_checkpoint, obs_dim=obs_s2.shape[-1], action_dim=29, device=cfg.device
  )

  action_term = env.action_manager.get_term("body_residual")
  assert isinstance(action_term, ResidualTeleopE2EBodyAction)

  cam_sensor = env.scene.sensors[G1_HEAD_CAM_NAME]
  assert isinstance(cam_sensor, CameraSensor)

  seg_groups = resolve_segmentation_groups(env.sim.mj_model)
  print(
    f"[INFO] Segmentation geom groups: "
    f"handle={len(seg_groups.handle_geom_ids)}, "
    f"basket_all={len(seg_groups.basket_all_geom_ids)}, "
    f"table_a={len(seg_groups.table_a_geom_ids)}, "
    f"table_b={len(seg_groups.table_b_geom_ids)}, "
    f"right_arm_hand={len(seg_groups.right_arm_hand_geom_ids)}"
  )

  t_handle = torch.tensor(seg_groups.handle_geom_ids, device=cfg.device, dtype=torch.int32)
  t_basket = torch.tensor(seg_groups.basket_all_geom_ids, device=cfg.device, dtype=torch.int32)
  t_table_a = torch.tensor(seg_groups.table_a_geom_ids, device=cfg.device, dtype=torch.int32)
  t_table_b = torch.tensor(seg_groups.table_b_geom_ids, device=cfg.device, dtype=torch.int32)
  t_rarm = torch.tensor(seg_groups.right_arm_hand_geom_ids, device=cfg.device, dtype=torch.int32)

  palm_id = env.scene["robot"].site_names.index("right_palm_grasp")
  handle_id = env.scene["basket"].site_names.index("basket_handle_center")
  target_xy = torch.tensor(TABLE_B_CENTER_XY, device=cfg.device, dtype=torch.float32)

  total_pixels = cfg.cam_width * cfg.cam_height
  phases = ("P0_walkin", "P0_pregrasp", "P0_lift", "P1_transit", "P2_place", "P2_retreat")
  stats: dict[str, dict[str, list[float]]] = {
    p: {
      "handle_px": [],
      "handle_vis": [],
      "basket_px": [],
      "basket_vis": [],
      "table_a_px": [],
      "table_b_px": [],
      "table_b_vis": [],
      "rarm_pct": [],
      "handle_depth_m": [],
    }
    for p in phases
  }
  latch_moment_handle_px: list[float] = []
  latch_moment_basket_px: list[float] = []
  latch_moment_rarm_pct: list[float] = []
  prev_latched = torch.zeros(cfg.num_envs, dtype=torch.bool, device=cfg.device)

  done_mask = torch.zeros(cfg.num_envs, dtype=torch.bool, device=cfg.device)
  frames: list[np.ndarray] = []
  keyframes: dict[str, np.ndarray] = {}
  video_stride = max(1, round(50 / max(cfg.video_fps, 1)))

  with torch.no_grad():
    for step_idx in range(env.max_episode_length):
      is_post = action_term.is_post_handoff
      a1 = policy_s1(obs_s1)
      a2 = policy_s2(obs_s2)
      actions = torch.where(is_post.unsqueeze(-1), a2, a1)

      obs_dict, _rew, terminated, truncated, _extras = env.step(actions)
      obs_s1 = obs_dict["skill1_actor"]
      obs_s2 = obs_dict["skill2_actor"]
      dones = terminated | truncated

      active = ~done_mask
      if not active.any():
        break

      cam_data = cam_sensor.data
      assert cam_data.rgb is not None and cam_data.depth is not None
      assert cam_data.segmentation is not None

      seg_ids = cam_data.segmentation[:, :, :, 0]  # (B, H, W)
      depth_m = cam_data.depth[:, :, :, 0]  # (B, H, W)

      handle_mask = torch.isin(seg_ids, t_handle)
      basket_mask = torch.isin(seg_ids, t_basket)
      table_a_mask = torch.isin(seg_ids, t_table_a)
      table_b_mask = torch.isin(seg_ids, t_table_b)
      rarm_mask = torch.isin(seg_ids, t_rarm)

      handle_px = handle_mask.sum(dim=(1, 2)).float()
      basket_px = basket_mask.sum(dim=(1, 2)).float()
      table_a_px = table_a_mask.sum(dim=(1, 2)).float()
      table_b_px = table_b_mask.sum(dim=(1, 2)).float()
      rarm_pct = 100.0 * rarm_mask.sum(dim=(1, 2)).float() / float(total_pixels)

      robot = env.scene["robot"]
      basket = env.scene["basket"]
      palm_pos = robot.data.site_pos_w[:, palm_id]
      handle_pos = basket.data.site_pos_w[:, handle_id]
      dist_h = torch.norm(handle_pos - palm_pos, dim=-1)
      xy_err_b = torch.norm(basket.data.root_link_pos_w[:, :2] - target_xy.unsqueeze(0), dim=-1)

      grasp_latched = action_term.grasp_latched
      newly_latched = active & grasp_latched & (~prev_latched) & (~action_term.is_post_handoff)
      if newly_latched.any():
        for i in torch.nonzero(newly_latched, as_tuple=False).flatten().tolist():
          latch_moment_handle_px.append(float(handle_px[i].item()))
          latch_moment_basket_px.append(float(basket_px[i].item()))
          latch_moment_rarm_pct.append(float(rarm_pct[i].item()))
      prev_latched = grasp_latched.clone()

      for i in torch.nonzero(active, as_tuple=False).flatten().tolist():
        p = _phase_name(
          is_post_handoff=bool(action_term.is_post_handoff[i].item()),
          is_skill2=bool(action_term.is_skill2[i].item()),
          grasp_latched=bool(grasp_latched[i].item()),
          released=bool(action_term.released[i].item()),
          palm_to_handle=float(dist_h[i].item()),
        )
        hp = float(handle_px[i].item())
        bp = float(basket_px[i].item())
        tp_b = float(table_b_px[i].item())
        stats[p]["handle_px"].append(hp)
        stats[p]["handle_vis"].append(1.0 if hp >= 4.0 else 0.0)
        stats[p]["basket_px"].append(bp)
        stats[p]["basket_vis"].append(1.0 if bp >= 20.0 else 0.0)
        stats[p]["table_a_px"].append(float(table_a_px[i].item()))
        stats[p]["table_b_px"].append(tp_b)
        stats[p]["table_b_vis"].append(1.0 if tp_b >= 20.0 else 0.0)
        stats[p]["rarm_pct"].append(float(rarm_pct[i].item()))
        if hp > 0:
          hd = depth_m[i][handle_mask[i]]
          hd = hd[torch.isfinite(hd) & (hd > 1e-4)]
          if hd.numel() > 0:
            stats[p]["handle_depth_m"].append(float(hd.mean().item()))

      # Record env 0 video & keyframes
      if cfg.record_video and bool(active[0].item()):
        p0 = _phase_name(
          is_post_handoff=bool(action_term.is_post_handoff[0].item()),
          is_skill2=bool(action_term.is_skill2[0].item()),
          grasp_latched=bool(grasp_latched[0].item()),
          released=bool(action_term.released[0].item()),
          palm_to_handle=float(dist_h[0].item()),
        )
        need_kf = p0 not in keyframes and (
          (p0 == "P0_walkin" and step_idx >= 15)
          or (p0 == "P0_pregrasp" and float(dist_h[0].item()) < 0.12)
          or (p0 == "P0_lift")
          or (p0 == "P1_transit" and step_idx > 250)
          or (p0 == "P2_place" and float(xy_err_b[0].item()) < 0.25)
          or (p0 == "P2_retreat")
        )
        if step_idx % video_stride == 0 or need_kf:
          tp_frame = env.render()
          if tp_frame is not None:
            rgb0 = cam_data.rgb[0].detach().cpu().numpy()
            depth0 = depth_m[0].detach().cpu().numpy()
            t_s = step_idx * 0.02
            panel = _compose_four_panel(
              third_person=tp_frame,
              head_rgb=rgb0,
              head_depth_m=depth0,
              depth_cutoff_m=cfg.depth_cutoff_m,
              policy_depth_size=cfg.policy_depth_size,
              status_lines=[
                f"t={t_s:5.2f}s | {p0} | palm->hdl={dist_h[0].item():.3f}m",
                f"latched={int(grasp_latched[0].item())} released={int(action_term.released[0].item())} | tblB_xy={xy_err_b[0].item():.2f}m",
              ],
              rgb_lines=[
                f"Head D435i RGB ({cfg.cam_width}x{cfg.cam_height}, pitch={cfg.cam_pitch_deg:.1f}deg)",
                f"handle={int(handle_px[0].item())}px basket={int(basket_px[0].item())}px r_arm={rarm_pct[0].item():.1f}%",
              ],
              depth_lines=[
                f"Head D435i Depth (0-{cfg.depth_cutoff_m:.1f}m)",
                f"tblA={int(table_a_px[0].item())}px tblB={int(table_b_px[0].item())}px",
              ],
            )
            if step_idx % video_stride == 0:
              frames.append(panel)
            if need_kf:
              keyframes[p0] = panel

      done_mask = done_mask | dones

  # Print quantitative visibility & occlusion table
  print(
    f"\n=== Egocentric Head D435i Visibility Report "
    f"({cfg.cam_width}x{cfg.cam_height}, pitch={cfg.cam_pitch_deg:.1f} deg, "
    f"fovy={cfg.cam_fovy_deg:.1f} deg, {cfg.num_envs} envs) ==="
  )
  header = (
    f"{'Phase':<12} | {'Frames':>6} | {'HdlVis%':>7} | {'HdlPx(med)':>10} | "
    f"{'BskVis%':>7} | {'BskPx(med)':>10} | {'TblBVis%':>8} | {'RArm%':>6} | {'HdlDist(m)':>10}"
  )
  print(header)
  print("-" * len(header))
  for p in phases:
    s = stats[p]
    n = len(s["handle_px"])
    if n == 0:
      print(f"{p:<12} | {0:>6} |     N/A |        N/A |     N/A |        N/A |      N/A |    N/A |        N/A")
      continue
    hdl_vis = 100.0 * float(np.mean(s["handle_vis"]))
    hdl_px = float(np.median(s["handle_px"]))
    bsk_vis = 100.0 * float(np.mean(s["basket_vis"]))
    bsk_px = float(np.median(s["basket_px"]))
    tb_vis = 100.0 * float(np.mean(s["table_b_vis"]))
    rarm = float(np.mean(s["rarm_pct"]))
    hdl_d = float(np.median(s["handle_depth_m"])) if s["handle_depth_m"] else float("nan")
    print(
      f"{p:<12} | {n:>6} | {hdl_vis:6.1f}% | {hdl_px:10.1f} | "
      f"{bsk_vis:6.1f}% | {bsk_px:10.1f} | {tb_vis:7.1f}% | {rarm:5.1f}% | {hdl_d:10.3f}"
    )

  if latch_moment_handle_px:
    zero_hdl = sum(1 for x in latch_moment_handle_px if x < 4.0)
    print(
      f"\n[Grasp-Latch Moment Diagnostics] (n={len(latch_moment_handle_px)} envs)\n"
      f"  handle_px median={np.median(latch_moment_handle_px):.1f}, "
      f"min={np.min(latch_moment_handle_px):.1f}, "
      f"occluded(<4px)={zero_hdl}/{len(latch_moment_handle_px)}\n"
      f"  basket_px median={np.median(latch_moment_basket_px):.1f}, "
      f"right_arm_occ mean={np.mean(latch_moment_rarm_pct):.1f}%"
    )

  if cfg.record_video and frames:
    video_path = out_dir / f"{cfg.prefix}_pitch{int(round(cfg.cam_pitch_deg))}_4panel.mp4"
    media.write_video(str(video_path), frames, fps=cfg.video_fps)
    print(f"\n[INFO] Saved 4-panel egocentric diagnostic video ({len(frames)} frames): {video_path}")

  if keyframes:
    ordered = [keyframes[p] for p in phases if p in keyframes]
    cols = 2
    rows = (len(ordered) + cols - 1) // cols
    h, w, _ = ordered[0].shape
    grid = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for idx, img in enumerate(ordered):
      r, c = divmod(idx, cols)
      grid[r * h : (r + 1) * h, c * w : (c + 1) * w] = img
    grid_path = out_dir / f"{cfg.prefix}_pitch{int(round(cfg.cam_pitch_deg))}_keyframes.png"
    Image.fromarray(grid).save(grid_path)
    print(f"[INFO] Saved keyframe diagnostic grid ({len(ordered)} phases): {grid_path}")

  env.close()


if __name__ == "__main__":
  main(tyro.cli(DiagnoseEgocentricConfig))
