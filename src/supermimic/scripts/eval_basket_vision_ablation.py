"""Multi-noise & zero-image ablation evaluator for Skill 1 Vision Students.

Evaluates State Teacher, RGB-D Student, Depth-only Student, Blind Student, and
Zero-Image Drop (feeding zeros into trained Depth/RGB-D students at test time)
across multiple human noise scales (e.g. 1.0, 1.5, 2.0) on identical seeds.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mjlab.tasks  # noqa: F401
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.sensor import CameraSensor

import supermimic.tasks  # noqa: F401
from supermimic.scripts.eval_basket_e2e_copilot import _load_rsl_rl_actor
from supermimic.tasks.basket.copilot_env_cfg import g1_basket_copilot_v1_env_cfg
from supermimic.tasks.basket.egocentric import (
  G1_HEAD_CAM_FOVY_DEG,
  G1_HEAD_CAM_NAME,
  G1_HEAD_CAM_PITCH_DEG,
  make_g1_head_camera_cfg,
)
from supermimic.tasks.basket.vision_student import (
  SKILL1_PRIV_DIM,
  SKILL1_STUDENT_PROPRIO_DIM,
  Skill1VisionStudent,
  VisionModality,
  build_vision_input,
  split_skill1_teacher_obs,
)


@dataclass
class EvalVisionAblationConfig:
  stage1_checkpoint_dir: str = "checkpoints/stage1_bimanual_teleop_v2"
  teacher_checkpoint: str = "checkpoints/skill1_stage1v2_a060/model_1399.pt"
  rgbd_checkpoint: str = "logs/vision_student/skill1_rgbd_64px_s42/best.pt"
  depth_checkpoint: str = "logs/vision_student/skill1_depth_64px_s42/best.pt"
  blind_checkpoint: str = "logs/vision_student/skill1_blind_64px_s42/best.pt"

  num_envs: int = 64
  noise_scales: tuple[float, ...] = (1.0, 1.5, 2.0)
  seed: int = 123
  device: str = "cuda:0"


def _load_student(
  ckpt_path: str, device: str
) -> tuple[Skill1VisionStudent, VisionModality, int, float, float]:
  ckpt = torch.load(str(Path(ckpt_path)), map_location=device, weights_only=False)
  c = ckpt["config"]
  modality: VisionModality = c["modality"]
  image_size = int(c["image_size"])
  min_d = float(c["min_depth_m"])
  max_d = float(c["max_depth_m"])
  in_ch = 1 if modality in ("depth", "blind") else 3 if modality == "rgb" else 4
  net = Skill1VisionStudent(
    in_channels=in_ch,
    image_size=image_size,
    proprio_dim=SKILL1_STUDENT_PROPRIO_DIM,
    action_dim=29,
    priv_dim=SKILL1_PRIV_DIM,
  ).to(device)
  net.load_state_dict(ckpt["model_state_dict"], strict=True)
  net.eval()
  return net, modality, image_size, min_d, max_d


def _make_eval_env(
  cfg: EvalVisionAblationConfig, human_noise_scale: float, image_size: int = 64
) -> ManagerBasedRlEnv:
  env_cfg = g1_basket_copilot_v1_env_cfg(
    play=False,
    stage1_checkpoint_dir=cfg.stage1_checkpoint_dir,
    copilot_enabled=True,
    human_noise_scale=human_noise_scale,
  )
  env_cfg.scene.num_envs = cfg.num_envs
  env_cfg.observations["actor"].enable_corruption = False

  act_cfg = env_cfg.actions["body_residual"]
  act_cfg.alpha_upper = 0.60
  act_cfg.alpha_lower = 0.10
  act_cfg.human_cfg.standoff_offset_y = 0.42
  act_cfg.human_cfg.walk_kp_xy = 2.0
  act_cfg.human_cfg.max_vx = 0.65
  act_cfg.human_cfg.max_wz = 0.80

  cam_cfg = make_g1_head_camera_cfg(
    name=G1_HEAD_CAM_NAME,
    width=image_size,
    height=image_size,
    data_types=("rgb", "depth"),
    pitch_deg=G1_HEAD_CAM_PITCH_DEG,
    fovy=G1_HEAD_CAM_FOVY_DEG,
  )
  env_cfg.scene.sensors = tuple(env_cfg.scene.sensors or ()) + (cam_cfg,)
  return ManagerBasedRlEnv(cfg=env_cfg, device=cfg.device)


@torch.no_grad()
def _run_eval(
  *,
  env: ManagerBasedRlEnv,
  cam_sensor: CameraSensor,
  mode: str,
  teacher_fn,
  student: Skill1VisionStudent | None,
  modality: VisionModality,
  min_d: float,
  max_d: float,
  zero_image: bool,
  seed: int,
  device: str,
) -> dict[str, float]:
  obs_dict, _ = env.reset(seed=seed)
  obs = obs_dict["actor"]
  assert isinstance(obs, torch.Tensor)
  num_envs = obs.shape[0]

  done_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
  fell_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
  min_dist = torch.full((num_envs,), float("inf"), device=device)
  max_lift = torch.zeros(num_envs, device=device)
  lift_succ = torch.zeros(num_envs, dtype=torch.bool, device=device)
  contact_steps = torch.zeros(num_envs, device=device)
  step_counts = torch.zeros(num_envs, device=device)
  priv_err_sum = torch.zeros(num_envs, device=device)

  palm_id = env.scene["robot"].site_names.index("right_palm_grasp")
  handle_id = env.scene["basket"].site_names.index("basket_handle_center")
  sensor = env.scene.sensors["robot_table_a_contact"]

  for _ in range(env.max_episode_length):
    if mode == "teacher":
      actions = teacher_fn(obs)
    else:
      assert student is not None
      proprio, priv_gt = split_skill1_teacher_obs(obs)
      if modality == "blind" or zero_image:
        img = torch.zeros(
          (num_envs, student.in_channels, student.image_size, student.image_size),
          dtype=torch.float32,
          device=device,
        )
      else:
        cam_data = cam_sensor.data
        img = build_vision_input(
          modality=modality,
          rgb_bhw3=cam_data.rgb,
          depth_bhw1=cam_data.depth,
          min_depth_m=min_d,
          max_depth_m=max_d,
        )
      actions, priv_pred = student(img, proprio)
      priv_err_sum = priv_err_sum + (~done_mask).float() * torch.norm(
        priv_pred[:, :3] - priv_gt[:, :3], dim=-1
      )

    obs_dict, _rew, terminated, truncated, _extras = env.step(actions)
    obs = obs_dict["actor"]
    assert isinstance(obs, torch.Tensor)
    dones = terminated | truncated

    active = ~done_mask
    if not active.any():
      break

    palm_pos = env.scene["robot"].data.site_pos_w[:, palm_id]
    handle_pos = env.scene["basket"].data.site_pos_w[:, handle_id]
    dist = torch.norm(handle_pos - palm_pos, dim=-1)
    lift_h = torch.clamp(env.scene["basket"].data.root_link_pos_w[:, 2] - 0.74, min=0.0)
    succ = (lift_h >= 0.08) & (dist < 0.08)
    in_contact = (sensor.data.found > 0).any(dim=-1).float()

    min_dist = torch.where(active, torch.minimum(min_dist, dist), min_dist)
    max_lift = torch.where(active, torch.maximum(max_lift, lift_h), max_lift)
    lift_succ = lift_succ | (active & succ)
    contact_steps = contact_steps + active.float() * in_contact
    step_counts = step_counts + active.float()
    fell_mask = fell_mask | (active & env.termination_manager.get_term("fell_over"))
    done_mask = done_mask | dones

  safe_steps = step_counts.clamp(min=1.0)
  return {
    "lift_succ": float(lift_succ.float().mean().item()),
    "min_dist": float(min_dist.mean().item()),
    "tbl_cnt": float((contact_steps / safe_steps).mean().item()),
    "fell": float(fell_mask.float().mean().item()),
    "hdl_err_cm": float((priv_err_sum / safe_steps).mean().item() * 100.0)
    if mode != "teacher"
    else float("nan"),
  }


def main(cfg: EvalVisionAblationConfig) -> None:
  teacher_fn = _load_rsl_rl_actor(
    cfg.teacher_checkpoint, obs_dim=182, action_dim=29, device=cfg.device
  )
  s_rgbd, m_rgbd, _, min_r, max_r = _load_student(cfg.rgbd_checkpoint, cfg.device)
  s_depth, m_depth, _, min_d, max_d = _load_student(cfg.depth_checkpoint, cfg.device)
  s_blind, m_blind, _, min_b, max_b = _load_student(cfg.blind_checkpoint, cfg.device)

  print(
    f"\n=== Skill 1 Vision Ablation (num_envs={cfg.num_envs}, unseen seed={cfg.seed}) ==="
  )
  header = (
    f"{'Noise':>5} | {'Model':<26} | {'LiftSuc':>7} | {'MinDist':>7} | "
    f"{'TblCnt':>6} | {'Fell':>5} | {'HdlErr(cm)':>10}"
  )
  print(header)
  print("-" * len(header))

  for noise in cfg.noise_scales:
    env = _make_eval_env(cfg, human_noise_scale=noise, image_size=64)
    cam = env.scene.sensors[G1_HEAD_CAM_NAME]
    assert isinstance(cam, CameraSensor)

    entries = [
      ("State Teacher (182D)", "teacher", None, "depth", 0.15, 1.50, False),
      ("Vision Depth-only 64px", "student", s_depth, m_depth, min_d, max_d, False),
      ("Vision RGB-D 64px", "student", s_rgbd, m_rgbd, min_r, max_r, False),
      ("Blind Student (no img)", "student", s_blind, m_blind, min_b, max_b, False),
      ("Depth-only (ZEROED img)", "student", s_depth, m_depth, min_d, max_d, True),
      ("RGB-D (ZEROED img)", "student", s_rgbd, m_rgbd, min_r, max_r, True),
    ]
    for label, mode, net, mod, lo, hi, zimg in entries:
      r = _run_eval(
        env=env,
        cam_sensor=cam,
        mode=mode,
        teacher_fn=teacher_fn,
        student=net,
        modality=mod,
        min_d=lo,
        max_d=hi,
        zero_image=zimg,
        seed=cfg.seed,
        device=cfg.device,
      )
      err_s = "—" if mode == "teacher" else f"{r['hdl_err_cm']:7.2f} cm"
      print(
        f"{noise:5.1f} | {label:<26} | {r['lift_succ']*100:6.1f}% | "
        f"{r['min_dist']:6.3f}m | {r['tbl_cnt']*100:5.2f}% | {r['fell']*100:4.1f}% | {err_s:>10}"
      )
    print("-" * len(header))
    env.close()


if __name__ == "__main__":
  main(tyro.cli(EvalVisionAblationConfig))
