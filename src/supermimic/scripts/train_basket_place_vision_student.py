"""Online DAgger distillation: State Teacher -> Head Egocentric Vision Student (Skill 2).

Trains a lightweight CNN + MLP Vision Student on ``SuperMimic-Basket-Place-Copilot-V1``
using the verified State Teacher (``model_1399.pt``) while replacing all 18-D privileged
basket/Table-B/retreat observations with head-mounted D435i egocentric images.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mjlab.tasks  # noqa: F401
import torch
import torch.nn.functional as F
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.sensor import CameraSensor

import supermimic.tasks  # noqa: F401
from supermimic.scripts.eval_basket_e2e_copilot import _load_rsl_rl_actor
from supermimic.scripts.train_basket_vision_student import VisionDAggerBuffer
from supermimic.tasks.basket.egocentric import (
  G1_HEAD_CAM_FOVY_DEG,
  G1_HEAD_CAM_NAME,
  G1_HEAD_CAM_PITCH_DEG,
  add_mount_jitter,
  make_g1_head_camera_cfg,
)
from supermimic.tasks.basket.mdp import (
  TABLE_B_CENTER_XY,
  TABLE_B_TOP_Z,
  add_basket_scene_variation,
)
from supermimic.tasks.basket.morphmimic_copilot import (
  ResidualMorphMimicPlaceBodyAction,
  g1_basket_morphmimic_place_copilot_v1_env_cfg,
)
from supermimic.tasks.basket.place_copilot import ResidualTeleopPlaceBodyAction
from supermimic.tasks.basket.place_copilot_env_cfg import (
  g1_basket_place_copilot_v1_env_cfg,
)
from supermimic.tasks.basket.vision_student import (
  SKILL2_PRIV_DIM,
  SKILL2_STUDENT_PROPRIO_DIM,
  DepthNoiseCfg,
  DepthStream,
  Skill1VisionStudent,
  VisionModality,
  build_vision_input,
  split_skill2_teacher_obs,
)


@dataclass
class TrainPlaceVisionStudentConfig:
  stage1_checkpoint_dir: str = "checkpoints/stage1_bimanual_teleop_v2"
  morphmimic_pt_path: str | None = None
  """If set, use frozen MorphMimic v0.1 (`motion`) base instead of Stage 1 v2."""
  teacher_checkpoint: str = "checkpoints/skill2_stage1v2/model_1399.pt"
  modality: VisionModality = "depth"
  """Visual input modality: 'depth', 'rgbd', 'rgb', or 'blind'."""
  image_size: int = 64
  min_depth_m: float = 0.15
  max_depth_m: float = 1.80
  # Sim2Real depth augmentation used during DAgger rollouts only.
  depth_noise: DepthNoiseCfg = DepthNoiseCfg()
  mount_position_m: float = 0.0
  mount_angle_deg: float = 0.0
  scene_variation: bool = False
  speed_scale_min: float = 1.0
  speed_scale_max: float = 1.0
  cam_pitch_deg: float = G1_HEAD_CAM_PITCH_DEG
  cam_fovy_deg: float = G1_HEAD_CAM_FOVY_DEG

  # Verified Skill 2 Stage 1 v2 hyperparameters (must match Teacher training!)
  alpha_upper: float = 0.35
  alpha_lower: float = 0.10
  walk_kp_xy: float = 1.9
  max_vx: float = 0.65
  max_wz: float = 0.80
  human_noise_scale: float = 1.0

  # DAgger hyperparameters
  num_envs: int = 64
  num_rounds: int = 80
  rollout_steps: int = 64
  buffer_capacity: int = 65536
  updates_per_round: int = 40
  batch_size: int = 512
  lr: float = 3e-4
  aux_priv_weight: float = 0.5
  beta_start: float = 1.0
  beta_end: float = 0.0
  beta_decay_rounds: int = 25

  # Evaluation & logging
  eval_every: int = 20
  seed: int = 42
  device: str = "cuda:0"
  log_dir: str = "logs/vision_student"
  run_name: str = ""


def _make_skill2_vision_env(cfg: TrainPlaceVisionStudentConfig) -> ManagerBasedRlEnv:
  if cfg.morphmimic_pt_path:
    env_cfg = g1_basket_morphmimic_place_copilot_v1_env_cfg(
      play=False,
      morphmimic_pt_path=cfg.morphmimic_pt_path,
      copilot_enabled=True,
      human_noise_scale=cfg.human_noise_scale,
      speed_scale_range=(cfg.speed_scale_min, cfg.speed_scale_max),
    )
    env_cfg.scene.num_envs = cfg.num_envs
    env_cfg.observations["actor"].enable_corruption = False
  else:
    env_cfg = g1_basket_place_copilot_v1_env_cfg(
      play=False,
      stage1_checkpoint_dir=cfg.stage1_checkpoint_dir,
      copilot_enabled=True,
      human_noise_scale=cfg.human_noise_scale,
    )
    env_cfg.scene.num_envs = cfg.num_envs
    env_cfg.observations["actor"].enable_corruption = False

    act_cfg = env_cfg.actions["body_residual"]
    act_cfg.alpha_upper = cfg.alpha_upper
    act_cfg.alpha_lower = cfg.alpha_lower
    act_cfg.human_cfg.walk_kp_xy = cfg.walk_kp_xy
    act_cfg.human_cfg.max_vx = cfg.max_vx
    act_cfg.human_cfg.max_wz = cfg.max_wz

  if cfg.modality != "blind":
    data_types = (
      ("depth",)
      if cfg.modality == "depth"
      else ("rgb",)
      if cfg.modality == "rgb"
      else ("rgb", "depth")
    )
    cam_cfg = make_g1_head_camera_cfg(
      name=G1_HEAD_CAM_NAME,
      width=cfg.image_size,
      height=cfg.image_size,
      data_types=data_types,
      pitch_deg=cfg.cam_pitch_deg,
      fovy=cfg.cam_fovy_deg,
    )
    env_cfg.scene.sensors = tuple(env_cfg.scene.sensors or ()) + (cam_cfg,)
    add_mount_jitter(env_cfg, cfg.mount_position_m, cfg.mount_angle_deg)
  if cfg.scene_variation:
    add_basket_scene_variation(env_cfg)
  return ManagerBasedRlEnv(cfg=env_cfg, device=cfg.device)


def _get_vision_tensor(
  cam_sensor: CameraSensor | None, cfg: TrainPlaceVisionStudentConfig,
  stream: DepthStream | None = None, reset: torch.Tensor | None = None,
) -> torch.Tensor:
  if cfg.modality == "blind":
    return torch.zeros(
      (cfg.num_envs, 1, cfg.image_size, cfg.image_size),
      dtype=torch.float32,
      device=cfg.device,
    )
  assert cam_sensor is not None
  cam_data = cam_sensor.data
  return build_vision_input(
    modality=cfg.modality,
    rgb_bhw3=cam_data.rgb,
    depth_bhw1=stream.frame(cam_data.depth, reset) if stream and cam_data.depth is not None else cam_data.depth,
    min_depth_m=cfg.min_depth_m,
    max_depth_m=cfg.max_depth_m,
  )


@torch.no_grad()
def _evaluate_place_policy(
  *,
  env: ManagerBasedRlEnv,
  cam_sensor: CameraSensor | None,
  cfg: TrainPlaceVisionStudentConfig,
  mode: str,
  teacher_fn,
  student: Skill1VisionStudent,
  seed: int,
) -> dict[str, float]:
  student.eval()
  obs_dict, _ = env.reset(seed=seed)
  obs = obs_dict["actor"]
  assert isinstance(obs, torch.Tensor)

  action_term = env.action_manager.get_term("body_residual")
  assert isinstance(
    action_term, (ResidualTeleopPlaceBodyAction, ResidualMorphMimicPlaceBodyAction)
  )

  num_envs = cfg.num_envs
  device = cfg.device
  done_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
  fell_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
  drop_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
  min_xy_err = torch.full((num_envs,), float("inf"), device=device)
  place_succ = torch.zeros(num_envs, dtype=torch.bool, device=device)
  retreat_succ = torch.zeros(num_envs, dtype=torch.bool, device=device)
  contact_steps = torch.zeros(num_envs, device=device)
  step_counts = torch.zeros(num_envs, device=device)
  tbl_err_sum = torch.zeros(num_envs, device=device)

  palm_id = env.scene["robot"].site_names.index("right_palm_grasp")
  sensor = env.scene.sensors["robot_table_b_contact"]
  target_xy = torch.tensor(TABLE_B_CENTER_XY, device=device, dtype=torch.float32)

  for _ in range(env.max_episode_length):
    a_teacher = teacher_fn(obs)
    if mode == "teacher":
      actions = a_teacher
    else:
      proprio, priv_gt = split_skill2_teacher_obs(obs)
      img = _get_vision_tensor(cam_sensor, cfg)
      actions, priv_pred = student(img, proprio)
      # priv_gt[:, 6:9] is table_b_center_in_root
      tbl_err_sum = tbl_err_sum + (~done_mask).float() * torch.norm(
        priv_pred[:, 6:9] - priv_gt[:, 6:9], dim=-1
      )

    obs_dict, _rew, terminated, truncated, _extras = env.step(actions)
    obs = obs_dict["actor"]
    assert isinstance(obs, torch.Tensor)
    dones = terminated | truncated

    active = ~done_mask
    if not active.any():
      break

    b_pos = env.scene["basket"].data.root_link_pos_w
    xy_err = torch.norm(b_pos[:, :2] - target_xy.unsqueeze(0), dim=-1)
    dz_b = b_pos[:, 2] - TABLE_B_TOP_Z
    placed_now = action_term.released & (xy_err < 0.15) & (dz_b.abs() < 0.06)

    palm_pos = env.scene["robot"].data.site_pos_w[:, palm_id]
    retreat_delta = palm_pos - action_term.release_palm_pos_w
    retreat_horiz = torch.norm(retreat_delta[:, :2], dim=-1)
    retreated_now = placed_now & (retreat_horiz >= 0.10)

    in_contact = (sensor.data.found > 0).any(dim=-1).float()
    min_xy_err = torch.where(active, torch.minimum(min_xy_err, xy_err), min_xy_err)
    place_succ = place_succ | (active & placed_now)
    retreat_succ = retreat_succ | (active & retreated_now)
    contact_steps = contact_steps + active.float() * in_contact
    step_counts = step_counts + active.float()
    fell_mask = fell_mask | (active & env.termination_manager.get_term("fell_over"))
    drop_mask = drop_mask | (active & env.termination_manager.get_term("basket_dropped"))
    done_mask = done_mask | dones

  safe_steps = step_counts.clamp(min=1.0)
  out = {
    "place_success_rate": float(place_succ.float().mean().item()),
    "retreat_success_rate": float(retreat_succ.float().mean().item()),
    "mean_min_xy_err_m": float(min_xy_err.mean().item()),
    "table_b_contact_rate": float((contact_steps / safe_steps).mean().item()),
    "fell_over_rate": float(fell_mask.float().mean().item()),
    "drop_rate": float(drop_mask.float().mean().item()),
  }
  if mode != "teacher":
    out["table_b_in_root_l2_m"] = float((tbl_err_sum / safe_steps).mean().item())
  return out


def main(cfg: TrainPlaceVisionStudentConfig) -> None:
  torch.manual_seed(cfg.seed)
  run_name = cfg.run_name or f"skill2_{cfg.modality}_{cfg.image_size}px_s{cfg.seed}"
  out_dir = Path(cfg.log_dir) / run_name
  out_dir.mkdir(parents=True, exist_ok=True)
  (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

  env = _make_skill2_vision_env(cfg)
  cam_sensor: CameraSensor | None = None
  if cfg.modality != "blind":
    s = env.scene.sensors[G1_HEAD_CAM_NAME]
    assert isinstance(s, CameraSensor)
    cam_sensor = s

  teacher_fn = _load_rsl_rl_actor(
    cfg.teacher_checkpoint, obs_dim=190, action_dim=29, device=cfg.device
  )

  in_channels = (
    1 if cfg.modality in ("depth", "blind") else 3 if cfg.modality == "rgb" else 4
  )
  student = Skill1VisionStudent(
    in_channels=in_channels,
    image_size=cfg.image_size,
    proprio_dim=SKILL2_STUDENT_PROPRIO_DIM,
    action_dim=29,
    priv_dim=SKILL2_PRIV_DIM,
  ).to(cfg.device)
  optimizer = torch.optim.AdamW(student.parameters(), lr=cfg.lr, weight_decay=1e-4)

  buf = VisionDAggerBuffer(
    capacity=cfg.buffer_capacity,
    channels=in_channels,
    image_size=cfg.image_size,
    proprio_dim=SKILL2_STUDENT_PROPRIO_DIM,
    action_dim=29,
    priv_dim=SKILL2_PRIV_DIM,
    device=cfg.device,
  )

  t0 = time.time()
  print(f"[INFO] Evaluating Skill 2 State Teacher baseline on {cfg.num_envs} envs (seed={cfg.seed})...")
  teacher_metrics = _evaluate_place_policy(
    env=env,
    cam_sensor=cam_sensor,
    cfg=cfg,
    mode="teacher",
    teacher_fn=teacher_fn,
    student=student,
    seed=cfg.seed,
  )
  print(
    f"[TEACHER S2] place={teacher_metrics['place_success_rate']*100:.1f}% "
    f"retreat={teacher_metrics['retreat_success_rate']*100:.1f}% "
    f"min_xy={teacher_metrics['mean_min_xy_err_m']:.3f}m "
    f"tblB_cnt={teacher_metrics['table_b_contact_rate']*100:.2f}% "
    f"fell={teacher_metrics['fell_over_rate']*100:.1f}% "
    f"drop={teacher_metrics['drop_rate']*100:.1f}%"
  )

  obs_dict, _ = env.reset(seed=cfg.seed + 100)
  stream = DepthStream(cfg.depth_noise, cfg.device, cfg.seed) if cfg.depth_noise != DepthNoiseCfg() else None
  reset = None
  obs = obs_dict["actor"]
  assert isinstance(obs, torch.Tensor)

  best_retreat = -1.0
  history: list[dict[str, float]] = []

  for r in range(1, cfg.num_rounds + 1):
    frac = min(1.0, (r - 1) / max(cfg.beta_decay_rounds, 1))
    beta = cfg.beta_start + frac * (cfg.beta_end - cfg.beta_start)

    student.eval()
    with torch.no_grad():
      for _ in range(cfg.rollout_steps):
        proprio, priv_gt = split_skill2_teacher_obs(obs)
        img = _get_vision_tensor(cam_sensor, cfg, stream, reset)
        a_teacher = teacher_fn(obs)

        student.proprio_norm.update(proprio)
        buf.add_batch(img, proprio, a_teacher, priv_gt)

        if beta >= 1.0:
          exec_action = a_teacher
        elif beta <= 0.0:
          exec_action = student.act(img, proprio)
        else:
          a_student = student.act(img, proprio)
          use_teacher = torch.rand(cfg.num_envs, 1, device=cfg.device) < beta
          exec_action = torch.where(use_teacher, a_teacher, a_student)

        obs_dict, _rew, _term, _trunc, _extras = env.step(exec_action)
        reset = _term | _trunc
        obs = obs_dict["actor"]
        assert isinstance(obs, torch.Tensor)

    student.train()
    act_loss_sum = 0.0
    priv_loss_sum = 0.0
    for _ in range(cfg.updates_per_round):
      b_img, b_prop, b_act, b_priv = buf.sample(cfg.batch_size)
      pred_act, pred_priv = student(b_img, b_prop)
      loss_act = F.mse_loss(pred_act, b_act)
      loss_priv = F.mse_loss(pred_priv, b_priv)
      loss = loss_act + cfg.aux_priv_weight * loss_priv

      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
      optimizer.step()

      act_loss_sum += float(loss_act.item())
      priv_loss_sum += float(loss_priv.item())

    avg_act_loss = act_loss_sum / cfg.updates_per_round
    avg_priv_loss = priv_loss_sum / cfg.updates_per_round

    if r == 1 or r % 10 == 0 or r == cfg.num_rounds:
      elapsed = time.time() - t0
      print(
        f"[Round {r:03d}/{cfg.num_rounds}] beta={beta:.2f} buf={buf.size:5d} "
        f"act_mse={avg_act_loss:.4f} priv_mse={avg_priv_loss:.5f} elapsed={elapsed:5.1f}s"
      )

    if r % cfg.eval_every == 0 or r == cfg.num_rounds:
      m = _evaluate_place_policy(
        env=env,
        cam_sensor=cam_sensor,
        cfg=cfg,
        mode="student",
        teacher_fn=teacher_fn,
        student=student,
        seed=cfg.seed,
      )
      m["round"] = float(r)
      m["train_act_mse"] = avg_act_loss
      m["train_priv_mse"] = avg_priv_loss
      history.append(m)
      print(
        f"  --> [EVAL S2 r={r:03d} {cfg.modality}] "
        f"place={m['place_success_rate']*100:.1f}% "
        f"retreat={m['retreat_success_rate']*100:.1f}% "
        f"min_xy={m['mean_min_xy_err_m']:.3f}m "
        f"tblB_cnt={m['table_b_contact_rate']*100:.2f}% "
        f"fell={m['fell_over_rate']*100:.1f}% "
        f"drop={m['drop_rate']*100:.1f}% "
        f"tblB_err={m['table_b_in_root_l2_m']*100:.2f}cm"
      )
      ckpt = {
        "round": r,
        "config": asdict(cfg),
        "model_state_dict": student.state_dict(),
        "metrics": m,
        "teacher_metrics": teacher_metrics,
      }
      torch.save(ckpt, out_dir / "latest.pt")
      if m["retreat_success_rate"] >= best_retreat:
        best_retreat = m["retreat_success_rate"]
        torch.save(ckpt, out_dir / "best.pt")

      obs_dict, _ = env.reset(seed=cfg.seed + 100 + r)
      if stream:
        stream.history.clear()
      obs = obs_dict["actor"]
      assert isinstance(obs, torch.Tensor)

  summary = {
    "modality": cfg.modality,
    "teacher": teacher_metrics,
    "best_student_retreat_success_rate": best_retreat,
    "final_student": history[-1] if history else {},
    "history": history,
  }
  (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
  print(f"\n[DONE] Saved Skill 2 Vision Student checkpoints & summary to {out_dir}")
  env.close()


if __name__ == "__main__":
  main(tyro.cli(TrainPlaceVisionStudentConfig))
