"""Online DAgger distillation: State Teacher -> Head Egocentric Vision Student (Skill 1).

Trains a lightweight CNN + MLP Vision Student on ``SuperMimic-Basket-Copilot-V1``
using the verified State Teacher (``model_1399.pt``) while replacing the 10-D privileged
basket observations with head-mounted D435i egocentric images (``depth`` or ``rgbd``).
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
from supermimic.tasks.basket.copilot import ResidualTeleopBodyAction
from supermimic.tasks.basket.copilot_env_cfg import g1_basket_copilot_v1_env_cfg
from supermimic.tasks.basket.egocentric import (
  G1_HEAD_CAM_FOVY_DEG,
  G1_HEAD_CAM_NAME,
  G1_HEAD_CAM_PITCH_DEG,
  add_mount_jitter,
  make_g1_head_camera_cfg,
)
from supermimic.tasks.basket.mdp import add_basket_scene_variation
from supermimic.tasks.basket.morphmimic_copilot import (
  ResidualMorphMimicBodyAction,
  g1_basket_morphmimic_copilot_v1_env_cfg,
)
from supermimic.tasks.basket.vision_student import (
  SKILL1_PRIV_DIM,
  SKILL1_STUDENT_PROPRIO_DIM,
  DepthNoiseCfg,
  DepthStream,
  Skill1VisionStudent,
  VisionModality,
  build_vision_input,
  split_skill1_teacher_obs,
)


@dataclass
class TrainVisionStudentConfig:
  stage1_checkpoint_dir: str = "checkpoints/stage1_bimanual_teleop_v2"
  morphmimic_pt_path: str | None = None
  """If set, use frozen MorphMimic v0.1 (`motion`) base instead of Stage 1 v2."""
  teacher_checkpoint: str = "checkpoints/skill1_stage1v2_a060/model_1399.pt"
  eval_min_lift_m: float = 0.08
  """Lift threshold (m) used for evaluation & best-checkpoint selection."""
  modality: VisionModality = "rgbd"
  """Visual input modality: 'depth', 'rgbd', or 'rgb'."""
  image_size: int = 64
  min_depth_m: float = 0.15
  max_depth_m: float = 1.50
  # Sim2Real depth augmentation used during DAgger rollouts only.
  depth_noise: DepthNoiseCfg = DepthNoiseCfg()
  mount_position_m: float = 0.0
  mount_angle_deg: float = 0.0
  scene_variation: bool = False
  speed_scale_min: float = 1.0
  speed_scale_max: float = 1.0
  cam_pitch_deg: float = G1_HEAD_CAM_PITCH_DEG
  cam_fovy_deg: float = G1_HEAD_CAM_FOVY_DEG

  # Verified Skill 1 Stage 1 v2 hyperparameters (must match Teacher training!)
  alpha_upper: float = 0.60
  alpha_lower: float = 0.10
  standoff_offset_y: float = 0.42
  walk_kp_xy: float = 2.0
  max_vx: float = 0.65
  max_wz: float = 0.80
  human_noise_scale: float = 1.0

  # DAgger hyperparameters
  num_envs: int = 64
  num_rounds: int = 60
  rollout_steps: int = 64
  buffer_capacity: int = 65536
  updates_per_round: int = 40
  batch_size: int = 512
  lr: float = 3e-4
  aux_priv_weight: float = 0.5
  beta_start: float = 1.0
  beta_end: float = 0.0
  beta_decay_rounds: int = 20

  # Evaluation & logging
  eval_every: int = 15
  seed: int = 42
  device: str = "cuda:0"
  log_dir: str = "logs/vision_student"
  run_name: str = ""


class VisionDAggerBuffer:
  """GPU ring buffer storing compact float16 images + float32 proprio/targets."""

  def __init__(
    self,
    capacity: int,
    channels: int,
    image_size: int,
    proprio_dim: int,
    action_dim: int,
    priv_dim: int,
    device: str,
  ) -> None:
    self.capacity = capacity
    self.device = device
    self.imgs = torch.zeros(
      (capacity, channels, image_size, image_size), dtype=torch.float16, device=device
    )
    self.proprio = torch.zeros((capacity, proprio_dim), dtype=torch.float32, device=device)
    self.actions = torch.zeros((capacity, action_dim), dtype=torch.float32, device=device)
    self.priv = torch.zeros((capacity, priv_dim), dtype=torch.float32, device=device)
    self.ptr = 0
    self.size = 0

  def add_batch(
    self,
    img: torch.Tensor,
    proprio: torch.Tensor,
    action: torch.Tensor,
    priv: torch.Tensor,
  ) -> None:
    n = img.shape[0]
    if n >= self.capacity:
      self.imgs.copy_(img[-self.capacity :].half())
      self.proprio.copy_(proprio[-self.capacity :])
      self.actions.copy_(action[-self.capacity :])
      self.priv.copy_(priv[-self.capacity :])
      self.ptr = 0
      self.size = self.capacity
      return

    end = self.ptr + n
    if end <= self.capacity:
      self.imgs[self.ptr : end].copy_(img.half())
      self.proprio[self.ptr : end].copy_(proprio)
      self.actions[self.ptr : end].copy_(action)
      self.priv[self.ptr : end].copy_(priv)
    else:
      first = self.capacity - self.ptr
      second = n - first
      self.imgs[self.ptr :].copy_(img[:first].half())
      self.proprio[self.ptr :].copy_(proprio[:first])
      self.actions[self.ptr :].copy_(action[:first])
      self.priv[self.ptr :].copy_(priv[:first])
      self.imgs[:second].copy_(img[first:].half())
      self.proprio[:second].copy_(proprio[first:])
      self.actions[:second].copy_(action[first:])
      self.priv[:second].copy_(priv[first:])

    self.ptr = end % self.capacity
    self.size = min(self.size + n, self.capacity)

  def sample(
    self, batch_size: int
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = torch.randint(0, self.size, (batch_size,), device=self.device)
    return (
      self.imgs[idx].float(),
      self.proprio[idx],
      self.actions[idx],
      self.priv[idx],
    )


def _make_skill1_vision_env(cfg: TrainVisionStudentConfig) -> ManagerBasedRlEnv:
  if cfg.morphmimic_pt_path:
    env_cfg = g1_basket_morphmimic_copilot_v1_env_cfg(
      play=False,
      morphmimic_pt_path=cfg.morphmimic_pt_path,
      copilot_enabled=True,
      human_noise_scale=cfg.human_noise_scale,
      speed_scale_range=(cfg.speed_scale_min, cfg.speed_scale_max),
    )
    env_cfg.scene.num_envs = cfg.num_envs
    env_cfg.observations["actor"].enable_corruption = False
  else:
    env_cfg = g1_basket_copilot_v1_env_cfg(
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
    act_cfg.human_cfg.standoff_offset_y = cfg.standoff_offset_y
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
  cam_sensor: CameraSensor | None, cfg: TrainVisionStudentConfig,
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
def _evaluate_policy(
  *,
  env: ManagerBasedRlEnv,
  cam_sensor: CameraSensor | None,
  cfg: TrainVisionStudentConfig,
  mode: str,
  teacher_fn,
  student: Skill1VisionStudent,
  seed: int,
) -> dict[str, float]:
  """Run one full episode evaluation for either 'teacher' or 'student'."""
  student.eval()
  obs_dict, _ = env.reset(seed=seed)
  obs = obs_dict["actor"]
  assert isinstance(obs, torch.Tensor)

  action_term = env.action_manager.get_term("body_residual")
  assert isinstance(action_term, (ResidualTeleopBodyAction, ResidualMorphMimicBodyAction))

  num_envs = cfg.num_envs
  device = cfg.device
  done_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
  fell_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
  min_dist = torch.full((num_envs,), float("inf"), device=device)
  max_lift = torch.zeros(num_envs, device=device)
  lift_succ = torch.zeros(num_envs, dtype=torch.bool, device=device)
  contact_steps = torch.zeros(num_envs, device=device)
  step_counts = torch.zeros(num_envs, device=device)
  action_mse_sum = torch.zeros(num_envs, device=device)
  priv_err_sum = torch.zeros(num_envs, device=device)

  palm_id = env.scene["robot"].site_names.index("right_palm_grasp")
  handle_id = env.scene["basket"].site_names.index("basket_handle_center")
  sensor = env.scene.sensors["robot_table_a_contact"]

  for _ in range(env.max_episode_length):
    a_teacher = teacher_fn(obs)
    if mode == "teacher":
      actions = a_teacher
    else:
      proprio, priv_gt = split_skill1_teacher_obs(obs)
      img = _get_vision_tensor(cam_sensor, cfg)
      actions, priv_pred = student(img, proprio)
      action_mse_sum = action_mse_sum + (~done_mask).float() * ((actions - a_teacher) ** 2).mean(
        dim=-1
      )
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
    succ = (lift_h >= cfg.eval_min_lift_m) & (dist < 0.08)
    in_contact = (sensor.data.found > 0).any(dim=-1).float()

    min_dist = torch.where(active, torch.minimum(min_dist, dist), min_dist)
    max_lift = torch.where(active, torch.maximum(max_lift, lift_h), max_lift)
    lift_succ = lift_succ | (active & succ)
    contact_steps = contact_steps + active.float() * in_contact
    step_counts = step_counts + active.float()
    fell_mask = fell_mask | (active & env.termination_manager.get_term("fell_over"))
    done_mask = done_mask | dones

  safe_steps = step_counts.clamp(min=1.0)
  out = {
    "lift_success_rate": float(lift_succ.float().mean().item()),
    "mean_max_lift_m": float(max_lift.mean().item()),
    "mean_min_palm_dist_m": float(min_dist.mean().item()),
    "table_contact_rate": float((contact_steps / safe_steps).mean().item()),
    "fell_over_rate": float(fell_mask.float().mean().item()),
  }
  if mode != "teacher":
    out["action_mse"] = float((action_mse_sum / safe_steps).mean().item())
    out["handle_in_palm_l2_m"] = float((priv_err_sum / safe_steps).mean().item())
  return out


def main(cfg: TrainVisionStudentConfig) -> None:
  torch.manual_seed(cfg.seed)
  run_name = cfg.run_name or f"skill1_{cfg.modality}_{cfg.image_size}px_s{cfg.seed}"
  out_dir = Path(cfg.log_dir) / run_name
  out_dir.mkdir(parents=True, exist_ok=True)
  (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

  env = _make_skill1_vision_env(cfg)
  cam_sensor: CameraSensor | None = None
  if cfg.modality != "blind":
    s = env.scene.sensors[G1_HEAD_CAM_NAME]
    assert isinstance(s, CameraSensor)
    cam_sensor = s

  teacher_fn = _load_rsl_rl_actor(
    cfg.teacher_checkpoint, obs_dim=182, action_dim=29, device=cfg.device
  )

  in_channels = (
    1 if cfg.modality in ("depth", "blind") else 3 if cfg.modality == "rgb" else 4
  )
  student = Skill1VisionStudent(
    in_channels=in_channels,
    image_size=cfg.image_size,
    proprio_dim=SKILL1_STUDENT_PROPRIO_DIM,
    action_dim=29,
    priv_dim=SKILL1_PRIV_DIM,
  ).to(cfg.device)
  optimizer = torch.optim.AdamW(student.parameters(), lr=cfg.lr, weight_decay=1e-4)

  buf = VisionDAggerBuffer(
    capacity=cfg.buffer_capacity,
    channels=in_channels,
    image_size=cfg.image_size,
    proprio_dim=SKILL1_STUDENT_PROPRIO_DIM,
    action_dim=29,
    priv_dim=SKILL1_PRIV_DIM,
    device=cfg.device,
  )

  t0 = time.time()
  print(f"[INFO] Evaluating State Teacher baseline on {cfg.num_envs} envs (seed={cfg.seed})...")
  teacher_metrics = _evaluate_policy(
    env=env,
    cam_sensor=cam_sensor,
    cfg=cfg,
    mode="teacher",
    teacher_fn=teacher_fn,
    student=student,
    seed=cfg.seed,
  )
  print(
    f"[TEACHER] lift_succ={teacher_metrics['lift_success_rate']*100:.1f}% "
    f"max_lift={teacher_metrics['mean_max_lift_m']:.3f}m "
    f"min_dist={teacher_metrics['mean_min_palm_dist_m']:.3f}m "
    f"tbl_cnt={teacher_metrics['table_contact_rate']*100:.2f}% "
    f"fell={teacher_metrics['fell_over_rate']*100:.1f}%"
  )

  obs_dict, _ = env.reset(seed=cfg.seed + 100)
  stream = DepthStream(cfg.depth_noise, cfg.device, cfg.seed) if cfg.depth_noise != DepthNoiseCfg() else None
  reset = None
  obs = obs_dict["actor"]
  assert isinstance(obs, torch.Tensor)

  best_lift = -1.0
  history: list[dict[str, float]] = []

  for r in range(1, cfg.num_rounds + 1):
    frac = min(1.0, (r - 1) / max(cfg.beta_decay_rounds, 1))
    beta = cfg.beta_start + frac * (cfg.beta_end - cfg.beta_start)

    student.eval()
    with torch.no_grad():
      for _ in range(cfg.rollout_steps):
        proprio, priv_gt = split_skill1_teacher_obs(obs)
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
          use_teacher = (torch.rand(cfg.num_envs, 1, device=cfg.device) < beta)
          exec_action = torch.where(use_teacher, a_teacher, a_student)

        obs_dict, _rew, _term, _trunc, _extras = env.step(exec_action)
        reset = _term | _trunc
        obs = obs_dict["actor"]
        assert isinstance(obs, torch.Tensor)

    # Supervised DAgger updates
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

    if r == 1 or r % 5 == 0 or r == cfg.num_rounds:
      elapsed = time.time() - t0
      print(
        f"[Round {r:03d}/{cfg.num_rounds}] beta={beta:.2f} buf={buf.size:5d} "
        f"act_mse={avg_act_loss:.4f} priv_mse={avg_priv_loss:.5f} elapsed={elapsed:5.1f}s"
      )

    if r % cfg.eval_every == 0 or r == cfg.num_rounds:
      m = _evaluate_policy(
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
        f"  --> [EVAL r={r:03d} {cfg.modality}] "
        f"lift_succ={m['lift_success_rate']*100:.1f}% "
        f"max_lift={m['mean_max_lift_m']:.3f}m "
        f"min_dist={m['mean_min_palm_dist_m']:.3f}m "
        f"tbl_cnt={m['table_contact_rate']*100:.2f}% "
        f"fell={m['fell_over_rate']*100:.1f}% "
        f"hdl_err={m['handle_in_palm_l2_m']*100:.2f}cm"
      )
      ckpt = {
        "round": r,
        "config": asdict(cfg),
        "model_state_dict": student.state_dict(),
        "metrics": m,
        "teacher_metrics": teacher_metrics,
      }
      torch.save(ckpt, out_dir / "latest.pt")
      if m["lift_success_rate"] >= best_lift:
        best_lift = m["lift_success_rate"]
        torch.save(ckpt, out_dir / "best.pt")

      # Re-seed training rollout after eval reset
      obs_dict, _ = env.reset(seed=cfg.seed + 100 + r)
      if stream:
        stream.history.clear()
      obs = obs_dict["actor"]
      assert isinstance(obs, torch.Tensor)

  summary = {
    "modality": cfg.modality,
    "teacher": teacher_metrics,
    "best_student_lift_success_rate": best_lift,
    "final_student": history[-1] if history else {},
    "history": history,
  }
  (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
  print(f"\n[DONE] Saved Vision Student checkpoints & summary to {out_dir}")
  env.close()


if __name__ == "__main__":
  main(tyro.cli(TrainVisionStudentConfig))
