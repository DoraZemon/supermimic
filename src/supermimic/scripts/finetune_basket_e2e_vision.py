"""E2E Joint Online DAgger fine-tuning for Skill 1 + Skill 2 Egocentric Vision Students.

Fine-tunes pretrained single-skill Vision Students directly inside the continuous
zero-reset E2E environment (Table A grasp -> corridor transit + 90 deg turn -> Table B
place & two-step retreat) to eliminate handoff and corridor-to-Table-B distribution shift.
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
from supermimic.scripts.eval_basket_e2e_vision_copilot import (
  _eval_mode,
  _load_vision_student,
)
from supermimic.scripts.train_basket_vision_student import VisionDAggerBuffer
from supermimic.tasks.basket.e2e_copilot import (
  ResidualTeleopE2EBodyAction,
  g1_basket_e2e_copilot_v1_env_cfg,
)
from supermimic.tasks.basket.egocentric import (
  G1_HEAD_CAM_FOVY_DEG,
  G1_HEAD_CAM_NAME,
  G1_HEAD_CAM_PITCH_DEG,
  make_g1_head_camera_cfg,
)
from supermimic.tasks.basket.vision_student import (
  SKILL1_PRIV_DIM,
  SKILL1_STUDENT_PROPRIO_DIM,
  SKILL2_PRIV_DIM,
  SKILL2_STUDENT_PROPRIO_DIM,
  build_vision_input,
  split_skill1_teacher_obs,
  split_skill2_teacher_obs,
)


@dataclass
class FinetuneE2EVisionConfig:
  stage1_checkpoint_dir: str = "checkpoints/stage1_bimanual_teleop_v2"
  skill1_teacher: str = "checkpoints/skill1_stage1v2_a060/model_1399.pt"
  skill2_teacher: str = "checkpoints/skill2_stage1v2/model_1399.pt"
  skill1_vision_init: str = "logs/vision_student/skill1_depth_64px_s42/best.pt"
  skill2_vision_init: str = "logs/vision_student/skill2_depth_64px_s42/best.pt"

  num_envs: int = 32
  human_noise_scale: float = 1.0
  train_episode_length_s: float = 24.0
  eval_episode_length_s: float = 30.0

  # E2E Joint DAgger hyperparameters
  num_rounds: int = 32
  rollout_steps: int = 250
  buffer_capacity: int = 49152
  updates_per_round: int = 30
  batch_size: int = 256
  lr_s1: float = 1e-4
  lr_s2: float = 1.5e-4
  aux_priv_weight: float = 0.5
  beta_start: float = 0.25
  beta_end: float = 0.0
  beta_decay_rounds: int = 10

  eval_every: int = 8
  seed: int = 42
  device: str = "cuda:0"
  log_dir: str = "logs/vision_student/e2e_joint_depth_64px_s42"


def _make_e2e_env(
  cfg: FinetuneE2EVisionConfig,
  *,
  episode_length_s: float,
  image_size: int,
  need_rgb: bool,
) -> ManagerBasedRlEnv:
  env_cfg = g1_basket_e2e_copilot_v1_env_cfg(
    stage1_checkpoint_dir=cfg.stage1_checkpoint_dir,
    copilot_enabled=True,
    human_noise_scale=cfg.human_noise_scale,
    episode_length_s=episode_length_s,
    transit_upper_scale=0.50,
  )
  env_cfg.scene.num_envs = cfg.num_envs
  act_cfg = env_cfg.actions["body_residual"]
  act_cfg.skill1_alpha_upper = 0.60
  act_cfg.skill1_human_cfg.standoff_offset_y = 0.42
  act_cfg.skill1_human_cfg.walk_kp_xy = 1.9
  act_cfg.skill2_human_cfg.walk_kp_xy = 1.9
  act_cfg.skill1_human_cfg.max_vx = 0.65
  act_cfg.skill2_human_cfg.max_vx = 0.65
  act_cfg.skill1_human_cfg.max_wz = 0.80
  act_cfg.skill2_human_cfg.max_wz = 0.80

  data_types = ("rgb", "depth") if need_rgb else ("depth",)
  cam_cfg = make_g1_head_camera_cfg(
    name=G1_HEAD_CAM_NAME,
    width=image_size,
    height=image_size,
    data_types=data_types,
    pitch_deg=G1_HEAD_CAM_PITCH_DEG,
    fovy=G1_HEAD_CAM_FOVY_DEG,
  )
  env_cfg.scene.sensors = tuple(env_cfg.scene.sensors or ()) + (cam_cfg,)
  return ManagerBasedRlEnv(cfg=env_cfg, device=cfg.device)


def _train_steps(
  net: torch.nn.Module,
  opt: torch.optim.Optimizer,
  buf: VisionDAggerBuffer,
  *,
  updates: int,
  batch_size: int,
  aux_weight: float,
) -> tuple[float, float]:
  if buf.size < batch_size:
    return float("nan"), float("nan")
  net.train()
  act_sum = 0.0
  priv_sum = 0.0
  for _ in range(updates):
    b_img, b_prop, b_act, b_priv = buf.sample(batch_size)
    pred_act, pred_priv = net(b_img, b_prop)
    loss_act = F.mse_loss(pred_act, b_act)
    loss_priv = F.mse_loss(pred_priv, b_priv)
    loss = loss_act + aux_weight * loss_priv

    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
    opt.step()

    act_sum += float(loss_act.item())
    priv_sum += float(loss_priv.item())
  return act_sum / updates, priv_sum / updates


def main(cfg: FinetuneE2EVisionConfig) -> None:
  torch.manual_seed(cfg.seed)
  out_dir = Path(cfg.log_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

  t_s1 = _load_rsl_rl_actor(cfg.skill1_teacher, obs_dim=182, action_dim=29, device=cfg.device)
  t_s2 = _load_rsl_rl_actor(cfg.skill2_teacher, obs_dim=190, action_dim=29, device=cfg.device)

  s1_ckpt_raw = torch.load(cfg.skill1_vision_init, map_location=cfg.device, weights_only=False)
  s2_ckpt_raw = torch.load(cfg.skill2_vision_init, map_location=cfg.device, weights_only=False)

  v_s1 = _load_vision_student(
    cfg.skill1_vision_init,
    proprio_dim=SKILL1_STUDENT_PROPRIO_DIM,
    priv_dim=SKILL1_PRIV_DIM,
    device=cfg.device,
  )
  v_s2 = _load_vision_student(
    cfg.skill2_vision_init,
    proprio_dim=SKILL2_STUDENT_PROPRIO_DIM,
    priv_dim=SKILL2_PRIV_DIM,
    device=cfg.device,
  )
  s1_net, s1_mod, s1_size, s1_min_d, s1_max_d = v_s1
  s2_net, s2_mod, s2_size, s2_min_d, s2_max_d = v_s2
  assert s1_size == s2_size
  need_rgb = s1_mod in ("rgb", "rgbd") or s2_mod in ("rgb", "rgbd")

  opt_s1 = torch.optim.AdamW(s1_net.parameters(), lr=cfg.lr_s1, weight_decay=1e-4)
  opt_s2 = torch.optim.AdamW(s2_net.parameters(), lr=cfg.lr_s2, weight_decay=1e-4)

  buf_s1 = VisionDAggerBuffer(
    capacity=cfg.buffer_capacity,
    channels=s1_net.in_channels,
    image_size=s1_size,
    proprio_dim=SKILL1_STUDENT_PROPRIO_DIM,
    action_dim=29,
    priv_dim=SKILL1_PRIV_DIM,
    device=cfg.device,
  )
  buf_s2 = VisionDAggerBuffer(
    capacity=cfg.buffer_capacity,
    channels=s2_net.in_channels,
    image_size=s2_size,
    proprio_dim=SKILL2_STUDENT_PROPRIO_DIM,
    action_dim=29,
    priv_dim=SKILL2_PRIV_DIM,
    device=cfg.device,
  )

  env = _make_e2e_env(
    cfg,
    episode_length_s=cfg.eval_episode_length_s,
    image_size=s1_size,
    need_rgb=need_rgb,
  )
  cam = env.scene.sensors[G1_HEAD_CAM_NAME]
  assert isinstance(cam, CameraSensor)
  action_term = env.action_manager.get_term("body_residual")
  assert isinstance(action_term, ResidualTeleopE2EBodyAction)

  t0 = time.time()
  print(f"[INFO] Evaluating initial E2E Vision Student (round 0, {cfg.num_envs} envs, seed={cfg.seed})...")
  m0 = _eval_mode(
    env=env,
    cam_sensor=cam,
    mode="vision",
    t_s1=t_s1,
    t_s2=t_s2,
    v_s1=v_s1,
    v_s2=v_s2,
    seed=cfg.seed,
    device=cfg.device,
  )
  print(
    f"  --> [EVAL r=000] Lift={m0['lift_succ']*100:.1f}% HO={m0['handoff_succ']*100:.1f}% "
    f"EnterS2={m0['enter_s2_succ']*100:.1f}% Place={m0['place_succ']*100:.1f}% "
    f"Retr={m0['retreat_succ']*100:.1f}% MinXY={m0['min_xy']:.4f}m "
    f"TblB={m0['tbl_b_cnt']*100:.2f}% Fell={m0['fell']*100:.1f}% Drop={m0['drop']*100:.1f}%"
  )

  best_retr = m0["retreat_succ"]
  history: list[dict[str, float]] = [{"round": 0.0, **m0}]

  # Training rollout uses continuous episodes
  obs_dict, _ = env.reset(seed=cfg.seed + 100)
  obs_s1 = obs_dict["skill1_actor"]
  obs_s2 = obs_dict["skill2_actor"]
  assert isinstance(obs_s1, torch.Tensor) and isinstance(obs_s2, torch.Tensor)

  for r in range(1, cfg.num_rounds + 1):
    frac = min(1.0, (r - 1) / max(cfg.beta_decay_rounds, 1))
    beta = cfg.beta_start + frac * (cfg.beta_end - cfg.beta_start)

    s1_net.eval()
    s2_net.eval()
    with torch.no_grad():
      for _ in range(cfg.rollout_steps):
        is_post = action_term.is_post_handoff
        is_s2 = action_term.is_skill2
        in_p0 = ~is_post

        cam_data = cam.data
        p1, priv1 = split_skill1_teacher_obs(obs_s1)
        p2, priv2 = split_skill2_teacher_obs(obs_s2)

        img1 = build_vision_input(
          modality=s1_mod,
          rgb_bhw3=cam_data.rgb,
          depth_bhw1=cam_data.depth,
          min_depth_m=s1_min_d,
          max_depth_m=s1_max_d,
        )
        img2 = build_vision_input(
          modality=s2_mod,
          rgb_bhw3=cam_data.rgb,
          depth_bhw1=cam_data.depth,
          min_depth_m=s2_min_d,
          max_depth_m=s2_max_d,
        )

        a1_t = t_s1(obs_s1)
        a2_t = t_s2(obs_s2)
        a1_s = s1_net.act(img1, p1)
        a2_s = s2_net.act(img2, p2)

        # Collect Phase 0 (Skill 1) transitions; 2x weight near handoff latch
        if in_p0.any():
          idx0 = torch.nonzero(in_p0, as_tuple=False).flatten()
          buf_s1.add_batch(img1[idx0], p1[idx0], a1_t[idx0], priv1[idx0])
          near_ho = in_p0 & action_term.grasp_latched
          if near_ho.any():
            idx_ho = torch.nonzero(near_ho, as_tuple=False).flatten()
            buf_s1.add_batch(img1[idx_ho], p1[idx_ho], a1_t[idx_ho], priv1[idx_ho])

        # Collect Phase 2 (Skill 2) transitions after real corridor transit
        if is_s2.any():
          idx2 = torch.nonzero(is_s2, as_tuple=False).flatten()
          buf_s2.add_batch(img2[idx2], p2[idx2], a2_t[idx2], priv2[idx2])

        if beta > 0.0:
          use_t = torch.rand(cfg.num_envs, 1, device=cfg.device) < beta
          a1_exec = torch.where(use_t, a1_t, a1_s)
          a2_exec = torch.where(use_t, a2_t, a2_s)
        else:
          a1_exec = a1_s
          a2_exec = a2_s

        actions = torch.where(is_post.unsqueeze(-1), a2_exec, a1_exec)
        obs_dict, _rew, _term, _trunc, _extras = env.step(actions)
        obs_s1 = obs_dict["skill1_actor"]
        obs_s2 = obs_dict["skill2_actor"]
        assert isinstance(obs_s1, torch.Tensor) and isinstance(obs_s2, torch.Tensor)

    s1_act_l, s1_priv_l = _train_steps(
      s1_net,
      opt_s1,
      buf_s1,
      updates=cfg.updates_per_round,
      batch_size=cfg.batch_size,
      aux_weight=cfg.aux_priv_weight,
    )
    s2_act_l, s2_priv_l = _train_steps(
      s2_net,
      opt_s2,
      buf_s2,
      updates=cfg.updates_per_round,
      batch_size=cfg.batch_size,
      aux_weight=cfg.aux_priv_weight,
    )

    if r == 1 or r % 4 == 0 or r == cfg.num_rounds:
      elapsed = time.time() - t0
      print(
        f"[Round {r:02d}/{cfg.num_rounds}] beta={beta:.2f} "
        f"buf1={buf_s1.size:5d} s1_mse={s1_act_l:.4f} | "
        f"buf2={buf_s2.size:5d} s2_mse={s2_act_l:.4f} | elapsed={elapsed:5.1f}s"
      )

    if r % cfg.eval_every == 0 or r == cfg.num_rounds:
      s1_net.eval()
      s2_net.eval()
      m = _eval_mode(
        env=env,
        cam_sensor=cam,
        mode="vision",
        t_s1=t_s1,
        t_s2=t_s2,
        v_s1=v_s1,
        v_s2=v_s2,
        seed=cfg.seed,
        device=cfg.device,
      )
      history.append({"round": float(r), **m})
      print(
        f"  --> [EVAL r={r:03d}] Lift={m['lift_succ']*100:.1f}% HO={m['handoff_succ']*100:.1f}% "
        f"EnterS2={m['enter_s2_succ']*100:.1f}% Place={m['place_succ']*100:.1f}% "
        f"Retr={m['retreat_succ']*100:.1f}% MinXY={m['min_xy']:.4f}m "
        f"TblB={m['tbl_b_cnt']*100:.2f}% Fell={m['fell']*100:.1f}% Drop={m['drop']*100:.1f}%"
      )

      s1_save = {
        "round": r,
        "config": s1_ckpt_raw["config"],
        "model_state_dict": s1_net.state_dict(),
        "e2e_metrics": m,
      }
      s2_save = {
        "round": r,
        "config": s2_ckpt_raw["config"],
        "model_state_dict": s2_net.state_dict(),
        "e2e_metrics": m,
      }
      torch.save(s1_save, out_dir / "skill1_latest.pt")
      torch.save(s2_save, out_dir / "skill2_latest.pt")
      if m["retreat_succ"] >= best_retr:
        best_retr = m["retreat_succ"]
        torch.save(s1_save, out_dir / "skill1_best.pt")
        torch.save(s2_save, out_dir / "skill2_best.pt")

      obs_dict, _ = env.reset(seed=cfg.seed + 100 + r)
      obs_s1 = obs_dict["skill1_actor"]
      obs_s2 = obs_dict["skill2_actor"]
      assert isinstance(obs_s1, torch.Tensor) and isinstance(obs_s2, torch.Tensor)

  summary = {
    "best_e2e_retreat_succ": best_retr,
    "initial_metrics": m0,
    "final_metrics": history[-1],
    "history": history,
  }
  (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
  print(f"\n[DONE] Saved E2E fine-tuned Vision Students to {out_dir} (best RetrSuc={best_retr*100:.1f}%)")
  env.close()


if __name__ == "__main__":
  main(tyro.cli(FinetuneE2EVisionConfig))
