"""Prepare a balanced, left-right symmetric Stage 1 motion dataset for SuperMimic.

Combines:
  1. Few-shot task teleoperation demonstrations (5 clips from ``basket_teleop_rand5``)
     plus their exact XZ-plane left-right mirrors.
  2. Public Unitree G1 29-DoF LAFAN1 walking/turning clips (resampled 30 Hz -> 50 Hz)
     plus their exact XZ-plane left-right mirrors.
  3. Carry-posture locomotion clips synthesized by pairing LAFAN1 lower-body walking
     & turning with steady basket-carry upper-body postures (both right-hand carry
     and mirrored left-hand carry), bridging the gap between natural arm-swing
     locomotion and held-wrist basket transport.

Usage:
  env -u PYTHONPATH uv run python src/supermimic/scripts/prepare_stage1_motions.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

G1_29_JOINT_NAMES: tuple[str, ...] = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
)


def _normalize_quats_wxyz(q: np.ndarray) -> np.ndarray:
  q = q.astype(np.float64, copy=True)
  q = q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12, None)
  for t in range(1, len(q)):
    if np.dot(q[t], q[t - 1]) < 0.0:
      q[t] = -q[t]
  return q


def _compute_world_ang_vel(quats_wxyz: np.ndarray, dt: float) -> np.ndarray:
  dq = np.gradient(quats_wxyz, dt, axis=0)
  aw, ax, ay, az = dq[:, 0], dq[:, 1], dq[:, 2], dq[:, 3]
  bw, bx, by, bz = quats_wxyz[:, 0], -quats_wxyz[:, 1], -quats_wxyz[:, 2], -quats_wxyz[:, 3]
  wx = 2.0 * (aw * bx + ax * bw + ay * bz - az * by)
  wy = 2.0 * (aw * by - ax * bz + ay * bw + az * bx)
  wz = 2.0 * (aw * bz + ax * by - ay * bx + az * bw)
  return np.stack([wx, wy, wz], axis=-1)

# Exact XZ-plane (y -> -y) mirror permutation & sign flips for G1 29-DoF joints.
# Order matches G1_29_JOINT_NAMES:
#   0..5   left leg:  hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll
#   6..11  right leg: hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll
#   12..14 waist:     yaw, roll, pitch
#   15..21 left arm:  sh_pitch, sh_roll, sh_yaw, elbow, wr_roll, wr_pitch, wr_yaw
#   22..28 right arm: sh_pitch, sh_roll, sh_yaw, elbow, wr_roll, wr_pitch, wr_yaw
_MIRROR_PERM = np.array(
  [
    6, 7, 8, 9, 10, 11,
    0, 1, 2, 3, 4, 5,
    12, 13, 14,
    22, 23, 24, 25, 26, 27, 28,
    15, 16, 17, 18, 19, 20, 21,
  ],
  dtype=np.int64,
)
_MIRROR_SIGN = np.array(
  [
    +1, -1, -1, +1, +1, -1,
    +1, -1, -1, +1, +1, -1,
    -1, -1, +1,
    +1, -1, -1, +1, -1, +1, -1,
    +1, -1, -1, +1, -1, +1, -1,
  ],
  dtype=np.float32,
)

# Nominal basket-carry upper-body joint targets (indices 12..28) matching Skill 2's
# carry posture so Stage 1 learns stable walking/turning with a held right wrist.
_CARRY_UPPER_17 = np.array(
  [
    0.00, 0.00, 0.04,  # waist: yaw, roll, pitch
    0.20, 0.25, 0.00, 0.90, 0.00, 0.00, 0.00,  # left arm: neutral ready
    -0.30, -0.18, 0.05, 0.55, 1.45, 0.00, 0.00,  # right arm: pronated carry pose
  ],
  dtype=np.float32,
)


def _slerp_quats_wxyz(q0: np.ndarray, q1: np.ndarray, alpha: np.ndarray) -> np.ndarray:
  """Vectorized SLERP between wxyz unit quaternions ``q0, q1`` with ``alpha`` in [0, 1]."""
  dot = np.sum(q0 * q1, axis=-1, keepdims=True)
  q1 = np.where(dot < 0.0, -q1, q1)
  dot = np.clip(np.abs(dot), 0.0, 1.0)
  a = alpha[:, None]

  # Linear interpolation fallback for very close quaternions
  lin = (1.0 - a) * q0 + a * q1
  lin = lin / np.clip(np.linalg.norm(lin, axis=-1, keepdims=True), 1e-12, None)

  theta = np.arccos(np.clip(dot, 0.0, 0.999999))
  sin_t = np.sin(theta)
  w0 = np.sin((1.0 - a) * theta) / np.clip(sin_t, 1e-8, None)
  w1 = np.sin(a * theta) / np.clip(sin_t, 1e-8, None)
  sph = w0 * q0 + w1 * q1
  sph = sph / np.clip(np.linalg.norm(sph, axis=-1, keepdims=True), 1e-12, None)

  return np.where(dot > 0.9995, lin, sph)


def _resample_lafan_csv(
  csv_path: Path,
  src_fps: float = 30.0,
  dst_fps: float = 50.0,
  max_duration_s: float = 80.0,
  start_s: float = 0.0,
) -> dict[str, np.ndarray]:
  """Load a LAFAN1 G1 29-DoF CSV (30 Hz) and resample cleanly to 50 Hz."""
  arr = np.loadtxt(csv_path, delimiter=",", dtype=np.float64)
  if arr.shape[1] != 36:
    raise ValueError(f"Expected 36 columns in {csv_path}, got {arr.shape[1]}")

  n_src = arr.shape[0]
  t_start = min(start_s, max(0.0, (n_src - 2) / src_fps))
  t_end = min(t_start + max_duration_s, (n_src - 1) / src_fps)
  n_dst = int(round((t_end - t_start) * dst_fps)) + 1
  t_dst = np.linspace(t_start, t_end, n_dst, dtype=np.float64)
  t_src = np.arange(n_src, dtype=np.float64) / src_fps

  pos_src = arr[:, 0:3]
  # LAFAN1 CSV stores quaternions as (qx, qy, qz, qw); convert to wxyz.
  quat_src = _normalize_quats_wxyz(arr[:, [6, 3, 4, 5]])
  jpos_src = arr[:, 7:36]

  # Linear interpolation for positions & joint angles
  pos_dst = np.stack([np.interp(t_dst, t_src, pos_src[:, i]) for i in range(3)], axis=-1)
  jpos_dst = np.stack([np.interp(t_dst, t_src, jpos_src[:, i]) for i in range(29)], axis=-1)

  # SLERP for root quaternions
  idx_f = np.clip(t_dst * src_fps, 0.0, n_src - 1.000001)
  idx0 = np.floor(idx_f).astype(np.int64)
  idx1 = np.minimum(idx0 + 1, n_src - 1)
  alpha = idx_f - idx0
  quat_dst = _normalize_quats_wxyz(_slerp_quats_wxyz(quat_src[idx0], quat_src[idx1], alpha))

  # Zero initial XY translation so clips start near the origin
  pos_dst[:, 0] -= pos_dst[0, 0]
  pos_dst[:, 1] -= pos_dst[0, 1]

  dt = 1.0 / dst_fps
  lin_vel = np.gradient(pos_dst, dt, axis=0)
  ang_vel = _compute_world_ang_vel(quat_dst, dt)
  jvel = np.gradient(jpos_dst, dt, axis=0)

  return {
    "fps": np.array([dst_fps], dtype=np.float64),
    "joint_names": np.array(G1_29_JOINT_NAMES),
    "joint_pos": jpos_dst.astype(np.float32),
    "joint_vel": jvel.astype(np.float32),
    "root_pos_w": pos_dst.astype(np.float32),
    "root_quat_w": quat_dst.astype(np.float32),
    "root_lin_vel_w": lin_vel.astype(np.float32),
    "root_ang_vel_w": ang_vel.astype(np.float32),
  }


def _mirror_clip(clip: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
  """Mirror a G1 29-DoF motion clip across the world XZ plane (y -> -y)."""
  pos = clip["root_pos_w"].copy()
  pos[:, 1] *= -1.0

  # Mirror quaternion across XZ plane: roll(x) -> -x, pitch(y) -> +y, yaw(z) -> -z
  quat = clip["root_quat_w"].copy()
  quat[:, 1] *= -1.0
  quat[:, 3] *= -1.0
  quat = _normalize_quats_wxyz(quat).astype(np.float32)

  lin_vel = clip["root_lin_vel_w"].copy()
  lin_vel[:, 1] *= -1.0

  ang_vel = clip["root_ang_vel_w"].copy()
  ang_vel[:, 0] *= -1.0
  ang_vel[:, 2] *= -1.0

  jpos = clip["joint_pos"][:, _MIRROR_PERM] * _MIRROR_SIGN[None, :]
  jvel = clip["joint_vel"][:, _MIRROR_PERM] * _MIRROR_SIGN[None, :]

  return {
    "fps": clip["fps"].copy(),
    "joint_names": clip["joint_names"].copy(),
    "joint_pos": jpos.astype(np.float32),
    "joint_vel": jvel.astype(np.float32),
    "root_pos_w": pos.astype(np.float32),
    "root_quat_w": quat.astype(np.float32),
    "root_lin_vel_w": lin_vel.astype(np.float32),
    "root_ang_vel_w": ang_vel.astype(np.float32),
  }


def _make_carry_variant(clip: dict[str, np.ndarray], seed: int = 0) -> dict[str, np.ndarray]:
  """Pair lower-body locomotion from ``clip`` with a gentle carry-ready upper body."""
  rng = np.random.default_rng(seed)
  out = {k: v.copy() for k, v in clip.items()}
  t_len = out["joint_pos"].shape[0]
  fps = float(out["fps"].item())
  dt = 1.0 / fps
  t = np.arange(t_len, dtype=np.float32) * dt

  # Smooth low-frequency upper-body variation around the carry posture so the
  # encoder sees realistic wrist-pose diversity while walking & turning.
  upper = np.tile(_CARRY_UPPER_17[None, :], (t_len, 1))
  for j in range(17):
    amp = 0.04 if j < 3 else 0.08
    freq = rng.uniform(0.12, 0.28)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    upper[:, j] += amp * np.sin(2.0 * np.pi * freq * t + phase)
  # Keep right wrist roll near pronated carry (~1.40..1.55 rad)
  upper[:, 14] = np.clip(upper[:, 14], 1.30, 1.55)

  out["joint_pos"][:, 12:29] = upper
  out["joint_vel"][:, 12:29] = np.gradient(upper, dt, axis=0).astype(np.float32)
  return out


def _save_clip(path: Path, clip: dict[str, np.ndarray]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(path, **clip)


def _clip_stats(clip: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  quat = clip["root_quat_w"]
  lin_w = clip["root_lin_vel_w"]
  ang_w = clip["root_ang_vel_w"]
  w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
  yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
  vx = np.cos(yaw) * lin_w[:, 0] + np.sin(yaw) * lin_w[:, 1]
  vy = -np.sin(yaw) * lin_w[:, 0] + np.cos(yaw) * lin_w[:, 1]
  wz = ang_w[:, 2]
  return vx, vy, wz


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--teleop-dir",
    type=Path,
    default=Path("assets/motions/basket_teleop_rand5"),
  )
  parser.add_argument(
    "--lafan-dir",
    type=Path,
    default=Path("../data/motions/lafan1_g1_raw"),
  )
  parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path("assets/motions/stage1_loco_teleop_v2"),
  )
  args = parser.parse_args()

  out_dir: Path = args.output_dir
  out_dir.mkdir(parents=True, exist_ok=True)
  for old in out_dir.glob("*.npz"):
    old.unlink()

  manifest: list[dict[str, object]] = []
  all_vx, all_vy, all_wz = [], [], []

  def register(name: str, category: str, clip: dict[str, np.ndarray]) -> None:
    _save_clip(out_dir / f"{name}.npz", clip)
    vx, vy, wz = _clip_stats(clip)
    all_vx.append(vx)
    all_vy.append(vy)
    all_wz.append(wz)
    dur = len(vx) / float(clip["fps"].item())
    manifest.append(
      {
        "name": name,
        "category": category,
        "frames": int(len(vx)),
        "duration_s": round(dur, 2),
        "vx_p50": round(float(np.percentile(vx, 50)), 3),
        "wz_p5": round(float(np.percentile(wz, 5)), 3),
        "wz_p95": round(float(np.percentile(wz, 95)), 3),
      }
    )

  # 1. Few-shot task teleop demos (5 original + 5 mirrored = ~304 s)
  for p in sorted(args.teleop_dir.glob("*.npz")):
    d = np.load(p)
    clip = {k: d[k] for k in d.files}
    register(f"teleop_{p.stem}", "teleop", clip)
    register(f"teleop_{p.stem}_mir", "teleop_mirror", _mirror_clip(clip))

  # 2. Clean public LAFAN1 walking & turning clips (original + mirrored = ~480 s)
  lafan_specs = [
    ("walk1_subject1.csv", 0.0, 80.0),
    ("walk1_subject2.csv", 0.0, 80.0),
    ("walk3_subject2.csv", 0.0, 80.0),
  ]
  for fname, start_s, dur_s in lafan_specs:
    csv_path = args.lafan_dir / fname
    clip = _resample_lafan_csv(csv_path, start_s=start_s, max_duration_s=dur_s)
    stem = csv_path.stem
    register(f"lafan_{stem}", "lafan_walk", clip)
    register(f"lafan_{stem}_mir", "lafan_walk_mirror", _mirror_clip(clip))

  # 3. Carry-posture locomotion variants (lower-body LAFAN1 + carry upper-body = ~180 s)
  carry_specs = [
    ("walk1_subject1.csv", 80.0, 45.0, 101),
    ("walk1_subject2.csv", 80.0, 45.0, 202),
  ]
  for fname, start_s, dur_s, seed in carry_specs:
    csv_path = args.lafan_dir / fname
    base_clip = _resample_lafan_csv(csv_path, start_s=start_s, max_duration_s=dur_s)
    carry_clip = _make_carry_variant(base_clip, seed=seed)
    stem = csv_path.stem
    register(f"carry_{stem}", "carry_walk", carry_clip)
    register(f"carry_{stem}_mir", "carry_walk_mirror", _mirror_clip(carry_clip))

  vx = np.concatenate(all_vx)
  vy = np.concatenate(all_vy)
  wz = np.concatenate(all_wz)
  summary = {
    "num_clips": len(manifest),
    "total_frames": int(len(vx)),
    "total_duration_s": round(len(vx) / 50.0, 1),
    "vx_mean": round(float(vx.mean()), 4),
    "vx_std": round(float(vx.std()), 4),
    "vx_p50": round(float(np.percentile(vx, 50)), 4),
    "vx_p95": round(float(np.percentile(vx, 95)), 4),
    "vy_mean": round(float(vy.mean()), 4),
    "vy_std": round(float(vy.std()), 4),
    "wz_mean": round(float(wz.mean()), 4),
    "wz_std": round(float(wz.std()), 4),
    "wz_frac_lt_neg05": round(float((wz < -0.5).mean()), 4),
    "wz_frac_gt_pos05": round(float((wz > 0.5).mean()), 4),
    "still_frac": round(
      float(((np.abs(vx) < 0.1) & (np.abs(vy) < 0.1) & (np.abs(wz) < 0.2)).mean()), 4
    ),
    "clips": manifest,
  }
  (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2))
  print(json.dumps({k: v for k, v in summary.items() if k != "clips"}, indent=2))


if __name__ == "__main__":
  main()
