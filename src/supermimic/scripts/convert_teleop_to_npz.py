"""Convert LeRobot v2.1 G1+Dex3-1 teleoperation parquet episodes into SuperMimic .npz clips.

Reconstructs slip-free world-frame root trajectory ``root_pos_w`` from the recorded
lower-body joint angles and ``observation.root_orientation`` via MuJoCo foot-contact
forward-kinematics odometry, and outputs:

1. Standard SuperMimic 29-DoF motion ``.npz`` files (directly loadable by
   ``mjlab`` / ``SuperMimic`` ``MotionLoader``).
2. Optional sidecar ``*_teleop.npz`` files in a separate meta directory holding the
   synchronized VR 3-point commands, Dex3-1 hand switch, and full 43-DoF states for
   Stage 1 teleop conditioning and Stage 2 Residual Copilot training.

Usage (without modifying ``uv.lock``):
  uv run --no-project --with pyarrow --with mujoco --with numpy \\
    python src/supermimic/scripts/convert_teleop_to_npz.py \\
    --dataset-dir ../data/motions/raw/261020/261020/put_items_into_basket \\
    --output-dir ../data/motions/basket_teleop_rand5 \\
    --num-episodes 5 --seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

# Standard 29-DoF G1 body joint order expected by SuperMimic / mjlab.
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
  """Normalize (T, 4) wxyz quaternions and enforce temporal sign continuity."""
  q = q.astype(np.float64, copy=True)
  norms = np.linalg.norm(q, axis=-1, keepdims=True)
  q = q / np.clip(norms, 1e-12, None)
  for t in range(1, len(q)):
    if np.dot(q[t], q[t - 1]) < 0.0:
      q[t] = -q[t]
  return q


def _quat_mul_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
  bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
  return np.stack(
    [
      aw * bw - ax * bx - ay * by - az * bz,
      aw * bx + ax * bw + ay * bz - az * by,
      aw * by - ax * bz + ay * bw + az * bx,
      aw * bz + ax * by - ay * bx + az * bw,
    ],
    axis=-1,
  )


def _quat_conj_wxyz(q: np.ndarray) -> np.ndarray:
  out = q.copy()
  out[..., 1:] *= -1.0
  return out


def _compute_world_ang_vel(quats_wxyz: np.ndarray, dt: float) -> np.ndarray:
  """Compute world-frame angular velocity (T, 3) from wxyz quaternion sequence."""
  # World-frame omega: 2 * (dq/dt) * conj(q) -> vector part.
  dq = np.gradient(quats_wxyz, dt, axis=0)
  omega_q = 2.0 * _quat_mul_wxyz(dq, _quat_conj_wxyz(quats_wxyz))
  return omega_q[:, 1:4]


def _reconstruct_root_pos_fk(
  model: mujoco.MjModel,
  root_quat_w: np.ndarray,
  joint_pos_43: np.ndarray,
  state_names: list[str],
  sole_radius: float = 0.005,
  support_temp: float = 0.005,
) -> tuple[np.ndarray, np.ndarray]:
  """Reconstruct world-frame pelvis position via smooth dual-foot FK odometry.

  Returns:
    root_pos_w: (T, 3) pelvis world position with lowest foot sole at z = 0.
    min_foot_z: (T,) residual lowest-foot height check (should be ~0.0).
  """
  data = mujoco.MjData(model)

  # Map dataset 43 joint columns to MuJoCo qpos indices.
  qpos_indices = []
  col_indices = []
  for col_i, jname in enumerate(state_names):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    if jid >= 0:
      qpos_indices.append(int(model.jnt_qposadr[jid]))
      col_indices.append(col_i)
  qpos_indices_arr = np.asarray(qpos_indices, dtype=np.int64)
  col_indices_arr = np.asarray(col_indices, dtype=np.int64)

  left_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
  right_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
  left_geoms = [
    g for g in range(model.ngeom)
    if model.geom_bodyid[g] == left_bid and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
  ]
  right_geoms = [
    g for g in range(model.ngeom)
    if model.geom_bodyid[g] == right_bid and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
  ]
  if not left_geoms or not right_geoms:
    raise RuntimeError("Could not locate foot contact spheres on ankle_roll_link bodies.")

  num_frames = len(root_quat_w)
  left_xy = np.zeros((num_frames, 2), dtype=np.float64)
  right_xy = np.zeros((num_frames, 2), dtype=np.float64)
  left_min_z = np.zeros(num_frames, dtype=np.float64)
  right_min_z = np.zeros(num_frames, dtype=np.float64)

  for t in range(num_frames):
    data.qpos[:] = 0.0
    data.qpos[3:7] = root_quat_w[t]
    data.qpos[qpos_indices_arr] = joint_pos_43[t, col_indices_arr]
    mujoco.mj_forward(model, data)

    l_pts = data.geom_xpos[left_geoms]
    r_pts = data.geom_xpos[right_geoms]
    left_xy[t] = l_pts[:, :2].mean(axis=0)
    right_xy[t] = r_pts[:, :2].mean(axis=0)
    left_min_z[t] = l_pts[:, 2].min() - sole_radius
    right_min_z[t] = r_pts[:, 2].min() - sole_radius

  root_pos_w = np.zeros((num_frames, 3), dtype=np.float64)
  root_pos_w[:, 2] = -np.minimum(left_min_z, right_min_z)

  for t in range(1, num_frames):
    # Smoothly weight whichever foot is lower (planted on the ground).
    z_diff = np.clip((right_min_z[t] - left_min_z[t]) / support_temp, -30.0, 30.0)
    w_left = 1.0 / (1.0 + np.exp(-z_diff))
    w_right = 1.0 - w_left
    d_left = left_xy[t] - left_xy[t - 1]
    d_right = right_xy[t] - right_xy[t - 1]
    root_pos_w[t, :2] = root_pos_w[t - 1, :2] - (w_left * d_left + w_right * d_right)

  # Sanity check: min sole z after placing pelvis at root_pos_w[:, 2].
  min_foot_z = np.minimum(left_min_z, right_min_z) + root_pos_w[:, 2]
  return root_pos_w, min_foot_z


def convert_episode(
  parquet_path: Path,
  state_names: list[str],
  fps: float,
  model: mujoco.MjModel,
  out_motion_path: Path,
  out_meta_path: Path,
) -> dict[str, float | int | str]:
  table = pq.read_table(parquet_path)
  obs_state = np.stack(table["observation.state"].to_pylist()).astype(np.float64)
  root_quat_w = _normalize_quats_wxyz(
    np.stack(table["observation.root_orientation"].to_pylist())
  )

  # Map 43-DoF state to exact 29-DoF SuperMimic joint order.
  name_to_idx = {name: i for i, name in enumerate(state_names)}
  idx_29 = [name_to_idx[name] for name in G1_29_JOINT_NAMES]
  joint_pos_29 = obs_state[:, idx_29]

  dt = 1.0 / fps
  root_pos_w, min_foot_z = _reconstruct_root_pos_fk(
    model, root_quat_w, obs_state, state_names
  )
  joint_vel_29 = np.gradient(joint_pos_29, dt, axis=0)
  root_lin_vel_w = np.gradient(root_pos_w, dt, axis=0)
  root_ang_vel_w = _compute_world_ang_vel(root_quat_w, dt)

  out_motion_path.parent.mkdir(parents=True, exist_ok=True)
  np.savez(
    out_motion_path,
    fps=np.array([fps], dtype=np.float64),
    joint_names=np.array(G1_29_JOINT_NAMES),
    joint_pos=joint_pos_29.astype(np.float32),
    joint_vel=joint_vel_29.astype(np.float32),
    root_pos_w=root_pos_w.astype(np.float32),
    root_quat_w=root_quat_w.astype(np.float32),
    root_lin_vel_w=root_lin_vel_w.astype(np.float32),
    root_ang_vel_w=root_ang_vel_w.astype(np.float32),
  )

  # Save synchronized teleop signals in sidecar meta directory.
  meta_payload: dict[str, np.ndarray] = {
    "fps": np.array([fps], dtype=np.float64),
    "joint_names_43": np.array(state_names),
    "joint_pos_43": obs_state.astype(np.float32),
  }
  if "action.wbc" in table.column_names:
    meta_payload["action_wbc_43"] = np.stack(
      table["action.wbc"].to_pylist()
    ).astype(np.float32)
  if "observation.eef_state" in table.column_names:
    meta_payload["eef_state"] = np.stack(
      table["observation.eef_state"].to_pylist()
    ).astype(np.float32)
  if "teleop.vr_3pt_position" in table.column_names:
    meta_payload["vr_3pt_position"] = np.stack(
      table["teleop.vr_3pt_position"].to_pylist()
    ).astype(np.float32)
  if "teleop.vr_3pt_orientation" in table.column_names:
    meta_payload["vr_3pt_orientation"] = np.stack(
      table["teleop.vr_3pt_orientation"].to_pylist()
    ).astype(np.float32)
  if "teleop.right_hand_joints" in table.column_names:
    rh = np.stack(table["teleop.right_hand_joints"].to_pylist()).astype(np.float32)
    meta_payload["teleop_right_hand_joints"] = rh
    # Binary closure switch derived from right index/middle finger commands.
    meta_payload["teleop_right_hand_switch"] = (
      np.linalg.norm(rh, axis=-1) > 0.5
    ).astype(np.float32)

  out_meta_path.parent.mkdir(parents=True, exist_ok=True)
  np.savez(out_meta_path, **meta_payload)

  xy_disp = float(np.linalg.norm(root_pos_w[-1, :2] - root_pos_w[0, :2]))
  path_len = float(np.sum(np.linalg.norm(np.diff(root_pos_w[:, :2], axis=0), axis=-1)))
  max_lin_vel = float(np.linalg.norm(root_lin_vel_w, axis=-1).max())
  max_jvel = float(np.abs(joint_vel_29).max())
  finite_ok = bool(
    np.isfinite(root_pos_w).all()
    and np.isfinite(root_quat_w).all()
    and np.isfinite(joint_pos_29).all()
    and np.isfinite(joint_vel_29).all()
    and np.isfinite(root_lin_vel_w).all()
    and np.isfinite(root_ang_vel_w).all()
  )
  return {
    "episode": parquet_path.stem,
    "frames": len(obs_state),
    "duration_s": round(len(obs_state) / fps, 2),
    "root_z_min": round(float(root_pos_w[:, 2].min()), 4),
    "root_z_max": round(float(root_pos_w[:, 2].max()), 4),
    "sole_z_err": round(float(np.abs(min_foot_z).max()), 6),
    "xy_disp_m": round(xy_disp, 3),
    "xy_path_m": round(path_len, 3),
    "max_lin_vel": round(max_lin_vel, 3),
    "max_jvel": round(max_jvel, 3),
    "finite_ok": finite_ok,
  }


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Convert sampled LeRobot G1+Dex3-1 teleop episodes to SuperMimic .npz."
  )
  parser.add_argument(
    "--dataset-dir",
    type=Path,
    required=True,
    help="Path to LeRobot dataset root containing meta/info.json and data/chunk-*/.",
  )
  parser.add_argument(
    "--output-dir",
    type=Path,
    required=True,
    help="Output directory for standard SuperMimic .npz motion files.",
  )
  parser.add_argument(
    "--meta-dir",
    type=Path,
    default=None,
    help="Output directory for paired teleop metadata .npz files (default: <output-dir>_meta).",
  )
  parser.add_argument(
    "--g1-xml",
    type=Path,
    default=Path(__file__).resolve().parents[3] / "assets/g1_dex3/g1_29dof_with_hand.xml",
    help="Path to G1+Dex3-1 MJCF XML.",
  )
  parser.add_argument(
    "--num-episodes",
    type=int,
    default=5,
    help="Number of episodes to randomly sample (ignored if --episodes is given).",
  )
  parser.add_argument(
    "--seed",
    type=int,
    default=42,
    help="Random seed for sampling episodes.",
  )
  parser.add_argument(
    "--episodes",
    type=int,
    nargs="*",
    default=None,
    help="Explicit episode indices to convert instead of random sampling.",
  )
  args = parser.parse_args()

  meta_dir = args.meta_dir or args.output_dir.parent / f"{args.output_dir.name}_meta"
  info = json.loads((args.dataset_dir / "meta/info.json").read_text())
  fps = float(info["fps"])
  state_names: list[str] = list(info["features"]["observation.state"]["names"])

  all_parquets = sorted((args.dataset_dir / "data").glob("chunk-*/episode_*.parquet"))
  if not all_parquets:
    raise FileNotFoundError(f"No episode_*.parquet found under {args.dataset_dir / 'data'}")

  if args.episodes:
    chosen = [all_parquets[i] for i in args.episodes]
  else:
    rng = np.random.default_rng(args.seed)
    idx = sorted(
      rng.choice(len(all_parquets), size=min(args.num_episodes, len(all_parquets)), replace=False).tolist()
    )
    chosen = [all_parquets[i] for i in idx]

  model = mujoco.MjModel.from_xml_path(str(args.g1_xml))
  print(f"Dataset: {args.dataset_dir} (total={len(all_parquets)}, fps={fps})")
  print(f"Sampled {len(chosen)} episodes (seed={args.seed}): {[p.stem for p in chosen]}")

  summaries = []
  for pq_path in chosen:
    out_motion = args.output_dir / f"{pq_path.stem}.npz"
    out_meta = meta_dir / f"{pq_path.stem}_teleop.npz"
    summary = convert_episode(pq_path, state_names, fps, model, out_motion, out_meta)
    summaries.append(summary)
    print(
      f"  {summary['episode']}: frames={summary['frames']} ({summary['duration_s']}s), "
      f"root_z=[{summary['root_z_min']}, {summary['root_z_max']}], "
      f"xy_disp={summary['xy_disp_m']}m, xy_path={summary['xy_path_m']}m, "
      f"max_v={summary['max_lin_vel']}m/s, max_dq={summary['max_jvel']}rad/s, "
      f"finite={summary['finite_ok']}"
    )

  manifest = {
    "dataset_dir": str(args.dataset_dir),
    "seed": args.seed,
    "episodes": summaries,
  }
  (meta_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
  print(f"Saved motion clips to: {args.output_dir}")
  print(f"Saved teleop metadata to: {meta_dir}")


if __name__ == "__main__":
  main()
