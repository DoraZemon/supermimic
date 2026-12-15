"""Egocentric head-mounted RGB-D camera helpers for Unitree G1 basket Copilot tasks.

Models the head-mounted Intel RealSense D435i on Unitree G1 attached to ``robot/torso_link``
(since ``head_link`` is rigidly welded to ``torso_link`` in ``g1_29dof_with_hand.xml``).

Default extrinsics match the official Unitree G1 D435i mount:
  - ``parent_body``: ``"robot/torso_link"``
  - ``pos``: ``(0.090, 0.0, 0.43)`` (m, in ``torso_link`` frame; shifted forward from 0.058 to clear ``head_link`` brow mesh)
  - ``pitch_deg``: ``47.6`` deg downward tilt (official URDF ``d435_joint`` pitch ~0.8308 rad)
  - ``fovy_deg``: ``58.0`` deg vertical FOV (D435i depth/RGB typical vertical FOV)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.sensor import CameraSensorCfg
from mjlab.sensor.camera_sensor import CameraDataType
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

G1_HEAD_CAM_NAME: str = "head_d435i"
G1_HEAD_CAM_PARENT_BODY: str = "robot/torso_link"
G1_HEAD_CAM_POS: tuple[float, float, float] = (0.090, 0.0, 0.43)
G1_HEAD_CAM_PITCH_DEG: float = 47.6
G1_HEAD_CAM_FOVY_DEG: float = 58.0


@requires_model_fields('cam_pos', 'cam_quat')
def jitter_head_mount(env, env_ids, position_m: float, angle_deg: float) -> None:
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  cam = env.scene.sensors[G1_HEAD_CAM_NAME].camera_idx
  n = len(env_ids)
  xyz = torch.empty(n, 3, device=env.device).uniform_(-position_m, position_m)
  angle = math.radians(angle_deg)
  rpy = torch.empty_like(xyz).uniform_(-angle, angle)
  env.sim.model.cam_pos[env_ids, cam] = env.sim.get_default_field('cam_pos')[cam] + xyz
  q = env.sim.get_default_field('cam_quat')[cam].expand(n, 4)
  env.sim.model.cam_quat[env_ids, cam] = quat_mul(q, quat_from_euler_xyz(*rpy.unbind(-1)))


def add_mount_jitter(env_cfg, position_m: float, angle_deg: float) -> None:
  if position_m < 0 or angle_deg < 0:
    raise ValueError('Mount perturbation limits must be nonnegative')
  if position_m or angle_deg:
    env_cfg.events['camera_mount'] = EventTermCfg(
      func=jitter_head_mount, mode='reset',
      params={'position_m': position_m, 'angle_deg': angle_deg},
    )


def _rotmat_to_quat_wxyz(r: np.ndarray) -> tuple[float, float, float, float]:
  """Convert a 3x3 proper rotation matrix to a unit quaternion ``(w, x, y, z)``."""
  trace = float(r[0, 0] + r[1, 1] + r[2, 2])
  if trace > 0.0:
    s = 2.0 * math.sqrt(trace + 1.0)
    w = 0.25 * s
    x = (r[2, 1] - r[1, 2]) / s
    y = (r[0, 2] - r[2, 0]) / s
    z = (r[1, 0] - r[0, 1]) / s
  elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
    s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
    w = (r[2, 1] - r[1, 2]) / s
    x = 0.25 * s
    y = (r[0, 1] + r[1, 0]) / s
    z = (r[0, 2] + r[2, 0]) / s
  elif r[1, 1] > r[2, 2]:
    s = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
    w = (r[0, 2] - r[2, 0]) / s
    x = (r[0, 1] + r[1, 0]) / s
    y = 0.25 * s
    z = (r[1, 2] + r[2, 1]) / s
  else:
    s = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
    w = (r[1, 0] - r[0, 1]) / s
    x = (r[0, 2] + r[2, 0]) / s
    y = (r[1, 2] + r[2, 1]) / s
    z = 0.25 * s
  norm = math.sqrt(w * w + x * x + y * y + z * z)
  return (w / norm, x / norm, y / norm, z / norm)


def head_camera_quat_from_pitch(
  pitch_deg: float = G1_HEAD_CAM_PITCH_DEG,
) -> tuple[float, float, float, float]:
  """Compute MuJoCo camera quaternion ``(w, x, y, z)`` in ``torso_link`` frame.

  In MuJoCo camera coordinates:
    - ``-Z`` is the optical axis (forward look direction)
    - ``+X`` points to image right (robot right = ``-Y_torso``)
    - ``+Y`` points to image up

  With ``pitch_deg > 0`` tilting downward from ``+X_torso`` toward ``-Z_torso``:
    - ``-Z_cam = (cos(p), 0, -sin(p))``  => ``Z_cam = (-cos(p), 0, sin(p))``
    - ``+X_cam = (0, -1, 0)``
    - ``+Y_cam = Z_cam x X_cam = (sin(p), 0, cos(p))``
  """
  p = math.radians(pitch_deg)
  cp, sp = math.cos(p), math.sin(p)
  x_cam = np.array([0.0, -1.0, 0.0], dtype=np.float64)
  y_cam = np.array([sp, 0.0, cp], dtype=np.float64)
  z_cam = np.array([-cp, 0.0, sp], dtype=np.float64)
  rot = np.column_stack([x_cam, y_cam, z_cam])
  return _rotmat_to_quat_wxyz(rot)


def make_g1_head_camera_cfg(
  *,
  name: str = G1_HEAD_CAM_NAME,
  width: int = 160,
  height: int = 120,
  data_types: tuple[CameraDataType, ...] = ("rgb", "depth"),
  pos: tuple[float, float, float] = G1_HEAD_CAM_POS,
  pitch_deg: float = G1_HEAD_CAM_PITCH_DEG,
  fovy: float = G1_HEAD_CAM_FOVY_DEG,
  use_textures: bool = True,
  use_shadows: bool = False,
  enabled_geom_groups: tuple[int, ...] = (0, 1, 2),
) -> CameraSensorCfg:
  """Create a ``CameraSensorCfg`` for G1's head-mounted egocentric D435i camera."""
  return CameraSensorCfg(
    name=name,
    parent_body=G1_HEAD_CAM_PARENT_BODY,
    pos=pos,
    quat=head_camera_quat_from_pitch(pitch_deg),
    fovy=fovy,
    width=width,
    height=height,
    data_types=data_types,
    use_textures=use_textures,
    use_shadows=use_shadows,
    enabled_geom_groups=enabled_geom_groups,
  )


@dataclass(frozen=True)
class EgocentricSegGroups:
  """MuJoCo geom ID sets for quantitative egocentric visibility/occlusion analysis."""

  handle_geom_ids: tuple[int, ...]
  basket_all_geom_ids: tuple[int, ...]
  table_a_geom_ids: tuple[int, ...]
  table_b_geom_ids: tuple[int, ...]
  right_arm_hand_geom_ids: tuple[int, ...]


def resolve_segmentation_groups(mj_model: mujoco.MjModel) -> EgocentricSegGroups:
  """Group MuJoCo geom IDs by semantic object/body for segmentation masks."""
  handle_ids: list[int] = []
  basket_all_ids: list[int] = []
  table_a_ids: list[int] = []
  table_b_ids: list[int] = []
  right_arm_ids: list[int] = []

  for gid in range(mj_model.ngeom):
    gname = mj_model.geom(gid).name or ""
    bid = int(mj_model.geom_bodyid[gid])
    bname = mj_model.body(bid).name or ""
    full = f"{bname}/{gname}".lower()

    if "basket/" in full or bname.lower().startswith("basket"):
      basket_all_ids.append(gid)
      if "handle" in gname.lower():
        handle_ids.append(gid)
    elif "table_a" in full:
      table_a_ids.append(gid)
    elif "table_b" in full:
      table_b_ids.append(gid)
    elif "right_" in bname.lower() and any(
      tok in bname.lower() for tok in ("hand", "wrist", "elbow", "shoulder")
    ):
      right_arm_ids.append(gid)

  return EgocentricSegGroups(
    handle_geom_ids=tuple(handle_ids),
    basket_all_geom_ids=tuple(basket_all_ids),
    table_a_geom_ids=tuple(table_a_ids),
    table_b_geom_ids=tuple(table_b_ids),
    right_arm_hand_geom_ids=tuple(right_arm_ids),
  )
