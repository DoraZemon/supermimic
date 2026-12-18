"""Task-agnostic egocentric camera & depth stream primitives (L1/L2 Perception).

Provides head-mounted D435i camera configuration, extrinsic mount jitter,
raw depth normalization, and synthetic D435i depth stream corruption (noise,
random/edge holes, near blind range, frame delay) reusable across any G1 task.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch

if TYPE_CHECKING:
  from mjlab.sensor import CameraSensorCfg
  from mjlab.sensor.camera_sensor import CameraDataType

VisionModality = Literal["depth", "rgbd", "rgb", "blind"]

G1_HEAD_CAM_NAME: str = "head_d435i"
G1_HEAD_CAM_PARENT_BODY: str = "robot/torso_link"
G1_HEAD_CAM_POS: tuple[float, float, float] = (0.090, 0.0, 0.43)
G1_HEAD_CAM_PITCH_DEG: float = 47.6
G1_HEAD_CAM_FOVY_DEG: float = 58.0


def jitter_head_mount(env, env_ids, position_m: float, angle_deg: float) -> None:
  """Randomize head camera mount extrinsics per episode for Sim2Real robustness."""
  from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  cam = env.scene.sensors[G1_HEAD_CAM_NAME].camera_idx
  n = len(env_ids)
  xyz = torch.empty(n, 3, device=env.device).uniform_(-position_m, position_m)
  angle = math.radians(angle_deg)
  rpy = torch.empty_like(xyz).uniform_(-angle, angle)
  env.sim.model.cam_pos[env_ids, cam] = env.sim.get_default_field("cam_pos")[cam] + xyz
  q = env.sim.get_default_field("cam_quat")[cam].expand(n, 4)
  env.sim.model.cam_quat[env_ids, cam] = quat_mul(q, quat_from_euler_xyz(*rpy.unbind(-1)))


def add_mount_jitter(env_cfg, position_m: float, angle_deg: float) -> None:
  """Attach per-reset head camera extrinsic jitter event to an env cfg."""
  if position_m < 0 or angle_deg < 0:
    raise ValueError("Mount perturbation limits must be nonnegative")
  if position_m or angle_deg:
    from mjlab.managers.event_manager import EventTermCfg, requires_model_fields

    env_cfg.events["camera_mount"] = EventTermCfg(
      func=requires_model_fields("cam_pos", "cam_quat")(jitter_head_mount),
      mode="reset",
      params={"position_m": position_m, "angle_deg": angle_deg},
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
  """Compute MuJoCo camera quaternion ``(w, x, y, z)`` in ``torso_link`` frame."""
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
  from mjlab.sensor import CameraSensorCfg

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


def preprocess_depth(
  depth_bhw1: torch.Tensor,
  min_depth_m: float = 0.15,
  max_depth_m: float = 1.50,
) -> torch.Tensor:
  """Normalize raw depth ``(B, H, W, 1)`` in meters to ``(B, 1, H, W)`` in ``[0, 1]``."""
  d = depth_bhw1.permute(0, 3, 1, 2).float()
  valid = torch.isfinite(d) & (d > 1e-4)
  d = torch.where(valid, d, torch.full_like(d, max_depth_m))
  d = torch.clamp(d, min=min_depth_m, max=max_depth_m)
  return (d - min_depth_m) / max(max_depth_m - min_depth_m, 1e-6)


def preprocess_rgb(rgb_bhw3: torch.Tensor) -> torch.Tensor:
  """Normalize ``uint8`` RGB ``(B, H, W, 3)`` to ``(B, 3, H, W)`` float in ``[0, 1]``."""
  return rgb_bhw3.permute(0, 3, 1, 2).float() / 255.0


@dataclass(frozen=True)
class DepthNoiseCfg:
  """Synthetic depth stress settings in sensor units (not a measured calibration)."""

  noise_std_m: float = 0.0
  hole_prob: float = 0.0
  edge_hole_prob: float = 0.0
  blind_range_m: float = 0.0
  delay_frames: int = 0

  def __post_init__(self) -> None:
    if self.delay_frames not in (0, 1, 2):
      raise ValueError("delay_frames must be 0, 1 or 2")
    if min(self.noise_std_m, self.blind_range_m) < 0 or not (
      0 <= self.hole_prob <= 1 and 0 <= self.edge_hole_prob <= 1
    ):
      raise ValueError("Invalid depth noise configuration")


class DepthStream:
  """Corrupt raw metric depth frames once, before downstream skills normalize them."""

  def __init__(self, cfg: DepthNoiseCfg, device: str, seed: int) -> None:
    self.cfg = cfg
    self.rng = torch.Generator(device=device).manual_seed(seed)
    self.history: list[torch.Tensor] = []

  def frame(self, depth: torch.Tensor, reset: torch.Tensor | None = None) -> torch.Tensor:
    cfg = self.cfg
    valid = torch.isfinite(depth) & (depth > max(cfg.blind_range_m, 0.0001))
    if cfg.edge_hole_prob:
      edge = torch.zeros_like(valid)
      edge[:, 1:] |= (depth[:, 1:] - depth[:, :-1]).abs() > 0.05
      edge[:, :, 1:] |= (depth[:, :, 1:] - depth[:, :, :-1]).abs() > 0.05
      valid &= ~(
        edge
        & (torch.rand(depth.shape, device=depth.device, generator=self.rng) < cfg.edge_hole_prob)
      )
    if cfg.hole_prob:
      valid &= torch.rand(depth.shape, device=depth.device, generator=self.rng) >= cfg.hole_prob
    if cfg.noise_std_m:
      depth = depth + cfg.noise_std_m * torch.randn(
        depth.shape, device=depth.device, generator=self.rng
      )
    frame = torch.where(valid, depth, 0.0)
    if not cfg.delay_frames:
      return frame
    if not self.history:
      self.history = [frame.clone() for _ in range(cfg.delay_frames)]
    elif reset is not None:
      self.history = [
        torch.where(reset[:, None, None, None], frame, past) for past in self.history
      ]
    self.history.append(frame)
    return self.history.pop(0)


def build_vision_input(
  *,
  modality: VisionModality,
  rgb_bhw3: torch.Tensor | None,
  depth_bhw1: torch.Tensor | None,
  min_depth_m: float = 0.15,
  max_depth_m: float = 1.50,
) -> torch.Tensor:
  """Pack camera sensor outputs into ``(B, C, H, W)`` float32 tensor."""
  if modality == "blind":
    raise ValueError("build_vision_input should not be called for 'blind' modality; use zeros.")
  if modality == "depth":
    assert depth_bhw1 is not None
    return preprocess_depth(depth_bhw1, min_depth_m=min_depth_m, max_depth_m=max_depth_m)
  if modality == "rgb":
    assert rgb_bhw3 is not None
    return preprocess_rgb(rgb_bhw3)
  if modality == "rgbd":
    assert rgb_bhw3 is not None and depth_bhw1 is not None
    return torch.cat(
      [
        preprocess_rgb(rgb_bhw3),
        preprocess_depth(depth_bhw1, min_depth_m=min_depth_m, max_depth_m=max_depth_m),
      ],
      dim=1,
    )
  raise ValueError(f"Unknown modality: {modality}")
