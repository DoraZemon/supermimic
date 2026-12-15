"""Egocentric Vision Student policy for Stage 2 Skill 1 (Basket Grasp Copilot).

Replaces the 10-D privileged object observations in ``SuperMimic-Basket-Copilot-V1``
(``handle_pos_in_palm``, ``handle_pos_in_root``, ``handle_axis_in_palm``, ``basket_height``)
with head-mounted D435i egocentric images (``depth`` or ``rgbd``), while keeping
proprioception, human teleop command, Stage 1 base action, gripper state, and last action.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn

VisionModality = Literal["depth", "rgbd", "rgb", "blind"]

# Slice indices inside the 182-D ``SuperMimic-Basket-Copilot-V1`` actor observation:
#   [0:92]    projected_gravity(3), base_ang_vel(3), joint_pos(43), joint_vel(43)
#   [92:102]  PRIVILEGED: handle_pos_in_palm(3), handle_pos_in_root(3),
#                         handle_axis_in_palm(3), basket_height(1)
#   [102:182] human_teleop_goal(21), base_action(29), gripper_state(1), actions(29)
SKILL1_PRIV_START: int = 92
SKILL1_PRIV_END: int = 102
SKILL1_PRIV_DIM: int = SKILL1_PRIV_END - SKILL1_PRIV_START
SKILL1_STUDENT_PROPRIO_DIM: int = 182 - SKILL1_PRIV_DIM  # 172

# Slice indices inside the 190-D ``SuperMimic-Basket-Place-Copilot-V1`` actor observation:
#   [0:92]    projected_gravity(3), base_ang_vel(3), joint_pos(43), joint_vel(43)
#   [92:110]  PRIVILEGED (18D): handle_pos_in_palm(3), handle_axis_in_palm(3),
#             table_b_center_in_root(3), basket_to_table_b_in_root(3),
#             basket_height_table_b(1), release_retreat_state(5)
#   [110:190] human_teleop_goal(21), base_action(29), gripper_state(1), actions(29)
SKILL2_PRIV_START: int = 92
SKILL2_PRIV_END: int = 110
SKILL2_PRIV_DIM: int = SKILL2_PRIV_END - SKILL2_PRIV_START
SKILL2_STUDENT_PROPRIO_DIM: int = 190 - SKILL2_PRIV_DIM  # 172


def split_skill1_teacher_obs(obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Split 182-D Skill 1 Teacher obs into ``(student_proprio_172, priv_10)``."""
  if obs.shape[-1] != 182:
    raise ValueError(f"Expected 182-D Skill 1 actor obs, got shape {tuple(obs.shape)}")
  proprio = torch.cat([obs[..., :SKILL1_PRIV_START], obs[..., SKILL1_PRIV_END:]], dim=-1)
  priv = obs[..., SKILL1_PRIV_START:SKILL1_PRIV_END]
  return proprio, priv


def split_skill2_teacher_obs(obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Split 190-D Skill 2 Teacher obs into ``(student_proprio_172, priv_18)``."""
  if obs.shape[-1] != 190:
    raise ValueError(f"Expected 190-D Skill 2 actor obs, got shape {tuple(obs.shape)}")
  proprio = torch.cat([obs[..., :SKILL2_PRIV_START], obs[..., SKILL2_PRIV_END:]], dim=-1)
  priv = obs[..., SKILL2_PRIV_START:SKILL2_PRIV_END]
  return proprio, priv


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

  def __post_init__(self):
    if self.delay_frames not in (0, 1, 2):
      raise ValueError("delay_frames must be 0, 1 or 2")
    if min(self.noise_std_m, self.blind_range_m) < 0 or not (
      0 <= self.hole_prob <= 1 and 0 <= self.edge_hole_prob <= 1
    ):
      raise ValueError("Invalid depth noise configuration")


class DepthStream:
  """Corrupt raw metric frames once, before both skills normalize the same image."""

  def __init__(self, cfg: DepthNoiseCfg, device: str, seed: int):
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
      valid &= ~(edge & (torch.rand(depth.shape, device=depth.device, generator=self.rng) < cfg.edge_hole_prob))
    if cfg.hole_prob:
      valid &= torch.rand(depth.shape, device=depth.device, generator=self.rng) >= cfg.hole_prob
    if cfg.noise_std_m:
      depth = depth + cfg.noise_std_m * torch.randn(depth.shape, device=depth.device, generator=self.rng)
    frame = torch.where(valid, depth, 0.0)
    if not cfg.delay_frames:
      return frame
    if not self.history:
      self.history = [frame.clone() for _ in range(cfg.delay_frames)]
    elif reset is not None:
      self.history = [torch.where(reset[:, None, None, None], frame, past) for past in self.history]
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
  raise ValueError(f"Unsupported vision modality: {modality}")


class RunningNormalizer(nn.Module):
  """Running mean/std normalizer for proprioception vectors."""

  def __init__(self, dim: int, eps: float = 1e-5) -> None:
    super().__init__()
    self.eps = eps
    self.register_buffer("mean", torch.zeros(dim))
    self.register_buffer("var", torch.ones(dim))
    self.register_buffer("count", torch.tensor(1e-4))

  @torch.no_grad()
  def update(self, x: torch.Tensor) -> None:
    flat = x.reshape(-1, x.shape[-1]).float()
    batch_count = flat.shape[0]
    if batch_count == 0:
      return
    batch_mean = flat.mean(dim=0)
    batch_var = flat.var(dim=0, unbiased=False)
    delta = batch_mean - self.mean
    total_count = self.count + batch_count
    new_mean = self.mean + delta * (batch_count / total_count)
    m_a = self.var * self.count
    m_b = batch_var * batch_count
    m2 = m_a + m_b + (delta**2) * (self.count * batch_count / total_count)
    self.mean.copy_(new_mean)
    self.var.copy_(m2 / total_count)
    self.count.copy_(total_count)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return (x - self.mean) / torch.sqrt(self.var + self.eps)


class Skill1VisionStudent(nn.Module):
  """Lightweight CNN + MLP egocentric Vision Student with auxiliary state head."""

  def __init__(
    self,
    *,
    in_channels: int,
    image_size: int = 64,
    proprio_dim: int = SKILL1_STUDENT_PROPRIO_DIM,
    action_dim: int = 29,
    priv_dim: int = SKILL1_PRIV_DIM,
    visual_feat_dim: int = 128,
    proprio_feat_dim: int = 128,
  ) -> None:
    super().__init__()
    self.in_channels = in_channels
    self.image_size = image_size
    self.proprio_dim = proprio_dim
    self.action_dim = action_dim
    self.priv_dim = priv_dim

    self.proprio_norm = RunningNormalizer(proprio_dim)

    self.cnn = nn.Sequential(
      nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
      nn.ELU(),
      nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
      nn.ELU(),
      nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
      nn.ELU(),
      nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
      nn.ELU(),
      nn.Flatten(),
    )
    with torch.no_grad():
      dummy = torch.zeros(1, in_channels, image_size, image_size)
      cnn_flat_dim = int(self.cnn(dummy).shape[-1])

    self.visual_proj = nn.Sequential(
      nn.Linear(cnn_flat_dim, visual_feat_dim),
      nn.LayerNorm(visual_feat_dim),
      nn.ELU(),
    )

    self.proprio_mlp = nn.Sequential(
      nn.Linear(proprio_dim, 256),
      nn.ELU(),
      nn.Linear(256, proprio_feat_dim),
      nn.LayerNorm(proprio_feat_dim),
      nn.ELU(),
    )

    fused_dim = visual_feat_dim + proprio_feat_dim
    self.trunk = nn.Sequential(
      nn.Linear(fused_dim, 256),
      nn.ELU(),
      nn.Linear(256, 256),
      nn.ELU(),
    )
    self.action_head = nn.Linear(256, action_dim)
    self.aux_priv_head = nn.Linear(fused_dim, priv_dim)

  def forward(
    self, img: torch.Tensor, proprio: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    v_feat = self.visual_proj(self.cnn(img))
    p_feat = self.proprio_mlp(self.proprio_norm(proprio))
    fused = torch.cat([v_feat, p_feat], dim=-1)
    h = self.trunk(fused)
    return self.action_head(h), self.aux_priv_head(fused)

  @torch.no_grad()
  def act(self, img: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
    action, _ = self.forward(img, proprio)
    return action
