"""Task-agnostic egocentric Vision Student network (L2 Vision Policy).

Maps ``(image, proprio)`` -> ``(residual_action, aux_priv_pred)`` for any
Stage 2 manipulation skill, with built-in running normalization for proprioception.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RunningNormalizer(nn.Module):
  """Online Welford running mean/variance normalizer saved inside checkpoint."""

  def __init__(self, dim: int, eps: float = 1e-6) -> None:
    super().__init__()
    self.register_buffer("mean", torch.zeros(dim))
    self.register_buffer("var", torch.ones(dim))
    self.register_buffer("count", torch.tensor(1e-4))
    self.eps = eps

  @torch.no_grad()
  def update(self, x: torch.Tensor) -> None:
    flat = x.reshape(-1, x.shape[-1])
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


class EgocentricVisionStudent(nn.Module):
  """Lightweight CNN + MLP egocentric Vision Student with auxiliary geometry head."""

  def __init__(
    self,
    *,
    in_channels: int,
    image_size: int = 64,
    proprio_dim: int = 172,
    action_dim: int = 29,
    priv_dim: int = 10,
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
    self, img_bchw: torch.Tensor, proprio: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    v = self.visual_proj(self.cnn(img_bchw))
    p = self.proprio_mlp(self.proprio_norm(proprio))
    fused = torch.cat([v, p], dim=-1)
    h = self.trunk(fused)
    return self.action_head(h), self.aux_priv_head(fused)

  @torch.no_grad()
  def act(self, img_bchw: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
    action, _ = self.forward(img_bchw, proprio)
    return action
