"""Task-agnostic Copilot control primitives (L1 Core).

Contains reusable residual gating, EMA filtering, one-way dwell latching, and
frame-axis orientation reconstruction that do not depend on any specific object,
table, or manipulation task.
"""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_from_matrix


def compute_linear_spatial_gate(
  distance: torch.Tensor,
  dist_on: float,
  dist_off: float,
  force_on: torch.Tensor | None = None,
) -> torch.Tensor:
  """Compute smooth linear spatial activation gate in ``[0, 1]``.

  Returns ``1.0`` when ``distance <= dist_on``, ``0.0`` when ``distance >= dist_off``,
  and linearly interpolates in between.  If ``force_on`` is provided, active entries
  are forced to ``1.0`` (e.g., while an object is latched in hand).
  """
  span = dist_off - dist_on
  if span > 1e-6:
    gate = torch.clamp((dist_off - distance) / span, 0.0, 1.0)
  else:
    gate = (distance <= dist_off).float()
  if force_on is not None:
    gate = torch.where(force_on, torch.ones_like(gate), gate)
  return gate


def compose_residual_action(
  base_action: torch.Tensor,
  raw_residual: torch.Tensor,
  gate: torch.Tensor,
  alpha: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Combine frozen base action with bounded, spatially gated copilot residual.

  Formula: ``total = base_action + gate * alpha * tanh(raw_residual)``.
  Returns ``(total_action, residual_action)``.
  """
  if gate.ndim == raw_residual.ndim - 1:
    gate = gate.unsqueeze(-1)
  if alpha.ndim == raw_residual.ndim - 1:
    alpha = alpha.unsqueeze(0)
  residual = gate * alpha * torch.tanh(raw_residual)
  return base_action + residual, residual


def quat_from_axis_in_frame(
  frame_quat_w: torch.Tensor,
  axis_in_frame: torch.Tensor,
) -> torch.Tensor:
  """Reconstruct a right-handed upright-biased world quaternion from a predicted local axis.

  Maps ``axis_in_frame`` (e.g., a handle bar or drawer rail) into world ``+Y``,
  sets ``+X`` horizontal and perpendicular to ``+Y``, and sets ``+Z = X x Y``
  with ``z_w >= 0``.  Uses only robot proprioception ``frame_quat_w`` and the
  vision-predicted local axis vector.
  """
  y_hat = quat_apply(frame_quat_w, axis_in_frame)
  y_norm = torch.norm(y_hat, dim=-1, keepdim=True)
  fallback_y = torch.zeros_like(y_hat)
  fallback_y[:, 1] = 1.0
  y_hat = torch.where(y_norm > 1e-4, y_hat / y_norm.clamp(min=1e-4), fallback_y)

  z_w = torch.zeros_like(y_hat)
  z_w[:, 2] = 1.0
  x_raw = torch.cross(y_hat, z_w, dim=-1)
  x_norm = torch.norm(x_raw, dim=-1, keepdim=True)
  fallback_x = torch.zeros_like(y_hat)
  fallback_x[:, 0] = 1.0
  x_hat = torch.where(x_norm > 1e-4, x_raw / x_norm.clamp(min=1e-4), fallback_x)
  z_hat = torch.cross(x_hat, y_hat, dim=-1)
  z_hat = z_hat / torch.norm(z_hat, dim=-1, keepdim=True).clamp(min=1e-6)
  rot = torch.stack([x_hat, y_hat, z_hat], dim=-1)
  return quat_from_matrix(rot)


class VisionEstimateEMA:
  """Per-environment exponential moving average for vision auxiliary predictions."""

  def __init__(self, alpha: float = 0.35) -> None:
    if not (0.0 < alpha <= 1.0):
      raise ValueError(f"EMA alpha must be in (0, 1], got {alpha}")
    self.alpha = float(alpha)
    self._value: torch.Tensor | None = None

  @property
  def value(self) -> torch.Tensor | None:
    return self._value

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None or isinstance(env_ids, slice):
      self._value = None
    elif self._value is not None:
      self._value[env_ids] = 0.0

  def update(self, x: torch.Tensor | None) -> torch.Tensor | None:
    if x is None:
      self._value = None
      return None
    x_det = x.detach()
    if self._value is None or self.alpha >= 1.0:
      self._value = x_det.clone()
    else:
      self._value = (1.0 - self.alpha) * self._value + self.alpha * x_det
    return self._value


class OneWayDwellLatch:
  """Task-agnostic one-way latch with readiness dwell and smooth command ramp.

  Once ``ready`` stays continuously ``True`` for ``dwell_s``, ``latched`` flips
  permanently to ``True`` (until ``reset``) and ``cmd`` ramps linearly to ``1.0``
  over ``ramp_time_s``.  Ideal for vision-driven grasp/release triggers where
  post-action occlusion must not spuriously undo the latch.
  """

  def __init__(
    self,
    num_envs: int,
    *,
    dwell_s: float,
    step_dt: float,
    ramp_time_s: float = 0.12,
    device: str | torch.device = "cpu",
  ) -> None:
    self.num_envs = num_envs
    self.dwell_s = float(dwell_s)
    self.step_dt = float(step_dt)
    self.ramp_time_s = float(ramp_time_s)
    self.device = torch.device(device)

    self._dwell = torch.zeros(num_envs, device=self.device)
    self._latched = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
    self._cmd = torch.zeros(num_envs, 1, device=self.device)

  @property
  def latched(self) -> torch.Tensor:
    return self._latched

  @property
  def cmd(self) -> torch.Tensor:
    return self._cmd

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._dwell[env_ids] = 0.0
    self._latched[env_ids] = False
    self._cmd[env_ids] = 0.0

  def step(self, ready: torch.Tensor) -> torch.Tensor:
    """Advance dwell timer & ramp command; returns current ``cmd`` in ``[0, 1]``."""
    self._dwell = torch.where(
      ready & (~self._latched),
      self._dwell + self.step_dt,
      torch.zeros_like(self._dwell),
    )
    trigger = self._dwell >= self.dwell_s - 1e-6
    self._latched = self._latched | trigger
    target = self._latched.float().unsqueeze(-1)
    max_delta = self.step_dt / max(self.ramp_time_s, self.step_dt)
    delta = torch.clamp(target - self._cmd, -max_delta, max_delta)
    self._cmd = torch.clamp(self._cmd + delta, 0.0, 1.0)
    return self._cmd
