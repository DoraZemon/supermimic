"""Read-only Speed-DR inference for offline replay and shadow integration.

The caller owns timestamps, the actual velocity mapping, history and phase.
No transport, autonomous hand commands or permission to actuate is provided.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path

import torch

from supermimic.copilot import EgocentricVisionStudent, preprocess_depth
from supermimic.copilot.motion_policy import FrozenMorphMimicMotionBase

DEFAULT_WEIGHTS = Path("release_weights/morphmimic_basket_v1")
BASE = "morphmimic_g1_motion.pt"
STUDENTS = ("skill1_vision_depth_speed_dr.pt", "skill2_vision_depth_speed_dr.pt")


def check_release(folder: Path) -> dict:
  manifest = json.loads((folder / "inference.json").read_text())
  for name in (BASE, *STUDENTS):
    digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    if digest != manifest["sha256"][name]:
      raise ValueError(f"SHA-256 mismatch: {name}")
  for key, width in (("body_names", 29), ("student_names", 43)):
    names = manifest[key]
    if len(names) != width or len(set(names)) != width:
      raise ValueError(f"Invalid joint order: {key}")
  return manifest


def joint_indices(source: Sequence[str], target: Sequence[str]) -> list[int]:
  """Build one gather permutation at startup. Never infer SDK order from width."""
  if len(set(source)) != len(source) or len(set(target)) != len(target):
    raise ValueError("Duplicate joint names")
  missing = set(target).difference(source)
  if missing:
    raise ValueError(f"Missing joints: {sorted(missing)}")
  return [source.index(name) for name in target]


class DepthFrameGuard:
  """Check timestamps in one monotonic clock domain before using a camera sample.

  A repeated but fresh sample may be displayed. It is not a new observation
  for triggering grasp or release. The owner must handle errors and reset
  any pending dwell on stale or out-of-order samples.
  """

  def __init__(self, max_age_s: float):
    if not math.isfinite(max_age_s) or max_age_s <= 0:
      raise ValueError("Expected a positive measured frame age budget")
    self.max_age_s = max_age_s
    self._last_capture = -math.inf
    self._last_tick = -math.inf

  def check(self, *, now: float, captured: float) -> bool:
    if not math.isfinite(now) or not math.isfinite(captured):
      raise ValueError("Non-finite timestamp")
    if now <= self._last_tick or captured < self._last_capture:
      raise ValueError("Out-of-order sample")
    if not 0 <= now - captured <= self.max_age_s:
      raise ValueError("Stale frame or unsynchronized camera clock")
    fresh = captured > self._last_capture
    self._last_capture, self._last_tick = captured, now
    return fresh


def build_observation(
  *,
  gravity_b: torch.Tensor,
  omega_b: torch.Tensor,
  q: torch.Tensor,
  qd: torch.Tensor,
  q_default: torch.Tensor,
  previous_teleop: torch.Tensor,
  previous_base: torch.Tensor,
  gripper: torch.Tensor,
  previous_raw: torch.Tensor,
) -> torch.Tensor:
  """Build one Student's [B,172]. q and qd follow manifest student_names."""
  batch = gravity_b.size(0)
  fields = (
    gravity_b,
    omega_b,
    q,
    qd,
    previous_teleop,
    previous_base,
    gripper,
    previous_raw,
  )
  for field, width in zip(fields, (3, 3, 43, 43, 21, 29, 1, 29), strict=True):
    if field.shape != (batch, width):
      raise ValueError(f"Expected [{batch}, {width}], got {tuple(field.shape)}")
  if q_default.shape != (43,):
    raise ValueError("Expected 43 Student joint offsets")
  return torch.cat(
    (
      gravity_b,
      omega_b,
      q - q_default,
      qd,
      previous_teleop,
      previous_base,
      gripper,
      previous_raw,
    ),
    dim=1,
  )


class BasketShadow:
  """The same three frozen networks as simulation, with no dummy weight fallback."""

  def __init__(self, folder: Path = DEFAULT_WEIGHTS, device: str = "cpu"):
    self.manifest = check_release(folder)
    self.device = torch.device(device)
    self.base = FrozenMorphMimicMotionBase.from_unpacked_pt(folder / BASE, self.device)
    self.students = []
    self.defaults = []
    self.ranges = []
    for i, name in enumerate(STUDENTS):
      payload = torch.load(folder / name, map_location="cpu", weights_only=True)
      cfg = payload["config"]
      if cfg["modality"] != "depth" or cfg["image_size"] != 64:
        raise ValueError(f"Unexpected vision input: {name}")
      net = EgocentricVisionStudent(in_channels=1, priv_dim=(10, 18)[i])
      net.load_state_dict(payload["model_state_dict"], strict=True)
      self.students.append(net.eval().requires_grad_(False).to(self.device))
      self.ranges.append((cfg["min_depth_m"], cfg["max_depth_m"]))
      self.defaults.append(
        torch.tensor(
          self.manifest[f"skill{i + 1}_default"],
          dtype=torch.float32,
          device=self.device,
        )
      )

  @torch.inference_mode()
  def predict(self, depth_m, obs1, obs2, history, goal):
    """Raw action and geometry predictions only. Inputs must already be time aligned."""
    batch = depth_m.size(0)
    if depth_m.shape != (batch, 64, 64, 1):
      raise ValueError("Expected [B,64,64,1] depth in metres")
    for field, width in ((obs1, 172), (obs2, 172), (history, 930), (goal, 670)):
      if field.shape != (batch, width):
        raise ValueError(f"Expected [{batch},{width}]")
    values = (depth_m, obs1, obs2, history, goal)
    if any(t.dtype != torch.float32 for t in values):
      raise TypeError("Inputs must be float32")
    valid = (torch.isfinite(depth_m) & (depth_m > 1e-4)).flatten(1).any(dim=1)
    if not valid.all() or not torch.isfinite(torch.cat(values[1:], dim=1)).all():
      raise ValueError("Missing depth frame or non-finite state")
    output = {"base": self.base(history, goal)}
    for i, obs in enumerate((obs1, obs2)):
      img = preprocess_depth(depth_m, *self.ranges[i])
      action, aux = self.students[i](img, obs)
      output[f"raw{i + 1}"] = action
      output[f"aux{i + 1}"] = aux
    if not torch.isfinite(torch.cat(list(output.values()), dim=1)).all():
      raise ValueError("Non-finite inference result")
    return output
