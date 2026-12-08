"""Frozen MorphMimic v0.1 (`motion` interface) base policy in pure PyTorch.

Unpacks the ``action_motion`` branch of MorphMimic ``v0.1`` (``policy.onnx`` +
``g1_amber.json``) into a pure PyTorch ``nn.Module`` for zero-copy batched GPU
inference (e.g., 4096 parallel envs in Stage 2 RL training), without requiring
``onnxruntime`` or merging MorphMimic's Python 3.11 dependencies into this repo.

Exact observation & goal conventions (verified against ``deploy/sim2sim/obs.py``
and ``g1_amber.json``):
  - ``proprio_frame`` (93D):
      ``[q_rel(29), qd(29), imu_ang_vel_b(3), projected_gravity_b(3), last_action(29)]``
    stacked over ``HIST_LEN = 10`` frames (oldest first -> ``930D``).
  - ``goal_motion`` (670D, ``goal_version = 2``, ``goal_anchor = "reference"``):
      ``GOAL_K = 10`` future frames, each 67D:
      ``[ref_q(29), ref_qd(29), anchor_pos_in_ref_heading(3), anchor_rot6d(6)]``
      where ``anchor_rot6d`` is the first two columns of ``R(q_anchor_rel)`` in
      row-major order ``[r00, r01, r10, r11, r20, r21]``.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import onnx
import torch
import torch.nn as nn
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import (
  G1_ACTUATOR_4010,
  G1_ACTUATOR_5020,
  G1_ACTUATOR_7520_14,
  G1_ACTUATOR_7520_22,
  G1_ACTUATOR_ANKLE,
)
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_inv, quat_mul, yaw_quat
from onnx import numpy_helper

from .assets import (
  DEX3_FINGER_ACTUATOR,
  DEX3_THUMB0_ACTUATOR,
  get_g1_dex3_spec,
)

MORPHMIMIC_NUM_JOINTS: int = 29
MORPHMIMIC_PROPRIO_DIM: int = 93
MORPHMIMIC_HIST_LEN: int = 10
MORPHMIMIC_OBS_HIST_DIM: int = MORPHMIMIC_PROPRIO_DIM * MORPHMIMIC_HIST_LEN  # 930
MORPHMIMIC_GOAL_K: int = 10
MORPHMIMIC_GOAL_FRAME_DIM: int = 67
MORPHMIMIC_GOAL_DIM: int = MORPHMIMIC_GOAL_K * MORPHMIMIC_GOAL_FRAME_DIM  # 670
MORPHMIMIC_MORPH_DIM: int = 125
MORPHMIMIC_NORM_EPS: float = 0.01  # exact constant ``val_12`` in policy.onnx


def rot6d_from_quat_torch(q: torch.Tensor) -> torch.Tensor:
  """First two rotation-matrix columns, row-major ``[r00, r01, r10, r11, r20, r21]``.

  Mirrors MorphMimic ``deploy/sim2sim/obs.py::rot6d`` (wxyz quaternion convention).
  """
  r, i, j, k = q.unbind(dim=-1)
  s = 2.0 / torch.sum(q * q, dim=-1).clamp(min=1e-12)
  return torch.stack(
    (
      1.0 - s * (j * j + k * k),
      s * (i * j - k * r),
      s * (i * j + k * r),
      1.0 - s * (i * i + k * k),
      s * (i * k - j * r),
      s * (j * k + i * r),
    ),
    dim=-1,
  )


def build_morphmimic_proprio_frame(
  *,
  q_canon: torch.Tensor,
  qd_canon: torch.Tensor,
  default_joint_pos: torch.Tensor,
  imu_ang_vel_b: torch.Tensor,
  projected_gravity_b: torch.Tensor,
  last_action: torch.Tensor,
) -> torch.Tensor:
  """Build batched 93D MorphMimic proprioception frame ``[B, 93]``."""
  q_rel = q_canon - default_joint_pos.unsqueeze(0)
  return torch.cat(
    (q_rel, qd_canon, imu_ang_vel_b, projected_gravity_b, last_action), dim=-1
  )


def build_morphmimic_goal_motion(
  *,
  ref_q: torch.Tensor,
  ref_qd: torch.Tensor,
  ref_root_pos_w: torch.Tensor,
  ref_root_quat_w: torch.Tensor,
  ref_anchor_pos_w: torch.Tensor,
  ref_anchor_quat_w: torch.Tensor,
  robot_anchor_quat_w: torch.Tensor,
) -> torch.Tensor:
  """Build batched 670D MorphMimic ``goal_motion`` (``anchor='reference'``).

  Args:
    ref_q: ``[B, K, 29]`` reference canonical joint positions.
    ref_qd: ``[B, K, 29]`` reference canonical joint velocities.
    ref_root_pos_w: ``[B, K, 3]`` reference pelvis world positions.
    ref_root_quat_w: ``[B, K, 4]`` reference pelvis world quaternions (wxyz).
    ref_anchor_pos_w: ``[B, K, 3]`` reference torso_link world positions.
    ref_anchor_quat_w: ``[B, K, 4]`` reference torso_link world quaternions (wxyz).
    robot_anchor_quat_w: ``[B, 4]`` current robot torso_link world quaternion (wxyz).

  Returns:
    ``[B, K * 67]`` float32 motion goal tensor.
  """
  bsz, k_steps, _ = ref_q.shape
  ref_yaw = yaw_quat(ref_root_quat_w[:, 0, :])  # [B, 4]
  origin = torch.zeros_like(ref_root_pos_w[:, 0, :])
  origin[:, :2] = ref_root_pos_w[:, 0, :2]

  delta_pos = ref_anchor_pos_w - origin.unsqueeze(1)  # [B, K, 3]
  ref_yaw_exp = ref_yaw.unsqueeze(1).expand(bsz, k_steps, 4)
  anchor_pos = quat_apply_inverse(
    ref_yaw_exp.reshape(-1, 4), delta_pos.reshape(-1, 3)
  ).reshape(bsz, k_steps, 3)

  inv_robot_q = quat_inv(robot_anchor_quat_w).unsqueeze(1).expand(bsz, k_steps, 4)
  anchor_rel = quat_mul(
    inv_robot_q.reshape(-1, 4), ref_anchor_quat_w.reshape(-1, 4)
  ).reshape(bsz, k_steps, 4)
  anchor_rot6d = rot6d_from_quat_torch(anchor_rel)  # [B, K, 6]

  frames = torch.cat((ref_q, ref_qd, anchor_pos, anchor_rot6d), dim=-1)
  return frames.reshape(bsz, k_steps * MORPHMIMIC_GOAL_FRAME_DIM)


class MorphMimicProprioHistory:
  """Batched GPU proprioception history buffer (10 frames, oldest first).

  Matches MorphMimic ``ObsHistory.reset`` / ``deploy/sim2sim/obs.py::History``:
  on reset for ``env_ids``, the first pushed frame fills all 10 slots.
  """

  def __init__(
    self,
    num_envs: int,
    device: str | torch.device,
    length: int = MORPHMIMIC_HIST_LEN,
    frame_dim: int = MORPHMIMIC_PROPRIO_DIM,
  ) -> None:
    self.num_envs = num_envs
    self.length = length
    self.frame_dim = frame_dim
    self.device = torch.device(device)
    self._buf = torch.zeros((num_envs, length, frame_dim), device=self.device)
    self._needs_fill = torch.ones(num_envs, dtype=torch.bool, device=self.device)

  def reset(self, env_ids: torch.Tensor | None = None) -> None:
    if env_ids is None:
      self._buf.zero_()
      self._needs_fill.fill_(True)
    elif env_ids.numel() > 0:
      self._buf[env_ids] = 0.0
      self._needs_fill[env_ids] = True

  def push(self, frame: torch.Tensor) -> torch.Tensor:
    """Push ``[B, 93]`` frame and return flattened ``[B, 930]`` history (oldest first)."""
    if self._needs_fill.any():
      fill_ids = torch.nonzero(self._needs_fill, as_tuple=False).flatten()
      self._buf[fill_ids] = frame[fill_ids].unsqueeze(1).expand(-1, self.length, -1)
      self._needs_fill[fill_ids] = False
      keep_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
      keep_mask[fill_ids] = False
      if keep_mask.any():
        keep_ids = torch.nonzero(keep_mask, as_tuple=False).flatten()
        self._buf[keep_ids, :-1] = self._buf[keep_ids, 1:].clone()
        self._buf[keep_ids, -1] = frame[keep_ids]
    else:
      self._buf[:, :-1] = self._buf[:, 1:].clone()
      self._buf[:, -1] = frame
    return self._buf.reshape(self.num_envs, self.length * self.frame_dim)


@dataclass(frozen=True)
class MorphMimicRobotConstants:
  """Robot constants extracted from ``g1_amber.json``."""

  robot_name: str
  canonical_joint_names: tuple[str, ...]
  default_joint_pos: tuple[float, ...]
  action_scale: tuple[float, ...]
  kp: tuple[float, ...]
  kd: tuple[float, ...]
  effort_limit: tuple[float, ...]
  physics_dt: float
  decimation: int
  anchor_body: str
  imu_body: str
  root_body: str


def load_morphmimic_robot_constants(json_path: str | Path) -> MorphMimicRobotConstants:
  """Load ``g1_amber.json`` robot constants."""
  data = json.loads(Path(json_path).read_text())
  r = data["robot"]
  return MorphMimicRobotConstants(
    robot_name=str(r["robot"]),
    canonical_joint_names=tuple(r["canonical_joint_names"]),
    default_joint_pos=tuple(float(x) for x in r["default_joint_pos"]),
    action_scale=tuple(float(x) for x in r["action_scale"]),
    kp=tuple(float(x) for x in r["pd"]["kp"]),
    kd=tuple(float(x) for x in r["pd"]["kd"]),
    effort_limit=tuple(float(x) for x in r["pd"]["effort_limit"]),
    physics_dt=float(r["timing"]["physics_dt"]),
    decimation=int(r["timing"]["decimation"]),
    anchor_body=str(r["anchor_body"]),
    imu_body=str(r["imu_body"]),
    root_body=str(r["root_body"]),
  )


class FrozenMorphMimicMotionBase(nn.Module):
  """Pure-PyTorch frozen MorphMimic ``v0.1`` ``action_motion`` policy.

  Exact mirror of ``policy.onnx`` nodes [000..010] and [039..088]:
    - ``obs_norm``: ``(obs_hist.view(B, 10, 93) - obs_mean) / (sqrt(obs_var) + 0.01)``
    - ``goal_norm``: ``(goal_motion - goal_mean) / (sqrt(goal_var) + 0.01)``
    - ``encoder``: 5-layer MLP ``670 -> 2048 -> 1024 -> 512 -> 256 -> 32`` (ELU, final Tanh)
    - ``decoder``: 5-layer FiLM-modulated MLP ``1087 (32 + 930 + 125) -> 2048 -> 1024 -> 512 -> 256 -> 29``
      where each hidden layer applies ``ELU(h * (1 + gamma_i) + beta_i)`` with
      ``(gamma_i, beta_i) = split(film_i(morph))``.
  """

  def __init__(
    self,
    *,
    obs_mean: torch.Tensor,
    obs_var: torch.Tensor,
    goal_mean: torch.Tensor,
    goal_var: torch.Tensor,
    morph: torch.Tensor,
    default_joint_pos: torch.Tensor,
    action_scale: torch.Tensor,
    norm_eps: float = MORPHMIMIC_NORM_EPS,
  ) -> None:
    super().__init__()
    self.norm_eps = float(norm_eps)

    self.register_buffer("obs_mean", obs_mean.float())
    self.register_buffer("obs_inv_std", 1.0 / (torch.sqrt(obs_var.float()) + self.norm_eps))
    self.register_buffer("goal_mean", goal_mean.float())
    self.register_buffer("goal_inv_std", 1.0 / (torch.sqrt(goal_var.float()) + self.norm_eps))
    self.register_buffer("morph", morph.float())
    self.register_buffer("default_joint_pos", default_joint_pos.float())
    self.register_buffer("action_scale", action_scale.float())

    self.encoder = nn.ModuleList(
      [
        nn.Linear(670, 2048),
        nn.Linear(2048, 1024),
        nn.Linear(1024, 512),
        nn.Linear(512, 256),
        nn.Linear(256, 32),
      ]
    )
    self.decoder = nn.ModuleList(
      [
        nn.Linear(1087, 2048),
        nn.Linear(2048, 1024),
        nn.Linear(1024, 512),
        nn.Linear(512, 256),
        nn.Linear(256, 29),
      ]
    )
    self.film = nn.ModuleList(
      [
        nn.Linear(125, 4096),
        nn.Linear(125, 2048),
        nn.Linear(125, 1024),
        nn.Linear(125, 512),
      ]
    )
    self.elu = nn.ELU()

    # Precomputed FiLM scale (1 + gamma) and shift (beta) buffers for fixed ``morph``.
    for idx, dim in enumerate((2048, 1024, 512, 256)):
      self.register_buffer(f"_film_scale_{idx}", torch.ones(dim))
      self.register_buffer(f"_film_shift_{idx}", torch.zeros(dim))

  @torch.no_grad()
  def _precompute_film(self) -> None:
    """Cache FiLM modulation tensors for the fixed robot morphology vector."""
    for idx, layer in enumerate(self.film):
      out = layer(self.morph)
      gamma, beta = out.chunk(2, dim=-1)
      getattr(self, f"_film_scale_{idx}").copy_(1.0 + gamma)
      getattr(self, f"_film_shift_{idx}").copy_(beta)

  @classmethod
  def from_onnx_and_json(
    cls,
    onnx_path: str | Path,
    json_path: str | Path,
    device: str | torch.device = "cpu",
  ) -> FrozenMorphMimicMotionBase:
    """Unpack ``policy.onnx`` + ``g1_amber.json`` into a frozen PyTorch module."""
    cfg = json.loads(Path(json_path).read_text())
    inputs = cfg["inputs"]
    robot = cfg["robot"]

    model = onnx.load(str(onnx_path))
    weights: dict[str, torch.Tensor] = {
      init.name: torch.from_numpy(numpy_helper.to_array(init).copy())
      for init in model.graph.initializer
    }

    norm_eps = float(weights["val_12"].item()) if "val_12" in weights else MORPHMIMIC_NORM_EPS
    inst = cls(
      obs_mean=torch.tensor(inputs["obs_mean"], dtype=torch.float32),
      obs_var=torch.tensor(inputs["obs_var"], dtype=torch.float32),
      goal_mean=torch.tensor(inputs["goal_mean"], dtype=torch.float32),
      goal_var=torch.tensor(inputs["goal_var"], dtype=torch.float32),
      morph=torch.tensor(inputs["morph"], dtype=torch.float32),
      default_joint_pos=torch.tensor(robot["default_joint_pos"], dtype=torch.float32),
      action_scale=torch.tensor(robot["action_scale"], dtype=torch.float32),
      norm_eps=norm_eps,
    )

    with torch.no_grad():
      for i, onnx_idx in enumerate((0, 2, 4, 6, 8)):
        inst.encoder[i].weight.copy_(weights[f"policy.encoder.net.{onnx_idx}.weight"])
        inst.encoder[i].bias.copy_(weights[f"policy.encoder.net.{onnx_idx}.bias"])
        inst.decoder[i].weight.copy_(weights[f"policy.decoder.net.{onnx_idx}.weight"])
        inst.decoder[i].bias.copy_(weights[f"policy.decoder.net.{onnx_idx}.bias"])
      for i in range(4):
        inst.film[i].weight.copy_(weights[f"policy.decoder.film.{i}.weight"])
        inst.film[i].bias.copy_(weights[f"policy.decoder.film.{i}.bias"])
      inst._precompute_film()

    inst.to(device)
    inst.eval()
    for p in inst.parameters():
      p.requires_grad_(False)
    return inst

  def save_unpacked(self, path: str | Path, json_path: str | Path | None = None) -> None:
    """Save unpacked pure-PyTorch weights so downstream code does not need ``onnx``."""
    payload: dict[str, Any] = {
      "state_dict": self.state_dict(),
      "norm_eps": self.norm_eps,
    }
    if json_path is not None:
      payload["robot_json"] = json.loads(Path(json_path).read_text())["robot"]
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)

  @classmethod
  def from_unpacked_pt(
    cls,
    pt_path: str | Path,
    device: str | torch.device = "cpu",
  ) -> FrozenMorphMimicMotionBase:
    """Load an unpacked ``.pt`` checkpoint saved via ``save_unpacked``."""
    payload = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    inst = cls(
      obs_mean=torch.zeros(MORPHMIMIC_PROPRIO_DIM),
      obs_var=torch.ones(MORPHMIMIC_PROPRIO_DIM),
      goal_mean=torch.zeros(MORPHMIMIC_GOAL_DIM),
      goal_var=torch.ones(MORPHMIMIC_GOAL_DIM),
      morph=torch.zeros(MORPHMIMIC_MORPH_DIM),
      default_joint_pos=torch.zeros(MORPHMIMIC_NUM_JOINTS),
      action_scale=torch.ones(MORPHMIMIC_NUM_JOINTS),
      norm_eps=float(payload.get("norm_eps", MORPHMIMIC_NORM_EPS)),
    )
    inst.load_state_dict(payload["state_dict"], strict=True)
    inst._precompute_film()
    inst.to(device)
    inst.eval()
    for p in inst.parameters():
      p.requires_grad_(False)
    return inst

  @torch.no_grad()
  def forward(self, obs_history: torch.Tensor, goal_motion: torch.Tensor) -> torch.Tensor:
    """Compute canonical 29-DoF action ``[B, 29]`` from ``obs_history [B, 930]`` and ``goal_motion [B, 670]``."""
    bsz = obs_history.shape[0]
    obs_frames = obs_history.reshape(bsz, MORPHMIMIC_HIST_LEN, MORPHMIMIC_PROPRIO_DIM)
    obs_n = ((obs_frames - self.obs_mean) * self.obs_inv_std).reshape(
      bsz, MORPHMIMIC_OBS_HIST_DIM
    )
    goal_n = (goal_motion - self.goal_mean) * self.goal_inv_std

    z = goal_n
    for i in range(4):
      z = self.elu(self.encoder[i](z))
    z = torch.tanh(self.encoder[4](z))

    morph_exp = self.morph.unsqueeze(0).expand(bsz, -1)
    h = torch.cat((z, obs_n, morph_exp), dim=-1)
    for i in range(4):
      h = self.decoder[i](h)
      h = self.elu(h * getattr(self, f"_film_scale_{i}") + getattr(self, f"_film_shift_{i}"))
    return self.decoder[4](h)


# ---------------------------------------------------------------------------
# G1 + Dex3-1 articulation aligned with ``g1_amber.json`` PD parameters
# ---------------------------------------------------------------------------

# In ``g1_amber.json``, waist_roll & waist_pitch have kd=3.0 (vs 1.8144 in standard mjlab G1).
G1_AMBER_WAIST_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=(r"waist_pitch_joint", r"waist_roll_joint"),
  stiffness=28.50124619574858,
  damping=3.0,
  effort_limit=50.0,
  armature=0.00721945,
)

G1_DEX3_MORPHMIMIC_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    G1_ACTUATOR_5020,
    G1_ACTUATOR_7520_14,
    G1_ACTUATOR_7520_22,
    G1_ACTUATOR_4010,
    G1_AMBER_WAIST_ACTUATOR,
    G1_ACTUATOR_ANKLE,
    DEX3_THUMB0_ACTUATOR,
    DEX3_FINGER_ACTUATOR,
  ),
  soft_joint_pos_limit_factor=0.9,
)

G1_MORPHMIMIC_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.76),
  rot=(1.0, 0.0, 0.0, 0.0),
  joint_pos={
    ".*_hip_pitch_joint": -0.312,
    ".*_knee_joint": 0.669,
    ".*_ankle_pitch_joint": -0.363,
    ".*_elbow_joint": 0.60,
    "left_shoulder_roll_joint": 0.20,
    "left_shoulder_pitch_joint": 0.20,
    "right_shoulder_roll_joint": -0.20,
    "right_shoulder_pitch_joint": 0.20,
    ".*_hand_.*_joint": 0.0,
  },
  joint_vel={".*": 0.0},
)


def get_g1_dex3_morphmimic_robot_cfg() -> EntityCfg:
  """Create G1 29-DoF + Dex3-1 ``EntityCfg`` aligned with MorphMimic ``g1_amber.json``."""
  return EntityCfg(
    init_state=copy.deepcopy(G1_MORPHMIMIC_INIT_STATE),
    spec_fn=get_g1_dex3_spec,
    articulation=G1_DEX3_MORPHMIMIC_ARTICULATION,
  )
