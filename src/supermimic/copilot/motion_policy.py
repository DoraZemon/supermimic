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

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

MORPHMIMIC_NUM_JOINTS: int = 29
MORPHMIMIC_PROPRIO_DIM: int = 93
MORPHMIMIC_HIST_LEN: int = 10
MORPHMIMIC_OBS_HIST_DIM: int = MORPHMIMIC_PROPRIO_DIM * MORPHMIMIC_HIST_LEN  # 930
MORPHMIMIC_GOAL_K: int = 10
MORPHMIMIC_GOAL_FRAME_DIM: int = 67
MORPHMIMIC_GOAL_DIM: int = MORPHMIMIC_GOAL_K * MORPHMIMIC_GOAL_FRAME_DIM  # 670
MORPHMIMIC_MORPH_DIM: int = 125
MORPHMIMIC_NORM_EPS: float = 0.01  # exact constant ``val_12`` in policy.onnx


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
    import onnx
    from onnx import numpy_helper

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
    payload = torch.load(str(pt_path), map_location="cpu", weights_only=True)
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
