"""Basket-task observation splitting & Vision Student aliases (L3 -> L1/L2 bridge).

The task-agnostic CNN+MLP network (``EgocentricVisionStudent``), normalizer
(``RunningNormalizer``), and depth stream preprocessing/perturbation
(``DepthNoiseCfg``, ``DepthStream``, ``build_vision_input``) live in
:mod:`supermimic.copilot`.  This module defines only the basket Skill 1 / Skill 2
privileged observation slice indices and re-exports the core symbols for backward
compatibility.
"""

from __future__ import annotations

import torch

from supermimic.copilot import (
  DepthNoiseCfg,
  DepthStream,
  EgocentricVisionStudent,
  RunningNormalizer,
  VisionModality,
  build_vision_input,
  preprocess_depth,
  preprocess_rgb,
)

# Backward-compatible alias for existing basket scripts & checkpoints.
Skill1VisionStudent = EgocentricVisionStudent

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


__all__ = [
  "DepthNoiseCfg",
  "DepthStream",
  "EgocentricVisionStudent",
  "RunningNormalizer",
  "SKILL1_PRIV_DIM",
  "SKILL1_PRIV_END",
  "SKILL1_PRIV_START",
  "SKILL1_STUDENT_PROPRIO_DIM",
  "SKILL2_PRIV_DIM",
  "SKILL2_PRIV_END",
  "SKILL2_PRIV_START",
  "SKILL2_STUDENT_PROPRIO_DIM",
  "Skill1VisionStudent",
  "VisionModality",
  "build_vision_input",
  "preprocess_depth",
  "preprocess_rgb",
  "split_skill1_teacher_obs",
  "split_skill2_teacher_obs",
]
