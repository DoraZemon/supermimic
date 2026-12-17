"""Layered, task-agnostic Humanoid Residual Copilot core package.

Layer hierarchy:
  - **L0 (Robot & Frozen Base)**: G1 + Dex3-1 base policy, proprio history,
    21D teleop -> 670D motion command adapter (available via ``copilot.control``,
    ``tasks.basket.morphmimic_base``).
  - **L1 (Copilot Control & Perception Core)**: spatial gating, bounded residual
    composition, EMA estimation smoothing, one-way dwell latch, head D435i camera
    & depth stream perturbation.
  - **L2 (Egocentric Vision Policy)**: generic CNN + MLP ``EgocentricVisionStudent``
    with auxiliary state prediction head for DAgger distillation.
  - **L3 (Task-Specific Skills)**: lives under ``supermimic.tasks.<task_name>/``
    (e.g. ``tasks/basket/``), defining only task objects, privileged obs slices,
    task rewards, and multi-phase chaining.
"""

from .control import (
  JointTargetSmoother,
  OneWayDwellLatch,
  VisionEstimateEMA,
  compose_residual_action,
  compute_linear_spatial_gate,
  quat_from_axis_in_frame,
)
from .perception import (
  G1_HEAD_CAM_FOVY_DEG,
  G1_HEAD_CAM_NAME,
  G1_HEAD_CAM_PARENT_BODY,
  G1_HEAD_CAM_PITCH_DEG,
  G1_HEAD_CAM_POS,
  DepthNoiseCfg,
  DepthStream,
  VisionModality,
  add_mount_jitter,
  build_vision_input,
  head_camera_quat_from_pitch,
  jitter_head_mount,
  make_g1_head_camera_cfg,
  preprocess_depth,
  preprocess_rgb,
)
from .vision_policy import EgocentricVisionStudent, RunningNormalizer

__all__ = [
  "DepthNoiseCfg",
  "DepthStream",
  "EgocentricVisionStudent",
  "G1_HEAD_CAM_FOVY_DEG",
  "G1_HEAD_CAM_NAME",
  "G1_HEAD_CAM_PARENT_BODY",
  "G1_HEAD_CAM_PITCH_DEG",
  "G1_HEAD_CAM_POS",
  "JointTargetSmoother",
  "OneWayDwellLatch",
  "RunningNormalizer",
  "VisionEstimateEMA",
  "VisionModality",
  "add_mount_jitter",
  "build_vision_input",
  "compose_residual_action",
  "compute_linear_spatial_gate",
  "head_camera_quat_from_pitch",
  "jitter_head_mount",
  "make_g1_head_camera_cfg",
  "preprocess_depth",
  "preprocess_rgb",
  "quat_from_axis_in_frame",
]
