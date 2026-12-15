"""Egocentric camera helpers for the G1 basket task (L3 segmentation + L1 re-exports).

Task-agnostic G1 head-mounted D435i camera configuration and mount jitter live in
:mod:`supermimic.copilot.perception`.  This module adds basket-specific semantic
segmentation groups for offline visibility/occlusion analysis.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco

from supermimic.copilot.perception import (
  G1_HEAD_CAM_FOVY_DEG,
  G1_HEAD_CAM_NAME,
  G1_HEAD_CAM_PARENT_BODY,
  G1_HEAD_CAM_PITCH_DEG,
  G1_HEAD_CAM_POS,
  add_mount_jitter,
  head_camera_quat_from_pitch,
  jitter_head_mount,
  make_g1_head_camera_cfg,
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


__all__ = [
  "EgocentricSegGroups",
  "G1_HEAD_CAM_FOVY_DEG",
  "G1_HEAD_CAM_NAME",
  "G1_HEAD_CAM_PARENT_BODY",
  "G1_HEAD_CAM_PITCH_DEG",
  "G1_HEAD_CAM_POS",
  "add_mount_jitter",
  "head_camera_quat_from_pitch",
  "jitter_head_mount",
  "make_g1_head_camera_cfg",
  "resolve_segmentation_groups",
]
