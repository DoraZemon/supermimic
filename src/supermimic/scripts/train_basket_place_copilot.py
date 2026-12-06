"""Train Stage 2 Skill 2 (Carry & Table B Place) Residual Copilot with RSL-RL PPO.

Example (4x3090 server):
  NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 WANDB_MODE=disabled \\
    uv run python src/supermimic/scripts/train_basket_place_copilot.py \\
      --env.actions.body-residual.stage1-checkpoint-dir checkpoints/stage1_bimanual_teleop \\
      --env.scene.num-envs 2048 --agent.max-iterations 1000 --gpu-ids "[0,1,2,3]"
"""

from __future__ import annotations

import sys

import mjlab
import mjlab.tasks  # noqa: F401
import tyro
from mjlab.scripts.train import TrainConfig

import supermimic.tasks  # noqa: F401
from supermimic.scripts.train_basket_copilot import launch_copilot_training

TASK_ID = "SuperMimic-Basket-Place-Copilot-V1"


def main() -> None:
  args = tyro.cli(
    TrainConfig,
    default=TrainConfig.from_task(TASK_ID),
    prog=f"{sys.argv[0]} ({TASK_ID})",
    config=mjlab.TYRO_FLAGS,
  )
  launch_copilot_training(task_id=TASK_ID, args=args)


if __name__ == "__main__":
  main()
