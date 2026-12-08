"""Train Stage 2 Skill 1 (Table A Grasp) Residual Copilot on MorphMimic v0.1 base."""

from __future__ import annotations

import sys

import mjlab
import mjlab.tasks  # noqa: F401
import tyro
from mjlab.scripts.train import TrainConfig

import supermimic.tasks  # noqa: F401
from supermimic.scripts.train_basket_copilot import launch_copilot_training

TASK_ID = "SuperMimic-Basket-MorphMimic-Copilot-V1"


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
