"""G1 + Dex3-1 fruit basket manipulation task package (V1 & Stage 2 Copilot)."""

from .copilot_env_cfg import g1_basket_copilot_v1_env_cfg
from .env_cfg import g1_basket_v1_env_cfg
from .morphmimic_copilot import (
  g1_basket_morphmimic_copilot_v1_env_cfg,
  g1_basket_morphmimic_place_copilot_v1_env_cfg,
)
from .place_copilot_env_cfg import g1_basket_place_copilot_v1_env_cfg
from .rl_cfg import (
  g1_basket_copilot_v1_rl_cfg,
  g1_basket_place_copilot_v1_rl_cfg,
  g1_basket_v1_rl_cfg,
)

__all__ = [
  "g1_basket_copilot_v1_env_cfg",
  "g1_basket_copilot_v1_rl_cfg",
  "g1_basket_morphmimic_copilot_v1_env_cfg",
  "g1_basket_morphmimic_place_copilot_v1_env_cfg",
  "g1_basket_place_copilot_v1_env_cfg",
  "g1_basket_place_copilot_v1_rl_cfg",
  "g1_basket_v1_env_cfg",
  "g1_basket_v1_rl_cfg",
]
