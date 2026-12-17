# Release Weights — `morphmimic_basket_v1`

更新日期：2026-12-17  
本目录仅存放已验收、准备用于真机部署与快速适配的最终权重（随 Git 同步，无需额外手动拷贝）。训练中间产物仍保留在 `.gitignore` 忽略的 `logs/` 与 `checkpoints/` 下。

## 文件清单

| 文件 | 大小 | 用途 | 来源与说明 |
| :--- | :---: | :--- | :--- |
| `morphmimic_g1_motion.pt` | 39 MB | **Stage 1 冻结全身底座** | MorphMimic `v0.1` `action_motion` 纯 PyTorch 拆包权重（用于真机推理或与新底座比对差异） |
| `skill1_vision_depth_speed_dr.pt` | 1.8 MB | **Skill 1 深度视觉副驾（推荐上机）** | 桌 A 抓取提举；`64×64` Depth（`0.15–1.50 m`），`0.75–1.25×` 速度随机化 + 深度/场景扰动加固 |
| `skill2_vision_depth_speed_dr.pt` | 1.8 MB | **Skill 2 深度视觉副驾（推荐上机）** | 桌 B 居中放置与两步退手；`64×64` Depth（`0.15–1.80 m`），`0.75–1.25×` 速度随机化 + 深度/场景扰动加固 |
| `skill1_teacher_speed_dr.pt` | 6.0 MB | Skill 1 状态 Teacher（备选续训） | 若真机底座已重训，可从此权重出发快速续训适配（`model_1748.pt`） |
| `skill2_teacher_speed_dr.pt` | 6.1 MB | Skill 2 状态 Teacher（备选续训） | 若真机底座已重训，可从此权重出发快速续训适配（`model_1548.pt`） |

## 零特权快速验证命令

```bash
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 uv run python -m supermimic.scripts.eval_basket_e2e_vision_copilot \
  --morphmimic-pt-path release_weights/morphmimic_basket_v1/morphmimic_g1_motion.pt \
  --handoff-min-lift-m 0.045 --episode-length-s 42 --num-envs 32 --seed 123 \
  --vision-only --zero-privilege \
  --skill1-teacher release_weights/morphmimic_basket_v1/skill1_teacher_speed_dr.pt \
  --skill2-teacher release_weights/morphmimic_basket_v1/skill2_teacher_speed_dr.pt \
  --skill1-vision release_weights/morphmimic_basket_v1/skill1_vision_depth_speed_dr.pt \
  --skill2-vision release_weights/morphmimic_basket_v1/skill2_vision_depth_speed_dr.pt
```

完整真机部署与新版底座对接流程见 [docs/real_robot_deployment_guide.md](../../docs/real_robot_deployment_guide.md)。
