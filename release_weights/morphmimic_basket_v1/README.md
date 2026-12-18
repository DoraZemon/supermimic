# Release Weights — `morphmimic_basket_v1`

更新日期：2026-12-18

本目录仅存放已验收、准备用于真机部署与快速适配的最终权重（随 Git 同步，无需额外手动拷贝）。训练中间产物仍保留在 `.gitignore` 忽略的 `logs/` 与 `checkpoints/` 下。

## 文件清单

| 文件 | 大小 | 用途 | 来源与说明 |
| :--- | :---: | :--- | :--- |
| `morphmimic_g1_motion.pt` | 39 MB | **Stage 1 冻结全身底座** | MorphMimic `v0.1` `action_motion` 纯 PyTorch 拆包权重（用于真机推理或与新底座比对差异） |
| `skill1_vision_depth_speed_dr.pt` | 1.8 MB | **Skill 1 深度视觉副驾（推荐上机）** | 桌 A 抓取提举；`64×64` Depth（`0.15–1.50 m`），`0.75–1.25×` 速度随机化 + 深度/场景扰动加固 |
| `skill2_vision_depth_speed_dr.pt` | 1.8 MB | **Skill 2 深度视觉副驾（推荐上机）** | 桌 B 居中放置与两步退手；`64×64` Depth（`0.15–1.80 m`），`0.75–1.25×` 速度随机化 + 深度/场景扰动加固 |
| `skill1_teacher_speed_dr.pt` | 6.0 MB | Skill 1 状态 Teacher（备选续训） | 若真机底座已重训，可从此权重出发快速续训适配（`model_1748.pt`） |
| `skill2_teacher_speed_dr.pt` | 6.1 MB | Skill 2 状态 Teacher（备选续训） | 若真机底座已重训，可从此权重出发快速续训适配（`model_1548.pt`） |

## 真机电脑先做离线校验

三个推理权重未替换。新增 `inference.json`（SHA-256、关节顺序和观测零点）与 `reference.npz`（仿真 FP32 参考帧）。`skill1/2_teacher` 只用于训练、仿真评测和诊断。仓库根目录、已加载本机环境时运行：

```bash
env -u PYTHONPATH uv run --frozen --no-sync python -m supermimic.deploy.preflight
```

此命令不会发送电机指令。仅有真机环境、可选 ONNX 导出、SDK 对接与安全分阶段流程见[真机部署指南](../../docs/real_robot_deployment_guide.md)。时序复测见[实验交接](../../docs/morphmimic_vision_handoff.md#timing)。

## 训练工作站上的零特权仿真复测

先加载工作站 `env.sh`。以下命令开启深度/场景扰动，默认 60 ms 抓握停留、200 ms 闭手。通过 `--vision-grasp-dwell-s` 与 `--grasp-ramp-s` 指定其他时序，单位为秒。

```bash
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 env -u PYTHONPATH uv run --frozen --no-sync python -m supermimic.scripts.eval_basket_e2e_vision_copilot \
  --morphmimic-pt-path release_weights/morphmimic_basket_v1/morphmimic_g1_motion.pt \
  --handoff-min-lift-m 0.045 --episode-length-s 42 --num-envs 32 --seed 123 \
  --vision-only --zero-privilege \
  --depth-noise.noise-std-m 0.004 --depth-noise.hole-prob 0.015 --depth-noise.edge-hole-prob 0.10 \
  --depth-noise.blind-range-m 0.18 --depth-noise.delay-frames 1 \
  --mount-position-m 0.004 --mount-angle-deg 1 --scene-variation \
  --skill1-teacher release_weights/morphmimic_basket_v1/skill1_teacher_speed_dr.pt \
  --skill2-teacher release_weights/morphmimic_basket_v1/skill2_teacher_speed_dr.pt \
  --skill1-vision release_weights/morphmimic_basket_v1/skill1_vision_depth_speed_dr.pt \
  --skill2-vision release_weights/morphmimic_basket_v1/skill2_vision_depth_speed_dr.pt
```

采集完整回放时把 `--num-envs` 改为 1，追加 `--replay-path "$HOME/data/basket-fp32.npz"`，使用尚不存在的文件。该模式关闭 TF32，记录第一个环境首次结束前的模型输入和输出，仿真轨迹可能随精度改变。随后运行：

```bash
env -u PYTHONPATH uv run --frozen --no-sync python -m supermimic.deploy.preflight --replay "$HOME/data/basket-fp32.npz"
```
