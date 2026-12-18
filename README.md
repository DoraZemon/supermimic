# SuperMimic

> **2026-12-18 真机电脑更新**　抓握已按物理子步计时。先看[拉取与离线自检](docs/real_robot_deployment_guide.md)，再看[修复后的时序复测](docs/morphmimic_vision_handoff.md#timing)。发布权重未变。自检不启动硬件，历史成功率不代表修复后或真机表现。

[Project page](https://supermimic.github.io) | [Paper](https://arxiv.org/abs/2610.28480)

SuperMimic trains a humanoid whole-body motion tracker with one differentiable world model, built on [mjlab](https://github.com/mujocolab/mjlab).

本实验分支（`experiment/basket-v1`）聚焦 **Unitree G1 (29-DoF) + Dex3-1** 全身移动操作残差副驾（Humanoid Residual Copilot），已完成：
1. **Stage 1 v2 对称遥操底座 → Stage 2 双技能 → E2E 端到端串联**（64-env 最高 `92.2%` 全程成功率）；
2. **路线 B 头部第一视角纯深度视觉蒸馏（D435i `64×64` Depth-only Online DAgger）**（未见种子 `seed=123` 端到端 `82.8%`，追平上帝视角 Teacher `81.2%`）；
3. **MorphMimic `v0.1` 冻结底座 + 深度/场景/多速度加固与零特权深度视觉副驾**：已完成合成 D435i 深度/场景扰动重训、E2E 交接对齐、零特权外围控制（`--zero-privilege`）及 `0.75×–1.25×` 多速度域随机化（Speed-DR）拓宽甜蜜区。旧计时下 3 种子 96 回合零特权全程退手成功率：**干净 70.8% / 扰动 67.7%**；Speed-DR 新权重在 `1.00×` 达 **`71.9%`**、`0.75×` 达 **`46.9%`**、`1.25×` 掉篮率骤降 73%（`34.4% → 9.4%`），详见[视觉实验交接](docs/morphmimic_vision_handoff.md)。
4. **跨任务模块化内核（`src/supermimic/copilot/`）**：已将空间门控、有界残差合成、EMA 滤波、单向停留锁存、D435i 深度扰动流与通用视觉 Student 网络抽离为任务无关核心包，支持新任务零改动复用 L0–L2。

- 模块化与跨任务迁移架构：[docs/copilot_modular_architecture.md](docs/copilot_modular_architecture.md)
- G1 + Dex3-1 + D435i 真机部署指南：[docs/real_robot_deployment_guide.md](docs/real_robot_deployment_guide.md)（已验收权重随 Git 同步于 [`release_weights/morphmimic_basket_v1/`](release_weights/morphmimic_basket_v1/README.md)）
- 自主开发与调参基本功手册：[指导文档.md](指导文档.md)
- 详细中文文档：[使用指南.md](使用指南.md)
- 最新研究进度、正在解决的问题、权重路径与跨机交接：[对话上下文.md](对话上下文.md)

### Copilot 四层模块化结构

| 层次 | 职责与核心代码 | 跨任务复用度 |
| :--- | :--- | :--- |
| **L0 · 机器人与冻结全身底座** | G1 29-DoF + Dex3-1 模型、冻结 MorphMimic 全身底座、`21D→670D` 遥操适配器 | **100% 复用（免重训）** |
| **L1 · 通用副驾内核** | `src/supermimic/copilot/control.py`（空间门控、有界残差合成、EMA、单向锁存、局部轴向姿态重建）+ Tier 1 人形稳定奖励 | **100% 复用（零任务假设）** |
| **L2 · 视觉感知与蒸馏层** | `src/supermimic/copilot/perception.py`、`vision_policy.py`（D435i 配置/外参抖动、`DepthStream` 扰动、通用 `EgocentricVisionStudent`） | **代码 100% 复用**（按新任务重训权重） |
| **L3 · 任务专属层** | `src/supermimic/tasks/<task>/`（物体/工位资产、特权观测切片、Tier 2/3 奖励与多阶段编排） | **换任务时唯一需新增/替换** |

---

## 1. 新实验室主机从零配置流程（推荐按顺序执行）

> **前提**：Linux x86_64，NVIDIA GPU（建议 24 GB 显存，驱动 `>= 535` / CUDA `>= 12.1`），`git`，已配置 GitHub SSH Key（或改用 HTTPS）。  
> **目录约定**：`supermimic/` 与 `mjlab_research/` **必须放在同一个父目录下**（`pyproject.toml` 通过 `../mjlab_research` 以 editable 模式引用）。

### Step 1：检查 GPU 与安装 `uv`

```bash
nvidia-smi
which uv || curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
```

### Step 2：克隆仓库并锁定依赖版本

```bash
mkdir -p ~/ws/supermimic_ws && cd ~/ws/supermimic_ws

# 1) 克隆实验主仓库并切到 experiment/basket-v1 分支
git clone -b experiment/basket-v1 git@github.com:DoraZemon/supermimic.git

# 2) 克隆同级依赖 mjlab_research 并锁定到兼容提交 dd51a9f（请勿改动该仓库）
git clone https://github.com/HybridRobotics/mjlab_research.git
git -C mjlab_research checkout dd51a9f
```

> 若旧开发机仍有未推送的本地改动，请先在旧开发机 `git add / commit / push origin experiment/basket-v1`，或用 `rsync` 直接同步。

### Step 3：（可选）将缓存与日志重定向到大容量数据盘

若主机 `/home` 空间较小，建议新建 `env.sh` 并在每次运行前 `source`：

```bash
cat <<'EOF' > ~/ws/supermimic_ws/env.sh
export DATA_ROOT="${DATA_ROOT:-$HOME/ws/supermimic_ws}"
export UV_CACHE_DIR="$DATA_ROOT/.cache/uv"
export XDG_CACHE_HOME="$DATA_ROOT/.cache/xdg"
export TORCH_HOME="$DATA_ROOT/.cache/torch"
export WANDB_MODE=disabled
export PATH="$HOME/.local/bin:$PATH"
EOF
source ~/ws/supermimic_ws/env.sh
```

### Step 4：安装 Python 3.13 环境与依赖

```bash
cd ~/ws/supermimic_ws/supermimic
uv sync --locked
```

> **注意**：严禁随意修改 `uv.lock`；若系统装有 ROS（如 ROS Humble），运行 `pytest` 时请加 `env -u PYTHONPATH` 避免 `launch_testing` 插件冲突。

### Step 5：验证安装（CPU 单测 + 代码检查 + GPU 冒烟）

```bash
cd ~/ws/supermimic_ws/supermimic

# 1) 全套 Copilot 核心与果篮单元测试（纯 CPU，约 5 秒，应 20/20 passed）
env -u PYTHONPATH uv run pytest \
  tests/test_copilot_core.py \
  tests/test_egocentric_camera.py \
  tests/test_basket_copilot.py \
  tests/test_basket_place_copilot.py \
  tests/test_basket_e2e_copilot.py -q

# 2) 代码静态检查
env -u PYTHONPATH uv run ruff check src/supermimic/copilot/ src/supermimic/tasks/basket/ src/supermimic/scripts/

# 3) GPU 与 MuJoCo-Warp 冒烟检查（约 10 秒）
CUDA_VISIBLE_DEVICES=0 uv run python -c \
  "import torch, mujoco_warp; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### Step 6：同步已训练权重（如从 8×3090 服务器拉取，跳过重训）

若要直接在新主机上复现 E2E 评估与视频录制，可从 3090 服务器同步已验收的 3 组权重（总计约几十 MB）：

```bash
cd ~/ws/supermimic_ws/supermimic
mkdir -p checkpoints/stage1_bimanual_teleop_v2 \
         checkpoints/skill1_stage1v2_a060 \
         checkpoints/skill2_stage1v2

# 1) Stage 1 v2 冻结底座
rsync -avz -e "ssh -p 4102" \
  chenxinzhe@10.184.17.53:/data1/zsz/ws/supermimic/checkpoints/stage1_bimanual_teleop_v2/ \
  checkpoints/stage1_bimanual_teleop_v2/

# 2) Skill 1（桌 A 抓取提举，alpha_upper=0.60）
scp -P 4102 \
  chenxinzhe@10.184.17.53:/data1/zsz/ws/supermimic/logs/rsl_rl/g1_basket_copilot_v1/2026-12-07_10-04-55_stage1v2_a060_1gpu/model_1399.pt \
  checkpoints/skill1_stage1v2_a060/model_1399.pt

# 3) Skill 2（搬运 + 桌 B 居中放置 + 两步退手，alpha_upper=0.35）
scp -P 4102 \
  chenxinzhe@10.184.17.53:/data1/zsz/ws/supermimic/logs/rsl_rl/g1_basket_place_copilot_v1/2026-12-07_01-30-44_stage1v2/model_1399.pt \
  checkpoints/skill2_stage1v2/model_1399.pt
```

---

## 2. 可用任务 ID（Task Registry）

- `SuperMimic-GenCoord-G1` — 广义坐标世界模型全身动作跟踪 / Stage 1 遥操底座
- `SuperMimic-MaxCoord-G1` — 最大坐标表示全身动作跟踪
- `SuperMimic-Basket-V1` — Unitree G1 + Dex3-1 定点单手果篮抓取基线（闭环 PPO）
- `SuperMimic-Basket-Copilot-V1` — Stage 2 Skill 1（Stage 1 v2 底座）：桌 A 走近（零残差）→ 双指穿拱横提手抓取提举
- `SuperMimic-Basket-Place-Copilot-V1` — Stage 2 Skill 2（Stage 1 v2 底座）：搬运转身 → 抬过桌 B 桌沿 → 居中轻放 → 两步退手
- `SuperMimic-Basket-MorphMimic-Copilot-V1` — Stage 2 Skill 1（MorphMimic `v0.1` 670D `motion` 底座，含 `side_arch_entry` 侧穿引导）
- `SuperMimic-Basket-MorphMimic-Place-Copilot-V1` — Stage 2 Skill 2（MorphMimic `v0.1` 670D `motion` 底座）
- `eval_basket_e2e_copilot.py` / `eval_basket_e2e_morphmimic_copilot.py` — Stage 1 v2 / MorphMimic `v0.1` 端到端 3 阶段串联评估与录视频
- `train_basket_vision_student.py` / `train_basket_place_vision_student.py` / `finetune_basket_e2e_vision.py` — 头部 D435i 第一视角纯深度视觉蒸馏（Online DAgger）与 E2E 联合微调

---

## 3. 常用训练与评估命令

### 3.1 端到端评估与无头 EGL 录视频（推荐先跑验证）

```bash
cd ~/ws/supermimic_ws/supermimic

# 64-env 端到端定量消融（Base Only vs. Base + E2E Copilot）
CUDA_VISIBLE_DEVICES=0 uv run python -u src/supermimic/scripts/eval_basket_e2e_copilot.py \
  --stage1-checkpoint-dir checkpoints/stage1_bimanual_teleop_v2 \
  --skill1-checkpoint checkpoints/skill1_stage1v2_a060/model_1399.pt \
  --skill2-checkpoint checkpoints/skill2_stage1v2/model_1399.pt \
  --skill1-alpha-upper 0.60 \
  --skill1-standoff-y 0.42 \
  --transit-upper-scale 0.50 \
  --human-walk-kp-xy 1.9 \
  --human-max-vx 0.65 \
  --human-max-wz 0.80 \
  --num-envs 64 \
  --human-noise-scale 1.0 \
  --episode-length-s 30.0 \
  --seed 42 \
  --device cuda:0

# 录制俯视 / 跟随对比视频（无显示器服务器需加 MUJOCO_GL=egl）
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 uv run python -u src/supermimic/scripts/eval_basket_e2e_copilot.py \
  --stage1-checkpoint-dir checkpoints/stage1_bimanual_teleop_v2 \
  --skill1-checkpoint checkpoints/skill1_stage1v2_a060/model_1399.pt \
  --skill2-checkpoint checkpoints/skill2_stage1v2/model_1399.pt \
  --skill1-alpha-upper 0.60 \
  --skill1-standoff-y 0.42 \
  --transit-upper-scale 0.50 \
  --human-walk-kp-xy 1.9 \
  --human-max-vx 0.65 \
  --human-max-wz 0.80 \
  --num-envs 1 \
  --human-noise-scale 1.0 \
  --episode-length-s 24.0 \
  --seed 1 \
  --record-video \
  --video-dir videos/basket_e2e_v2 \
  --video-prefix basket_e2e_v2_s1 \
  --video-camera-mode overview \
  --device cuda:0
```

### 3.2 从零复现训练（Stage 1 v2 → Skill 1 & Skill 2）

> 单卡 24 GB GPU（如 3090/4090）推荐直接跑 **单卡 `4096 envs`**（`--gpu-ids "[0]"`），稳定且避免多卡 NCCL 超时；多卡 DDP 时建议加 `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1`。

```bash
# 1) Stage 1 v2 底座训练（20-clip 对称数据集 assets/motions/stage1_loco_teleop_v2/）
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=0 uv run src/supermimic/scripts/train.py \
  SuperMimic-GenCoord-G1 \
  --runner.run_name stage1_bimanual_teleop_v2

# 2) Stage 2 Skill 1（桌 A 抓取提举，alpha_upper=0.60, standoff_y=0.42）
WANDB_MODE=disabled uv run python -u src/supermimic/scripts/train_basket_copilot.py \
  --env.actions.body-residual.stage1-checkpoint-dir checkpoints/stage1_bimanual_teleop_v2 \
  --env.actions.body-residual.alpha-upper 0.60 \
  --env.actions.body-residual.human-cfg.standoff-offset-y 0.42 \
  --env.actions.body-residual.human-cfg.walk-kp-xy 2.0 \
  --env.actions.body-residual.human-cfg.max-vx 0.65 \
  --env.actions.body-residual.human-cfg.max-wz 0.80 \
  --env.scene.num-envs 4096 \
  --agent.max-iterations 1400 \
  --agent.run-name stage1v2_a060_1gpu \
  --gpu-ids "[0]"

# 3) Stage 2 Skill 2（搬运 + 桌 B 居中放置 + 两步退手，alpha_upper=0.35）
WANDB_MODE=disabled uv run python -u src/supermimic/scripts/train_basket_place_copilot.py \
  --env.actions.body-residual.stage1-checkpoint-dir checkpoints/stage1_bimanual_teleop_v2 \
  --env.actions.body-residual.human-cfg.walk-kp-xy 1.9 \
  --env.actions.body-residual.human-cfg.max-vx 0.65 \
  --env.actions.body-residual.human-cfg.max-wz 0.80 \
  --env.scene.num-envs 4096 \
  --agent.max-iterations 1400 \
  --agent.run-name stage1v2_1gpu \
# 4) MorphMimic v0.1 底座版 Skill 1 / Skill 2 训练与 E2E 评估（当前主线）
WANDB_MODE=disabled uv run python -u src/supermimic/scripts/train_basket_morphmimic_copilot.py \
  --env.actions.body-residual.morphmimic-pt-path checkpoints/morphmimic_v01/morphmimic_g1_motion.pt \
  --env.scene.num-envs 4096 --agent.max-iterations 1400 --gpu-ids "[0]"

WANDB_MODE=disabled uv run python -u src/supermimic/scripts/train_basket_morphmimic_place_copilot.py \
  --env.actions.body-residual.morphmimic-pt-path checkpoints/morphmimic_v01/morphmimic_g1_motion.pt \
  --env.scene.num-envs 4096 --agent.max-iterations 1400 --gpu-ids "[0]"

MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 uv run python -u src/supermimic/scripts/eval_basket_e2e_morphmimic_copilot.py \
  --skill1-checkpoint checkpoints/morphmimic_s1/model_1399.pt \
  --skill2-checkpoint checkpoints/morphmimic_s2/model_1399.pt \
  --num-envs 32 --seed 42 --record-video
```

### 3.3 交互式 Viser 回放（Motion Tracking / Basket V1）

```bash
uv run src/supermimic/scripts/play.py SuperMimic-GenCoord-G1 --wandb-path <RUN_PATH>
uv run python -m supermimic.scripts.play_basket --checkpoint-file <MODEL_PT> --viewer viser
```

---

## Acknowledgements

SuperMimic contains code inspired by these projects:

- [ControlVAE](https://github.com/heyuanYao-pku/Control-VAE) (BSD-3-Clause)
- [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model) (Apache-2.0)
- [DreamerV3](https://github.com/danijar/dreamerv3) (MIT)

## License

Copyright 2026 The SuperMimic Authors.

Released under the [Apache License 2.0](LICENSE).
