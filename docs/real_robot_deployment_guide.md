# Unitree G1 + Dex3-1 + D435i 零特权视觉副驾真机部署指南

更新日期：2026-12-17  
适用代码分支：`experiment/basket-v1`  
前置验收基线：详见 [MorphMimic 视觉实验交接](morphmimic_vision_handoff.md)（3 种子 96 回合零特权 E2E：干净 `70.8%`、深度+场景扰动 `67.7%`；Speed-DR `0.75–1.25×` 零特权扰动 `seed=123`：`0.75× 46.9%` / `1.00× 71.9%` / `1.25× 掉篮率降至 9.4%`）

---

## 1. 系统总览与所需权重

整套系统采用**冻结底层全身运动底座 + 模块化视觉残差副驾 + 零特权外围状态机**架构，推理期**不读取任何物体或桌面的外部动捕/真值坐标**：

$$
q_{\text{target}}^{\text{body}} = q_{\text{default}}^{\text{body}} + s_{\text{act}} \odot \Big( a_t^{\text{base}} + g_t \cdot \alpha_{\text{skill}} \odot \tanh(\Delta a_t^{\text{vision}}) \Big)
$$

真机部署仅需以下 3 个模型权重文件（总计约 10 MB 级别）：

| 组件 | 推荐权重路径 | 输入 | 输出 |
| :--- | :--- | :--- | :--- |
| **Stage 1 全身底座**（冻结 MorphMimic `v0.1` `action_motion`） | `checkpoints/morphmimic_v01/morphmimic_g1_motion.pt` | `930D` 本体 10 帧历史 + `670D` 未来 10 帧运动目标 | `29D` 身体基础动作 $a_t^{\text{base}}$ |
| **Skill 1 视觉副驾**（桌 A 抓取提举，深度+场景+多速度加固版） | `logs/vision_student/morphmimic_s1_depth_64px_s42_speed_dr_v1/best.pt` | `1×64×64` 深度图（`0.15–1.50 m`）+ `172D` 本体/遥操向量 | `29D` 残差 $\Delta a_t$ + `10D` 辅助几何估计 `priv1_pred` |
| **Skill 2 视觉副驾**（桌 B 居中放置与两步退手，深度+场景+多速度加固版） | `logs/vision_student/morphmimic_s2_depth_64px_s42_speed_dr_v1/best.pt` | `1×64×64` 深度图（`0.15–1.80 m`）+ `172D` 本体/遥操向量 | `29D` 残差 $\Delta a_t$ + `18D` 辅助几何估计 `priv2_pred` |

> **注意**：`best.pt` 权重文件不随 Git 同步。部署前请确保两套 `speed_dr_v1` 权重（或固定速度备选 `depth_scene_v1`）与 `morphmimic_g1_motion.pt` 已同步至部署主机。
> **推理平滑与遥操速度注意**（2026-12-17 实测结论）：
> - **不要对总目标 `q_target` 外挂重度低通滤波**：原始 `raw` 输出平均单拍变化仅 `0.0084 rad`（~0.48°/步）、上肢速度 RMS `0.37 rad/s`，已足够平顺；训练后外挂重度滤波会破坏底座闭环相位裕度，反而引发过冲和碰桌。
> - **遥操速度建议做死区映射与上限保护**：避开 MorphMimic 底座极低速（`≤0.50×`）迈步死区，将人类有效行走速度映射到 `0.75×–1.15×` 区间，并保证喂给底座与 Copilot 的 `human_teleop_goal[:, :3]` 完全一致。

---

## 2. 硬件与传感器规格对齐

### 2.1 机器人本体（Unitree G1 29-DoF）
- **关节顺序**：必须严格对齐 `morphmimic_g1_motion.pt` 内的 `joint_names`（canonical 29-DoF 顺序：`hip` / `knee` / `ankle` / `waist` / `shoulder` / `elbow` / `wrist`），并在底层接口做好 `sdk_joint_idx <-> canonical_joint_idx` 映射表。
- **默认零点与动作缩放**：$q_{\text{default}}^{\text{body}}$ 与 $s_{\text{act}}$（29D）直接从 `morphmimic_g1_motion.pt` 读取，禁止硬编码与 Stage 1 v2 混用。
- **PD 参数**：身体 29 关节采用 `morphmimic_g1_motion.pt` 内记录的 `stiffness / damping / effort_limit`（与 MorphMimic `g1_amber.json` 一致）。

### 2.2 灵巧手（Unitree Dex3-1 右手 7-DoF + 左手 7-DoF）
- **左手**：全程保持自然张开目标 `0.0 rad`。
- **右手**：由标量闭合度 `gripper_cmd ∈ [0, 1]` 线性映射到闭合目标（`rh_targets = gripper_cmd * RIGHT_HAND_CLOSED_TARGETS`，详见 `src/supermimic/tasks/basket/assets.py`）：

| 关节名 | 闭合目标 (rad) | 执行器刚度 / 阻尼 / 力矩上限 |
| :--- | :---: | :---: |
| `right_hand_thumb_0_joint` | `0.0` | `10.0` / `0.30` / `2.45 Nm` |
| `right_hand_thumb_1_joint` | `-0.7` | `6.0` / `0.15` / `0.70 Nm` |
| `right_hand_thumb_2_joint` | `-0.7` | `6.0` / `0.15` / `0.70 Nm` |
| `right_hand_index_0_joint` | `1.0` | `6.0` / `0.15` / `0.70 Nm` |
| `right_hand_index_1_joint` | `1.5` | `6.0` / `0.15` / `0.70 Nm` |
| `right_hand_middle_0_joint` | `1.0` | `6.0` / `0.15` / `0.70 Nm` |
| `right_hand_middle_1_joint` | `1.5` | `6.0` / `0.15` / `0.70 Nm` |

### 2.3 头部第一视角深度相机（Intel RealSense D435i）
- **标称安装外参**（详见 `src/supermimic/tasks/basket/egocentric.py`）：
  - 父连杆：`torso_link`（G1 `head_link` 固连于 `torso_link`）；
  - 位置：`(0.090, 0.0, 0.43) m`（需确认镜头无眉沿遮挡）；
  - 俯角：`47.6°` 向下倾斜（对应官方 URDF `d435_joint` 约 `0.8308 rad`）；
  - 垂直视场角：`fovy = 58.0°`（D435i 深度流标称值）。
- **深度图预处理**（必须与 `preprocess_depth()` 逐行一致）：
  1. D435i 原始深度流（如 640×480 或 424×240，30/60 Hz）中心裁剪为方形（匹配 `fovy = 58°` 的 1:1 纵横比）或按标定内参重投影至 `64×64`（单位：米 `float32`）；
  2. 无效像素（`NaN`、`Inf` 或 `≤ 1e-4 m`）替换为当前技能的 `max_depth_m`；
  3. 截断并线性归一化到 `[0, 1]`：
     - **Skill 1**：`min_depth_m = 0.15`，`max_depth_m = 1.50`；
     - **Skill 2**：`min_depth_m = 0.15`，`max_depth_m = 1.80`。
  4. **真机抗扰余量**：当前扰动版权重已覆盖 `±4 mm` 相机平移、`±1°` 角度偏移、`4 mm` 噪声、`1.5%` 随机空洞、`10%` 边缘空洞、`18 cm` 近距盲区及 `1 帧` 延迟。上机前应实测真机 D435i 帧延迟与盲区，若超出上述范围需按实机统计重做一次 DAgger 微调。

---

## 3. 控制频率与动作合成规范

### 3.1 频率划分
- **高层策略推理循环（50 Hz，`dt = 0.02 s`）**：读取最新深度帧、本体观测与外部 21D 遥操指令，依次执行 Vision Student（Skill 1 / 2）与 MorphMimic 底座推理，更新残差与总动作目标。
- **底层伺服与抓放斜坡（200 Hz，`dt = 0.005 s` 或与 `unitree_sdk2` 底层周期一致）**：下发 `q_target` 与平滑后的 Dex3-1 `rh_targets`；**所有状态机停留计时器（如 60 ms 抓握停留、200 ms 释放停留、120 ms 开合斜坡）必须使用实际调用周期 `dt`**，避免仿真曾踩过的子步计时倍率坑。

### 3.2 残差幅值与过渡融合（`e2e_morphmimic_copilot.py`）
- **Skill 1 残差界**：下肢 `alpha_lower = 0.10`，上肢 `skill1_alpha_upper = 0.60`，其中 `wrist_pitch` / `wrist_yaw` 额外放大 `3.5×`（补足穿拱微调余量）。
- **Skill 2 残差界**：下肢 `alpha_lower = 0.10`，上肢 `alpha_upper = 0.35`。
- **Phase 1 走廊搬运过渡**：
  - 仅保持手臂托举残差（`transit_upper_scale = 0.50`）叠加平滑抬臂偏置（`right_shoulder_pitch: -0.50 / scale`，`right_elbow: -0.40 / scale`，0.40 s 线性拉起）；
  - **所有 `waist_*` 与下肢关节残差必须清零**（`transit_lower_scale = 0.0`，腰部显式置 `0.0`），防止 Skill 1 俯身残差干扰底座正常行走；
  - 进入 Phase 2 时，在 `0.30 s` 内将走廊残差平滑融合进 Skill 2 残差，并在 `0.80 s` 内线性淡出抬臂偏置。

---

## 4. 观测与输入契约

### 4.1 MorphMimic 底座输入
- **`obs_hist`（`930D` = 10 帧 × `93D`，最旧帧在前）**：每帧按顺序拼接
  `[q_rel(29), qd(29), imu_ang_vel_b(3), projected_gravity_b(3), last_base_action(29)]`，
  其中 `q_rel = q_canon - default_joint_pos_s1`。
- **`goal_motion`（`670D` = 未来 10 帧 × `67D`）**：通过 `MotionCommandAdapter`（`src/supermimic/tasks/basket/morphmimic_motion_human.py`）由 `21D` 遥操指令实时生成：
  `[vx, vy, wz (3), left_wrist_pos_b(3), left_wrist_rot6d_b(6), right_wrist_pos_b(3), right_wrist_rot6d_b(6)]`。

### 4.2 Skill 1 / Skill 2 视觉 Student 输入
两个 Student 均使用 `172D` 非特权观测 + `1×64×64` 深度图（内置 `RunningNormalizer`，加载 `best.pt` 时自动恢复均值方差）：

| 切片范围 | 维度 | 内容 | 关键对齐注意 |
| :--- | :---: | :--- | :--- |
| `[0:3]` | 3 | `projected_gravity`（机身系重力投影） | 由 IMU 姿态四元数计算 |
| `[3:6]` | 3 | `base_ang_vel`（机身系角速度） | IMU 陀螺仪原始输出 |
| `[6:49]` | 43 | `joint_pos_rel`（29 身体 + 14 双手关节相对位置） | **Skill 1 用站立默认零点；Skill 2 必须减去持篮预备零点**（`right_shoulder_pitch=-0.80, roll=-0.15, elbow=0.70, wrist_roll=1.50` + 右手闭合目标，见 `e2e_morphmimic_copilot.py`） |
| `[49:92]` | 43 | `joint_vel_rel`（43 关节速度） | 关节编码器速度 |
| `[92:113]` | 21 | `human_teleop_goal` | 当前 21D 遥操指令 |
| `[113:142]` | 29 | `base_action` | 上一拍 MorphMimic 底座输出 |
| `[142:143]` | 1 | `gripper_state` | 当前右手 `gripper_cmd ∈ [0, 1]` |
| `[143:172]` | 29 | `last_action` | 当前技能上一拍原始残差输出（进入 Skill 2 时清零） |

---

## 5. 零特权外围控制与真机人机接口

在仿真中已验证通过 `--zero-privilege` 彻底移除物体/桌面真值（逻辑在 `src/supermimic/tasks/basket/e2e_copilot.py`）。真机上所有外围控制仅依赖视觉 Student 辅助头输出 `priv1_pred(10D)` / `priv2_pred(18D)`（经 `vision_ema_alpha = 0.35` EMA 平滑）与机器人本体：

1. **视觉空间门控 $g_t$**：
   - **Skill 1**：由估计的手掌到提手距离 $\hat{d}_h = \|\text{priv1\_pred}[0:3]\|_2$ 线性映射（`[0.30, 0.45] m` → `[1, 0]`），抓握锁存后强制保持 `1.0`。
   - **Skill 2**：由估计的篮子到桌 B 水平距离 $\hat{d}_{tb} = \|R_{\text{root}} \cdot \text{priv2\_pred}[9:12]\|_{xy}$ 映射（`[0.22, 0.45] m` → `[1, 0]`），持篮或释放后按 `direct_contact_gate = 1.0` 保持激活。
2. **视觉抓握锁存（Phase 0）**：
   - 使用估计距离 $\hat{d}_h < 0.048\text{ m}$ 且提手轴向对齐度 $|\hat{y}_{\text{palm}, z}| > 0.65$，连续满足 `60 ms` 后触发**单向锁存**（闭合斜坡 `120 ms`），防止抓取后手部遮挡导致误松手。
   - **真机增强建议**：保留操作员手柄按键覆盖（人工强制闭手/开手），并可在有触觉/电机电流反馈时增加接触确认以进一步将掉篮率从 `5–8%` 压至 `≤2%`。
3. **视觉释放锁存（仅限 Phase 2）**：
   - 严格门控在 Phase 2（避免搬运途中的深度噪声误触发释放）；
   - 当视觉估计水平误差 $< 0.09\text{ m}$、篮底高度 $\text{priv2\_pred}[12] \in [-0.015, 0.025]\text{ m}$、重建直立度 $> 0.94$，且**机器人本体右手腕线速度 `< 0.12 m/s`、角速度 `< 0.80 rad/s`** 连续保持 `200 ms` 后触发开手并记录退手方向。
   - **真机退手说明**：释放后同样支持操作员按键直接触发，或自动执行两步退手（先垂直下移 `2 cm` 脱出提手下沿，再沿垂直提手方向水平退手 `14 cm`）。
4. **三阶段切换与真实遥操对接**：
   - **仿真与真机的唯一差异**：仿真中的 `SyntheticHumanTeleopOperator` 和 Phase 1→2 走廊导航（判断到桌 B 前）用来模拟人类操作员；**真机上由人类操作员通过手柄 / VR / 外骨骼直接提供 21D 遥操指令**。
   - **Phase 0 → Phase 1**：可自动由视觉提举高度 $\text{priv1\_pred}[9] \ge 0.045\text{ m}$ 且 $\hat{d}_h < 0.08\text{ m}$ 保持 `0.30 s` 触发，也可由操作员按键确认切换。
   - **Phase 1 → Phase 2**：真机推荐由操作员走到桌 B 前、对准桌面后按单键切入 Skill 2（比依赖全局定位更可靠且零外部基建）。
   - **强制安全开关**：必须保留硬件/手柄级 `copilot_enabled` 一键切换开关（拨回 `False` 立即平滑衰减残差至 `0`，退回纯 MorphMimic 底座遥操）及硬件急停。

---

## 6. 软件工程落地路线（下一步实施清单）

1. **抽离纯推理部署模块（不依赖 `mjlab` / MuJoCo）**：
   - 新建独立部署控制器（例如 `src/supermimic/deploy/basket_zero_priv_controller.py`），封装底座、双 Student、深度预处理、EMA、视觉门控、抓放锁存与阶段状态机。
   - 提供标准 `step(robot_state, depth_hw, teleop_goal_21d, operator_cmd) -> (body_q_target_29, rh_q_target_7, diag)` 接口。
2. **ONNX 导出与 50 Hz 延迟/对齐验证**：
   - 导出 Skill 1 / Skill 2 深度 Student 为 ONNX（FP32 / FP16），与 PyTorch 核对 `max_abs_err < 1e-4`。
   - 在目标计算平台（x86 工控机或 Jetson Orin NX）实测单步全链路耗时（目标 `P99 < 10 ms`，为 50 Hz / `20 ms` 留足通信与相机余量）。
3. **仿真闭环等价回归**：
   - 用该独立部署控制器替换评测脚本中的内部调用，在 `seed=123` 跑通零特权闭环，确认与 `e0582df` 指标完全一致，杜绝漏网的仿真依赖。
4. **真机通信桥接**：
   - 对接 `unitree_sdk2`（高频低层状态订阅与 `LowCmd` 下发）、`pyrealsense2`（D435i 深度流异步采集线程）及遥操输入节点（ROS2 / ZMQ）。

---

## 7. 分阶段上机安全检查清单

上机前务必按顺序通过以下 4 个阶段，任一阶段异常立即回退：

| 阶段 | 测试方式 | 验收标准 |
| :--- | :--- | :--- |
| **Stage A：离线回放 & 延迟压测** | 在真机工控机上回放录制好的真机 D435i 深度流 + 虚拟本体状态 | 无 `NaN`/越界，单步推理 `P99 < 10 ms`，深度可视化与仿真训练图分布一致（果篮/桌面在 `0.15–1.80 m` 内清晰可见） |
| **Stage B：吊装空跑** | 机器人挂安全保护架离地，开启零残差（`copilot_enabled=False`）再开启副驾 | 29-DoF 关节映射、符号方向、Dex3-1 7 关节开合方向 100% 正确；切换阶段无动作跳变 |
| **Stage C：地面零残差遥操** | `copilot_enabled=False`，纯 MorphMimic 底座地面行走、转向与伸手 | 行走稳健、急停与副驾使能开关响应正常 |
| **Stage D：视觉副驾实景闭环** | 桌 A/桌 B 放置 `~1.1 kg` 提手果篮，先仅开 `Skill 1`（`alpha` 可从 `50%` 逐步拉到 `100%`），再串接 `Transit + Skill 2` | 视觉门控与抓放锁存触发时机合理，无剧烈碰桌或自碰撞，操作员随时可一键切回纯底座 |

---

## 8. 新版/微调 MorphMimic 底座快速对接 SOP（供上机电脑本地 AI 直接执行）

如果上机电脑运行的 MorphMimic 底座已经做过细微调整并重训（与 `checkpoints/morphmimic_v01/morphmimic_g1_motion.pt` 权重不一致），**严禁直接将旧 Copilot 权重叠加到新底座上**。请本地 AI 按以下 4 步完成核对、拆包、对接或快速适配重训：

### Step 1：核对新版底座与旧版 `morphmimic_g1_motion.pt` 的差异
将真机端新版 MorphMimic 的 `policy.onnx` 与 `g1_amber.json` 拷贝到 `checkpoints/morphmimic_v02/`，在 `supermimic/` 仓库根目录运行拆包与比对脚本：

```bash
uv run python - <<'PY'
import torch
from supermimic.tasks.basket.morphmimic_base import FrozenMorphMimicMotionBase

old_pt = "checkpoints/morphmimic_v01/morphmimic_g1_motion.pt"
new_onnx = "checkpoints/morphmimic_v02/policy.onnx"
new_json = "checkpoints/morphmimic_v02/g1_amber.json"
out_pt = "checkpoints/morphmimic_v02/morphmimic_g1_motion_v2.pt"

base_new = FrozenMorphMimicMotionBase.from_onnx_and_json(new_onnx, new_json, device="cpu")
base_new.save_unpacked(out_pt, json_path=new_json)
print("Saved unpacked base:", out_pt)

base_old = FrozenMorphMimicMotionBase.from_unpacked_pt(old_pt, device="cpu")
print("joint_names identical:", base_old.joint_names == base_new.joint_names)
print("max |default_q diff|:", float((base_old.default_joint_pos - base_new.default_joint_pos).abs().max()))
print("max |action_scale diff|:", float((base_old.action_scale - base_new.action_scale).abs().max()))
PY
```

### Step 2：挂新底座跑一轮零样本基线（2 分钟）
先直接用现有 `speed_dr_v1` 权重挂新底座跑 32-env 零特权评估，判断微调带来的掉点幅度：

```bash
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 uv run python -m supermimic.scripts.eval_basket_e2e_vision_copilot \
  --morphmimic-pt-path checkpoints/morphmimic_v02/morphmimic_g1_motion_v2.pt \
  --handoff-min-lift-m 0.045 --episode-length-s 42 --num-envs 32 --seed 123 \
  --vision-only --zero-privilege \
  --skill1-teacher logs/rsl_rl/g1_basket_copilot_v1/2026-12-17_16-20-20_morphmimic_s1_speed_dr_v1/model_1748.pt \
  --skill2-teacher logs/rsl_rl/g1_basket_place_copilot_v1/2026-12-17_16-29-17_morphmimic_s2_speed_dr_v1/model_1548.pt \
  --skill1-vision logs/vision_student/morphmimic_s1_depth_64px_s42_speed_dr_v1/best.pt \
  --skill2-vision logs/vision_student/morphmimic_s2_depth_64px_s42_speed_dr_v1/best.pt
```

- 若 `RetrSuc ≥ 65%` 且 `Fell = 0%`、碰桌 `< 0.5%`，说明新旧底座差异很小，可直接进入 **Step 4** 真机外挂对接；
- 若出现明显掉点、碰桌或掉篮，立即执行 **Step 3**（约 45 分钟完成完整适配重训）。

### Step 3：针对新底座的 45 分钟快速适配重训（单卡 GPU）
1. **续训 Skill 1 / Skill 2 State Teacher**（从现有 `speed_dr_v1` 续训 350 iters，约 18 分钟）：
```bash
# Skill 1
CUDA_VISIBLE_DEVICES=0 uv run python -m supermimic.scripts.train_basket_morphmimic_copilot \
  --env.scene.num-envs 2048 \
  --env.actions.body-residual.morphmimic-pt-path checkpoints/morphmimic_v02/morphmimic_g1_motion_v2.pt \
  --env.actions.body-residual.speed-scale-range '(0.75,1.25)' \
  --agent.resume True \
  --agent.load-run 2026-12-17_16-20-20_morphmimic_s1_speed_dr_v1 \
  --agent.load-checkpoint model_1748.pt \
  --agent.run-name morphmimic_s1_v2base_adapt \
  --agent.max-iterations 350 --agent.save-interval 100 --agent.logger tensorboard

# Skill 2
CUDA_VISIBLE_DEVICES=0 uv run python -m supermimic.scripts.train_basket_morphmimic_place_copilot \
  --env.scene.num-envs 2048 \
  --env.actions.body-residual.morphmimic-pt-path checkpoints/morphmimic_v02/morphmimic_g1_motion_v2.pt \
  --env.actions.body-residual.speed-scale-range '(0.75,1.25)' \
  --agent.resume True \
  --agent.load-run 2026-12-17_16-29-17_morphmimic_s2_speed_dr_v1 \
  --agent.load-checkpoint model_1548.pt \
  --agent.run-name morphmimic_s2_v2base_adapt \
  --agent.max-iterations 350 --agent.save-interval 100 --agent.logger tensorboard
```
2. **蒸馏新版 Depth Student（各 80 轮 DAgger，约 10 分钟）**：将上述新生成的两个 `model_*.pt` 分别传入 `train_basket_vision_student` 与 `train_basket_place_vision_student`（同时传 `--morphmimic-pt-path checkpoints/morphmimic_v02/morphmimic_g1_motion_v2.pt`、深度/场景扰动与 `--speed-scale-min 0.75 --speed-scale-max 1.25`）。

### Step 4：在真机已有 MorphMimic 主循环中外挂 Copilot（最小侵入接法）
无需在真机端安装 `mjlab` 或 MuJoCo。只需引入本仓库的任务无关通用包 `src/supermimic/copilot/`（纯 PyTorch）：

1. **初始化（启动一次）**：
   - 加载 `EgocentricVisionStudent`（Skill 1：`priv_dim=10, max_depth_m=1.50`；Skill 2：`priv_dim=18, max_depth_m=1.80`）及各自 `best.pt`；
   - 初始化 `VisionEstimateEMA(alpha=0.35)` 与 `OneWayDwellLatch(dwell_s=0.06, step_dt=dt, ramp_time_s=0.12)`；
   - 按第 3.2 节构造 `alpha_s1`（上肢 `0.60`、`wrist_pitch/yaw × 3.5`、下肢 `0.10`）和 `alpha_s2`（上肢 `0.35`、下肢 `0.10`）。
2. **每个 50 Hz 控制周期（嵌入真机 MorphMimic 循环中）**：
   - 从 D435i 取最新深度帧并调用 `preprocess_depth(depth_bhw1, 0.15, max_d)`；
   - 按第 4.2 节拼装 `172D` 非特权向量（注意：Skill 2 必须减去持篮预备零点；`human_teleop_goal[:, :3]` 必须等于送给底座的实际 `(vx, vy, wz)`；`base_action` 为真机 MorphMimic 底座本拍输出）；
   - 调用 `raw_res, priv_pred = student(img, proprio)` 并经 `VisionEstimateEMA` 平滑；
   - 用 `compute_linear_spatial_gate(...)` 计算门控 $g_t$，用 `compose_residual_action(base_action, raw_res, g_t, alpha)` 合成最终 `total_action`（若硬件开关 `copilot_enabled=False`，直接置残差为 `0`）；
   - 用 `q_target = q_default + action_scale * total_action` 下发给真机底层伺服（**不要对 `q_target` 外挂重度低通滤波**）；右手 Dex3-1 目标由 `OneWayDwellLatch` 或操作员按键覆盖驱动。
3. **给上机电脑本地 AI 的直接指令模板**：
   > “请先阅读 `docs/real_robot_deployment_guide.md` 全文（尤其是第 2–5 节和第 8 节）以及 `src/supermimic/copilot/`。请帮我检查本机真机项目正在运行的 MorphMimic `policy.onnx` 与 `g1_amber.json` 是否与 `checkpoints/morphmimic_v01/morphmimic_g1_motion.pt` 一致；然后按第 8 节 Step 4 将 `EgocentricVisionStudent` 残差叠加、D435i `64×64` 深度预处理、零特权门控与抓放锁存接入本机真机控制循环，并保留 `copilot_enabled` 一键安全回退开关。”
