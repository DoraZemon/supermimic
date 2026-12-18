# Unitree G1 + Dex3-1 + D435i 零特权视觉副驾真机部署指南

更新日期 2026-12-18，分支 `experiment/basket-v1`，适用发布包 `morphmimic_basket_v1`。

## 0. 真机电脑拉取后先离线检查

**本版本交付了修正时序的仿真、独立网络推理、双技能观测构造、参考回放和可选 ONNX 导出。默认全程不连接硬件，不发电机命令。** 现场的 SDK、D435i、遥操接入、带载保护与人工接管需在已有真机程序内完成。第 7 节给出验证顺序。历史成功率属于旧计时实现，修复后的数据请看[时序复测](morphmimic_vision_handoff.md#timing)。

在真机电脑已有 Git 仓库根目录（能看到 pyproject.toml 和 release_weights）执行。使用该机对应的环境脚本，路径不同时替换第一行。先确认工作区干净，有本地改动时先保留，分叉时不要强制覆盖。

```bash
source /home/zsz/zhengshaozheng/supermimic/env.sh
git status -sb
git fetch origin
git switch experiment/basket-v1
git pull --ff-only origin experiment/basket-v1
git log -1 --oneline
```

**已有本项目环境**可直接运行以下检查。无需同步训练日志或下载 Teacher。

```bash
env -u PYTHONPATH uv run --frozen --no-sync python -m supermimic.deploy.preflight
# 有 CUDA 的目标平台另跑
env -u PYTHONPATH uv run --frozen --no-sync python -m supermimic.deploy.preflight --device cuda --repeats 50
```

**仅有真机 MorphMimic 环境**时，可以使用已有的 Python 3.11+、PyTorch 和 NumPy，无需在工控机安装 mjlab、MuJoCo 或训练环境。先激活真机环境，再从本仓库根目录运行下式，显式选择该环境的 Python。该命令只为这一个进程指定本仓库源码位置。

```bash
PYTHONPATH="$PWD/src" uv run --no-project --python "$(command -v python)" python -m supermimic.deploy.preflight
```

通过标准为输出 `PASS`，三个权重的 SHA-256 与清单一致，参考帧的底座、两个动作头和两个辅助头分别满足 FP32 最大绝对误差 < 1e-4。报错时先核对源码、发布包版本、输入顺序、设备精度。P99 只覆盖预先放在设备上的输入检查、深度预处理与三网络推理，未计入相机传输、IK 和通信。该检查不能确认真机已有底座、手指反馈、闭环时序或安全性。

**时序选择**　当前仿真基准为停留 60 ms、闭合 200 ms，扰动下完成 59/96 次。40/120 ms 完成 65/96 次，仍掉篮 9 次。60/120 ms 完成 57/96 次，掉篮 7 次。优先在影子模式对照这三组，正式带载前要验证手指响应和握持反馈。随包 8 帧来自一次进入 Skill 2 后掉篮的仿真轨迹，专用于数值校验。

## 1. 系统总览与所需权重

整套系统采用**冻结底层全身运动底座 + 模块化视觉残差副驾 + 零特权外围状态机**架构，四个视觉开关替代副驾外围的物体真值。仿真中的合成遥操仍使用提手与篮子真值，走廊依赖全局位姿，实机由操作员输入替代。

$$
q_{\text{target}}^{\text{body}} = q_{\text{default}}^{\text{body}} + s_{\text{act}} \odot \Big( a_t^{\text{base}} + g_t \cdot \alpha_{\text{skill}} \odot \tanh(\Delta a_t^{\text{vision}}) \Big)
$$

真机部署仅需以下 3 个模型权重文件（约 43 MB）：

| 组件 | 推荐权重路径（已随 Git 同步） | 输入 | 输出 |
| :--- | :--- | :--- | :--- |
| **Stage 1 全身底座**（冻结 MorphMimic `v0.1` `action_motion`） | `release_weights/morphmimic_basket_v1/morphmimic_g1_motion.pt` | `930D` 本体 10 帧历史 + `670D` 未来 10 帧运动目标 | `29D` 身体基础动作 $a_t^{\text{base}}$ |
| **Skill 1 视觉副驾**（桌 A 抓取提举，深度+场景+多速度加固版） | `release_weights/morphmimic_basket_v1/skill1_vision_depth_speed_dr.pt` | `1×64×64` 深度图（`0.15–1.50 m`）+ `172D` 本体/遥操向量 | `29D` 残差 $\Delta a_t$ + `10D` 辅助几何估计 `priv1_pred` |
| **Skill 2 视觉副驾**（桌 B 居中放置与两步退手，深度+场景+多速度加固版） | `release_weights/morphmimic_basket_v1/skill2_vision_depth_speed_dr.pt` | `1×64×64` 深度图（`0.15–1.80 m`）+ `172D` 本体/遥操向量 | `29D` 残差 $\Delta a_t$ + `18D` 辅助几何估计 `priv2_pred` |

> **说明**：以上 3 个推理权重及 2 个续训用 Teacher 权重均已打包在 `release_weights/morphmimic_basket_v1/`（共约 55 MB，随 Git 直接拉取，无需手动拷贝）。
> **推理平滑与遥操速度注意**（2026-12-17 实测结论）：
> - **不要对总目标 `q_target` 外挂重度低通滤波**：原始 `raw` 输出平均单拍变化仅 `0.0084 rad`（~0.48°/步）、上肢速度 RMS `0.37 rad/s`，已足够平顺；训练后外挂重度滤波会破坏底座闭环相位裕度，反而引发过冲和碰桌。
> - **遥操速度建议做死区映射与上限保护**：避开 MorphMimic 底座极低速（`≤0.50×`）迈步死区，保留零指令与停止语义，按实机空载验证结果确定可用速度范围，并保证喂给底座与 Copilot 的 `human_teleop_goal[:, :3]` 完全一致。

---

## 2. 硬件与传感器规格对齐

### 2.1 机器人本体（Unitree G1 29-DoF）
- **关节顺序**：必须严格对齐 `morphmimic_g1_motion.pt` 内的 `robot_json.canonical_joint_names`（canonical 29-DoF 顺序：`hip` / `knee` / `ankle` / `waist` / `shoulder` / `elbow` / `wrist`），并在底层接口做好 `sdk_joint_idx <-> canonical_joint_idx` 映射表。
- **默认零点与动作缩放**：$q_{\text{default}}^{\text{body}}$ 与 $s_{\text{act}}$（29D）直接从 `morphmimic_g1_motion.pt` 读取，禁止硬编码与 Stage 1 v2 混用。
- **PD 参数**：身体 29 关节采用 `morphmimic_g1_motion.pt` 内 `robot_json.pd` 记录的 `kp / kd / effort_limit` 作为仿真参考，与实机配置和限值另行核对。

### 2.2 灵巧手（Unitree Dex3-1 右手 7-DoF + 左手 7-DoF）

下列目标及增益对应仿真资产，实际关节符号、允许范围和保护阈值需按本机配置核实。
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
- **底层伺服与抓放斜坡（200 Hz，`dt = 0.005 s` 或与 `unitree_sdk2` 底层周期一致）**：下发 `q_target` 与平滑后的 Dex3-1 `rh_targets`；**所有状态机停留计时器（如 60 ms 抓握停留、200 ms 释放停留、200 ms 闭合和 120 ms 张开斜坡）必须使用实际调用周期 `dt`**，避免仿真曾踩过的子步计时倍率坑。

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
| `[6:49]` | 43 | `joint_pos_rel`（43 维仿真树顺序，左手位于右臂之前） | **Skill 1 用站立默认零点；Skill 2 必须减去持篮预备零点**（`right_shoulder_pitch=-0.80, roll=-0.15, elbow=0.70, wrist_roll=1.50` + 右手闭合目标，见 `e2e_morphmimic_copilot.py`） |
| `[49:92]` | 43 | `joint_vel_rel`（43 关节速度） | 关节编码器速度 |
| `[92:113]` | 21 | `human_teleop_goal` | 前一拍送到底座的实际 21D 遥操指令，含速度缩放 |
| `[113:142]` | 29 | `base_action` | 上一拍 MorphMimic 底座输出 |
| `[142:143]` | 1 | `gripper_state` | 当前右手 `gripper_cmd ∈ [0, 1]` |
| `[143:172]` | 29 | `last_action` | 当前技能上一拍原始残差输出（进入 Skill 2 时清零） |

---

## 5. 零特权外围控制与真机人机接口

仿真 `--zero-privilege` 替换空间门控、提举交接、抓握与释放四处直接真值判定（逻辑在 `src/supermimic/tasks/basket/e2e_copilot.py`）。真机上所有外围控制仅依赖视觉 Student 辅助头输出 `priv1_pred(10D)` / `priv2_pred(18D)`（经 `vision_ema_alpha = 0.35` EMA 平滑）与机器人本体：

1. **视觉空间门控 $g_t$**：
   - **Skill 1**：由估计的手掌到提手距离 $\hat{d}_h = \|\text{priv1\_pred}[0:3]\|_2$ 线性映射（`[0.30, 0.45] m` → `[1, 0]`），抓握锁存后强制保持 `1.0`。
   - **Skill 2**：由估计的篮子到桌 B 水平距离 $\hat{d}_{tb} = \|R_{\text{root}} \cdot \text{priv2\_pred}[9:12]\|_{xy}$ 映射（`[0.22, 0.45] m` → `[1, 0]`），持篮或释放后按 `direct_contact_gate = 1.0` 保持激活。
2. **视觉抓握锁存（Phase 0）**：
   - 使用估计距离 $\hat{d}_h < 0.048\text{ m}$ 且提手轴向对齐度 $|\hat{y}_{\text{palm}, z}| > 0.65$，连续满足 `60 ms` 后触发**单向锁存**（当前仿真默认闭合斜坡 `200 ms`，张开 `120 ms`），防止抓取后手部遮挡导致误松手。
   - **真机增强建议**：保留操作员手柄按键覆盖（人工强制闭手/开手），并可在有触觉/电机电流反馈时增加接触确认并实测掉篮率。
3. **视觉释放锁存（仅限 Phase 2）**：
   - 严格门控在 Phase 2（避免搬运途中的深度噪声误触发释放）；
   - 当视觉估计水平误差 $< 0.09\text{ m}$、篮底高度 $\text{priv2\_pred}[12] \in [-0.015, 0.025]\text{ m}$、重建直立度 $> 0.94$，且**机器人本体右手腕线速度 `< 0.12 m/s`、角速度 `< 0.80 rad/s`** 连续保持 `200 ms` 后触发开手并记录退手方向。
   - **真机退手说明**：释放后同样支持操作员按键直接触发，或自动执行两步退手（先垂直下移 `2 cm` 脱出提手下沿，再沿垂直提手方向水平退手 `14 cm`）。
4. **三阶段切换与真实遥操对接**：
   - **遥操来源与阶段确认**：仿真中的 `SyntheticHumanTeleopOperator` 和 Phase 1→2 走廊导航（判断到桌 B 前）用来模拟人类操作员；**真机上由人类操作员通过手柄 / VR / 外骨骼直接提供 21D 遥操指令**。
   - **Phase 0 → Phase 1**：可自动由视觉提举高度 $\text{priv1\_pred}[9] \ge 0.045\text{ m}$ 且 $\hat{d}_h < 0.08\text{ m}$ 保持 `0.30 s` 触发，也可由操作员按键确认切换。
   - **Phase 1 → Phase 2**：真机推荐由操作员走到桌 B 前、对准桌面后按单键切入 Skill 2（比依赖全局定位更可靠且零外部基建）。
   - **强制安全开关**：必须保留硬件/手柄级 `copilot_enabled` 一键切换开关（实机需在各阶段单独验证接管过渡和手指状态）及硬件急停。

---

## 6. 影子推理与时序对齐

- [inference.json](../release_weights/morphmimic_basket_v1/inference.json) 包含底座 `body_names`、Student `student_names` 及两套 43D 零点。用 `joint_indices(sdk_names, model.manifest["student_names"])` 得到索引，再对 q 和 qd 做相同重排。左手的中指排在食指前，右手顺序相反，不可直接拼接身体和双手。核对符号、弧度、IMU 坐标、四元数 wxyz、Rot6D 行主序。
- [BasketShadow](../src/supermimic/deploy/basket.py) 复用发布网络，不含硬件线程。用 `build_observation(..., q_default=model.defaults[i], ...)` 构造两组输入，`i=0/1`。本拍使用当前本体和最近一次执行后保存的遥操、底座动作、手指闭合度及原始残差。首次历史动作置零，Skill 2 的上一动作在切入时清零。930D 历史首次用同一帧填满。新底座动作只用于本拍合成和下一拍观测。
- 从真机现有程序提供历史与 670D 参考目标。所有张量在同一设备，使用 float32、显式批次维度。仅记录输出，不要直接将 `raw1/raw2` 或 `base` 发给电机。

```python
from supermimic.deploy.basket import BasketShadow

model = BasketShadow(device="cpu")  # 初始化一次
# depth_m [B,64,64,1]，obs1/obs2 [B,172]，history [B,930]，goal [B,670]
pred = model.predict(depth_m, obs1, obs2, history, goal)
# base, raw1, aux1, raw2, aux2，均为网络层输出，未执行门控、锁存、交接和 PD
```

- 在采集端使用同一单调时钟域的时间戳，按实测延迟预算初始化 `DepthFrameGuard(max_age_s=...)`。先调用 `check(now=..., captured=...)`，返回 False 表示重复帧，异常表示时间戳无效、过期或乱序。异常时清除待触发计时，禁止新抓放并通知接管，已持物时不能自动松手。禁止将重复的旧图像计作多次独立确认。现有 `predict` 拒绝全无效深度和非有限状态，帧龄与掉线处理需接入端实现。仿真每 20 ms 更新一次策略，每 5 ms 调一次抓放控制，60 ms 连续就绪对应 12 个子步，闭合斜坡按 40 个子步计。不同调用频率应按实际经过时间累计。
- 可选导出在安装了 onnx、onnxscript 的训练机环境执行。输出路径必须为新目录，固定 batch=1，FP32。每个图先用 ONNX ReferenceEvaluator 核对参考帧。三个图的输入分别为 history/goal、**已按各自量程归一化的** depth [1,1,64,64] / proprio [1,172]。目标运行时和其他精度还需独立复测。

```bash
env -u PYTHONPATH uv run --frozen --no-sync python -m supermimic.deploy.export_onnx --out "$HOME/data/basket-onnx-$(date +%Y%m%d-%H%M%S)"
```

## 7. 分阶段验证顺序

| 阶段 | 核对内容 | 进入下一步之前 |
|---|---|---|
| 0 仿真 | 固定权重、种子、抓握时序及扰动，复测并记录掉篮、碰撞、跌倒 | 时序或性能异常先归因，保留旧版对照 |
| 1 离线 | 先通过第 0 节，再采集真实深度、本体、遥操、帧号和时间戳 | 核对视野、空洞、坐标、速度映射，测量 50 Hz 循环时延、超时和传感器帧龄 |
| 2 影子 | 使用已经验证的真机底座，只记录副驾输出和触发建议 | 逐帧核对输入、关节目标、饱和比例、门控与抓放判据，断流测试通过 |
| 3 保护架 | 由现场负责人按本机手册验证防跌落、硬件急停、遥操看门狗、通信故障和接管 | 逐项核对 29 身体及双手映射、方向、限位和模式切换。禁止带载 |
| 4 空载 | 先验证纯底座站立、起停、转向、伸手及接管 | 底座稳定，实际速度边界与故障处理已确认 |
| 5 桌 A | 先只记录定位，再受保护验证伸手、人工确认闭手、原地轻载提举 | 以手指反馈或操作员确认实际握持，单纯锁存不能证明承载 |
| 6 桌 B | 独立验证对准、下放和两步退手，初期人工确认释放 | 篮底支撑、桌沿净空、松手后稳定和撤手均可重复 |
| 7 串联 | 逐步验证负载，操作员确认进入搬运、切换 Skill 2 和释放 | 记录失败、接管、碰撞及最终稳定误差，异常即中止并复查 |

**切勿把仿真开关当作硬件急停。** `copilot_enabled=False` 在当前 E2E 中清零身体残差，手指和阶段逻辑仍可运行。真机需独立管理身体辅助、闭手、释放、阶段切换权限。旧帧或异常输入禁止触发新的自动抓放。持篮时不能因视觉掉线自动松手。底座失稳、通信中断和硬件急停由现场验证过的保护流程处理。退出至阻尼可能导致倒下，参阅 [Unitree 官方真机示例](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/deploy/deploy_real/README.md) 和当前固件手册。

## 8. 新版/微调 MorphMimic 底座快速对接 SOP（供上机电脑本地 AI 直接执行）

如果上机电脑运行的 MorphMimic 底座已经做过细微调整并重训（与 `checkpoints/morphmimic_v01/morphmimic_g1_motion.pt` 权重不一致），**严禁直接将旧 Copilot 权重叠加到新底座上**。请本地 AI 按以下 4 步完成核对、拆包、对接或快速适配重训：

### Step 1：核对新版底座与旧版 `morphmimic_g1_motion.pt` 的差异
将真机端新版 MorphMimic 的 `policy.onnx` 与 `g1_amber.json` 拷贝到 `checkpoints/morphmimic_v02/`，在 `supermimic/` 仓库根目录运行拆包与比对脚本：

```bash
uv run python - <<'PY'
import torch
from supermimic.copilot.motion_policy import FrozenMorphMimicMotionBase

old_pt = "release_weights/morphmimic_basket_v1/morphmimic_g1_motion.pt"
new_onnx = "checkpoints/morphmimic_v02/policy.onnx"
new_json = "checkpoints/morphmimic_v02/g1_amber.json"
out_pt = "checkpoints/morphmimic_v02/morphmimic_g1_motion_v2.pt"

base_new = FrozenMorphMimicMotionBase.from_onnx_and_json(new_onnx, new_json, device="cpu")
base_new.save_unpacked(out_pt, json_path=new_json)
print("Saved unpacked base:", out_pt)

base_old = FrozenMorphMimicMotionBase.from_unpacked_pt(old_pt, device="cpu")
def joint_names(path):
    return torch.load(path, weights_only=True, map_location="cpu")["robot_json"]["canonical_joint_names"]
print("joint_names identical:", joint_names(old_pt) == joint_names(out_pt))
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
  --skill1-teacher release_weights/morphmimic_basket_v1/skill1_teacher_speed_dr.pt \
  --skill2-teacher release_weights/morphmimic_basket_v1/skill2_teacher_speed_dr.pt \
  --skill1-vision release_weights/morphmimic_basket_v1/skill1_vision_depth_speed_dr.pt \
  --skill2-vision release_weights/morphmimic_basket_v1/skill2_vision_depth_speed_dr.pt
```

- 若 `RetrSuc ≥ 65%` 且 `Fell = 0%`、碰桌 `< 0.5%`，可进入 **Step 4** 继续做离线与影子验证，不能据此启用电机控制；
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

### Step 4 先验证底座适配，再接入主循环

默认 `preflight` 只验收原版发布包。更换底座时保留原包和校验清单，另外建立新版关节配置、回放样本和仿真基线。关节名、PD、动作缩放相同也无法证明策略等价。按第 6–7 节执行影子对照与分阶段验证，禁止跳过控制和硬件安全测试。
