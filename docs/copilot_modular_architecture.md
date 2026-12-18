# Humanoid Residual Copilot 模块化与跨任务迁移架构

更新日期：2026-12-18

部署补充见[真机指南](real_robot_deployment_guide.md)。`supermimic.copilot.motion_policy` 现在承载独立的冻结底座网络，原 `tasks/basket/morphmimic_base.py` 保留仿真绑定和兼容导出。双技能离线回放入口为 `supermimic.deploy.preflight`。下文跨任务复用指架构设计预期。当前 21D 接口的运动参考生成实现了右臂 IK，双手搬箱仍需左臂适配和跨任务验证。

核心通用包：`src/supermimic/copilot/`  
果篮任务示例：`src/supermimic/tasks/basket/`

本文档将当前果篮搬运任务中的 Copilot 体系拆分为 **4 个清晰层次**，明确标出哪些模块**完全与任务无关（100% 跨任务复用）**、哪些只需**改配置/重训权重**、哪些属于**任务专属层**，并给出换新任务时的最小改造清单。

---

## 1. 四层模块化总览

```mermaid
flowchart TD
  subgraph L3["L3 · 任务专属层（换任务时唯一需要新增/替换）"]
    T_OBJ["场景资产 & 物体位姿/接触传感器"]
    T_REW["Tier 2/3 任务奖励 & 终止条件"]
    T_OBS["特权观测切片（Teacher 训练期）"]
    T_FSM["多阶段串联状态机 & 合成遥操脚本"]
  end

  subgraph L2["L2 · 视觉感知与技能策略层（框架 100% 复用，权重按技能重训）"]
    V_NET["EgocentricVisionStudent (CNN + MLP + Aux Head)"]
    V_DAG["Online DAgger 蒸馏管线 (State Teacher -> Depth Student)"]
    V_CAM["D435i 头部相机配置 + DepthStream 扰动 + 外参抖动"]
  end

  subgraph L1["L1 · 通用副驾内核层（100% 跨任务复用，零任务假设）"]
    C_GATE["空间门控 compute_linear_spatial_gate"]
    C_RES["有界残差合成 compose_residual_action"]
    C_LATCH["零特权外围原语 VisionEstimateEMA / OneWayDwellLatch / quat_from_axis_in_frame"]
    C_REW["Tier 1 通用人形稳定奖励 build_shared_humanoid_copilot_rewards"]
  end

  subgraph L0["L0 · 机器人与冻结全身底座层（100% 跨任务复用，免重训）"]
    B_BASE["FrozenMorphMimicMotionBase (930D 历史 + 670D 未来目标 -> 29D)"]
    B_ADAPT["MotionCommandAdapter (21D 遥操 -> 670D 运动指令)"]
    B_ROBOT["Unitree G1 29-DoF + Dex3-1 14-DoF 机器人模型与 PD 参数"]
  end

  L3 --> L2
  L2 --> L1
  L1 --> L0
```

核心控制公式贯穿 L0–L2，**对所有全身移动操作任务完全一致**：

$$
a_t^{\text{body}} = \underbrace{a_t^{\text{base}}(s_t^{\text{proprio}}, u_t^{\text{human}})}_{\text{L0 冻结底座}} + \underbrace{g_t}_{\text{L1 空间门控}} \cdot \underbrace{\alpha_{\text{skill}}}_{\text{L1 上下肢残差界}} \odot \tanh\!\Big(\underbrace{\Delta a_t^{\text{vision}}(I_t^{\text{depth}}, s_t^{\text{proprio}}, u_t^{\text{human}})}_{\text{L2 视觉副驾}}\Big)
$$

---

## 2. 各层次模块职责、代码位置与实际作用

### L0：机器人与冻结全身底座层（完全任务无关，跨任务免重训）

| 模块 | 代码位置 | 输入 / 输出 | 工作效果（去掉它会怎样） |
| :--- | :--- | :--- | :--- |
| **G1 + Dex3-1 资产与 PD** | `tasks/basket/morphmimic_base.py`<br>`tasks/basket/assets.py` | 29 身体关节 + 14 手指关节配置 | 统一仿真与真机关节顺序、动作缩放与力矩上限 |
| **冻结全身运动底座** | `FrozenMorphMimicMotionBase` | `930D` 10 帧历史 + `670D` 运动目标 → `29D` | 负责全身平衡、行走、转向与粗略伸手；**去掉它**，Stage 2 必须从零学双足平衡，样本效率下降 10× 以上 |
| **21D → 670D 遥操适配器** | `MotionCommandAdapter` | 21D 遥操指令（底盘速度 + 双手位姿）→ `670D` | 把任意人类遥操输入翻译为底座理解的未来参考轨迹，与操作物体无关 |

### L1：通用副驾内核层（完全任务无关，`src/supermimic/copilot/`）

| 模块 | 代码位置 | 核心接口 | 工作效果（去掉它会怎样） |
| :--- | :--- | :--- | :--- |
| **空间门控** | `copilot/control.py` | `compute_linear_spatial_gate(dist, dist_on, dist_off, force_on)` | 远离操作目标时 $g_t \to 0$，保证人类纯遥操不被干扰；靠近目标或已锁存时 $g_t \to 1$ 接管微调 |
| **有界残差合成** | `copilot/control.py` | `compose_residual_action(base, raw_res, gate, alpha)` | 用 `tanh` + 不对称上下肢界 $\alpha$ 锁死副驾干预上限，防止残差破坏双足稳定性 |
| **EMA 预测滤波** | `copilot/control.py` | `VisionEstimateEMA(alpha=0.35)` | 平滑单帧深度噪声导致的几何预测抖动；**去掉它**，零特权门控与锁存容易误触发 |
| **单向停留锁存器** | `copilot/control.py` | `OneWayDwellLatch(dwell_s, step_dt, ramp_time_s)` | 连续就绪满 `dwell_s` 后单向锁存并平滑拉升执行器指令，避免抓握后手部遮挡导致误松手 |
| **局部轴向姿态重建** | `copilot/control.py` | `quat_from_axis_in_frame(frame_quat_w, axis_in_frame)` | 仅用本体姿态 + 视觉预测的把手/边缘轴向重建直立坐标系，用于零特权对齐与撤手方向 |
| **Tier 1 通用人形奖励** | `tasks/basket/copilot_env_cfg.py` | `build_shared_humanoid_copilot_rewards(...)` | 站姿稳定、关节限位、动作平滑、远离目标最小干预惩罚、碰桌/碰撞惩罚；所有操作任务直接复用 |

### L2：视觉感知与蒸馏层（框架 100% 复用，`src/supermimic/copilot/`）

| 模块 | 代码位置 | 核心接口 | 工作效果（去掉它会怎样） |
| :--- | :--- | :--- | :--- |
| **头部 D435i 相机与外参抖动** | `copilot/perception.py` | `make_g1_head_camera_cfg`、`add_mount_jitter` | 提供统一的第一视角深度输入与每回合相机安装误差随机化 |
| **深度预处理与 Sim2Real 扰动流** | `copilot/perception.py` | `DepthNoiseCfg`、`DepthStream`、`build_vision_input` | 统一归一化 `[min_d, max_d] -> [0, 1]`，并注入高斯噪声、随机/边缘空洞、近距盲区与 1–2 帧延迟；**去掉它**，Student 对真机深度空洞与延迟极度脆弱 |
| **通用视觉 Student 网络** | `copilot/vision_policy.py` | `EgocentricVisionStudent(in_channels, image_size, proprio_dim, action_dim, priv_dim)` | 4 层 CNN + 本体 `RunningNormalizer` + MLP 主干 + 双头（动作头 + 辅助几何预测头）；辅助头既正则化表征，又直接驱动 L1 零特权外围控制 |
| **Online DAgger 蒸馏管线** | `scripts/train_basket*_vision_student.py` | `VisionDAggerBuffer` + $\beta$ 衰减循环 | 通用两阶段蒸馏范式（先训练 State Teacher，再蒸馏单目深度 Student），换任务只需换 env 与 `split_obs` 函数 |

### L3：任务专属层（`src/supermimic/tasks/<task_name>/`）

仅包含与**当前具体物体和工位**强绑定的内容：
1. **物体与场景资产**：例如果篮质量/惯量/提手 site、桌 A / 桌 B 尺寸与接触传感器（`tasks/basket/assets.py`）。
2. **特权观测定义与切片**：Teacher 训练期读取的物体相对位姿（如 Skill 1 的 10D 提手位姿、Skill 2 的 18D 桌 B 相对位姿），以及对应的 `split_*_teacher_obs`（`tasks/basket/vision_student.py`）。
3. **Tier 2 / Tier 3 任务奖励**：直接接触物体的保持奖励（如保持果篮直立）与工位目标奖励（如穿拱抓取、桌 B 居中轻放与两步退手）。
4. **合成人类遥操与多阶段编排**：训练/评测用的合成操作员轨迹（`SyntheticHumanTeleopOperator`）、阶段切换逻辑及抓放具体几何阈值（真机上由真实遥操与按键替代）。

---

## 3. 跨任务迁移矩阵（换任务时改什么？）

| 层次与组件 | 复用程度 | 换任务时的具体操作 |
| :--- | :---: | :--- |
| **L0：MorphMimic 底座 & 21D→670D 适配器** | **100% 直接复用** | **无需重训、无需改代码**（仅在换机器人本体时更换） |
| **L1：空间门控、残差合成、EMA、单向锁存、Tier 1 奖励** | **100% 直接复用** | 直接 `from supermimic.copilot import ...`，按任务微调距离门限与 $\alpha$ |
| **L2：D435i 相机、`DepthStream`、`EgocentricVisionStudent` 网络** | **代码 100% 复用** | 按新任务调整 `max_depth_m` 与 `priv_dim`，**用新任务数据重训权重** |
| **L3：物体资产、Tier 2/3 奖励、特权观测切片、多阶段脚本** | **任务专属（需新建）** | 在 `src/supermimic/tasks/<new_task>/` 下按模板新建 |

---

## 4. 两个新任务迁移示例

### 示例 A：迁移到“拉开/推关抽屉”任务
- **直接复用（0 改动）**：MorphMimic 底座、G1+Dex3-1 模型、头部 D435i 与 `DepthStream`、`EgocentricVisionStudent`、空间门控、EMA、单向锁存、Tier 1 稳定奖励。
- **只需调参数**：`max_depth_m = 1.50`，`priv_dim` 设为抽屉把手相对手掌位姿 + 抽屉开合度（如 10D），`alpha_upper = 0.45`。
- **新建任务专属文件（`tasks/drawer/`）**：
  1. 抽屉柜 MuJoCo 资产（含滑轨关节与把手 site）；
  2. Tier 3 奖励（对齐把手 → 锁存后沿滑轨拉出/推入目标位移）；
  3. 合成遥操脚本（走到柜前 + 伸手靠近把手 + 后退拉动）；
  4. 跑一遍 State Teacher PPO + 80 轮 Depth DAgger，即得零特权抽屉视觉副驾。

### 示例 B：迁移到“双手搬箱（桌 A → 桌 B）”任务
- **直接复用（0 改动）**：L0 全部、L1 全部、L2 全部（深度扰动与视觉网络完全一致）。
- **微调接口**：Dex3-1 从“单手闭手”改为“双手贴合夹持”（复用同一套 `OneWayDwellLatch` 同步驱动左右手目标），`alpha_upper` 同时对左右臂生效。
- **新建任务专属文件（`tasks/box_carry/`）**：箱体资产、双手接触对称性奖励（Tier 2）与桌 B 放置奖励（Tier 3）。

---

## 5. 本次模块化重构验证

- 新增任务无关核心包：`src/supermimic/copilot/`（`control.py`、`perception.py`、`vision_policy.py`、`__init__.py`）。
- `tasks/basket/vision_student.py`、`tasks/basket/egocentric.py`、`tasks/basket/e2e_copilot.py` 已改为直接调用 `supermimic.copilot` 并保留全部向后兼容导出，已有训练/评测脚本与旧权重零破坏。
- 新增核心包单元测试：`tests/test_copilot_core.py`。
