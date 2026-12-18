# MorphMimic 视觉实验交接 · 2026-12-18

<a id="timing"></a>

## 抓握子步修复与 Speed-DR 复测

原 E2E 在每个 5 ms 物理子步累加 20 ms，60 ms 抓握停留与 200 ms 闭合斜坡实际只需 15/50 ms。现统一按 `physics_dt` 累加。释放控制原本已按物理周期计时。抓握停留与闭合斜坡分别通过 `--vision-grasp-dwell-s` 和 `--grasp-ramp-s` 配置，均用秒。单测覆盖 decimation 2/4、连续就绪中断、遮挡与单环境重置。

RTX 5080，发布版 Speed-DR，`--vision-only --zero-privilege`，速度 1.00×、遥操噪声 1.0、42 s、交接高度 0.045 m，开启深度、外参和场景扰动。每个种子 32 回合，成功指放置并退手。[可复现命令](../release_weights/morphmimic_basket_v1/README.md)。下表 15/50 仅用于模拟旧等效时序，未恢复错误的计时实现。

| 停留 / 闭合（ms） | 成功数（123 / 456 / 789） | 进入 Skill 2 | 完成放置并退手 | 掉篮 | 跌倒 |
|---|---|---:|---:|---:|---:|
| 15 / 50 | 24 / — / — | 29/32 | 24/32（75.0%） | 4/32 | 0/32 |
| 40 / 120 | 25 / 21 / 19 | 79/96 | 65/96（67.7%） | 9/96 | 0/96 |
| 60 / 120 | 23 / 19 / 15 | 77/96 | 57/96（59.4%） | 7/96 | 0/96 |
| 60 / 200 | 20 / 22 / 17 | 77/96 | 59/96（61.5%） | 10/96 | 0/96 |

共 320 回合。三组多种子对照中，40/120 ms 的退手成功数最高，比 60/200 ms 多 6 个回合。60/120 ms 掉篮总数最低，但 seed 789 有 5 次掉篮。短停留的 15/50 ms 仅跑单种子，不宜直接与 96 回合汇总比较。60/200 ms 在 seed 456 出现求解器达到 20 次迭代上限的提示，未更改仿真约束。

本次保留 60/200 ms 作为修正时钟后的配置基准。建议将 40/120 ms 与 60/120 ms 带入真实传感器影子回放，结合实际手指闭合耗时、抓握误触发与延迟再决定。任何一组都没有实机验收，禁止依据单个成功率直接启用自动带载搬运。

### 参考帧与独立推理

`release_weights/morphmimic_basket_v1/reference.npz` 保存严格 FP32、seed 123、单环境、60/200 ms 轨迹的 8 个参考帧，索引从 0 开始（0、80、159、167、360、567、710、878）。本回合进入桌 B 阶段后掉篮，保留其输入用于验证仿真失败状态下的数值一致性。采集工具跳过自动重置的终止帧。参考数据只检验网络推理，不作为成功视频或成功率样本。

- 首次使用默认 cuDNN TF32 录制时，CPU 首帧动作最大差约 2.78e-4。采集模式和 GPU 自检现禁用 TF32，普通时序评测保留原设置。不可由单回合成败推断 TF32 对成功率的影响。
- 同一严格 FP32 轨迹的 879 个有效帧，CPU 验证三网络最大绝对误差 4.77e-6。8 帧样本在本机 CUDA 重放最大差为 0，三个 ONNX 图经 ReferenceEvaluator 检验最大差 9.54e-7。以上均未验证 SDK、关节控制闭环或真机时延。
- 归档位于训练机 `~/data/` 下的 `basket-timing.3n5YfM/`、`basket-timing.DWZBkN/`、`basket-timing.exgNvB/`（对照日志）与 `basket-timing.p7TjO2/`（严格 FP32 轨迹、去除终止帧的 `nonterminal.npz` 与 ONNX）。Git 只附小型参考样本和导出工具。

## 以下为 12 月 9–17 日历史记录（旧抓握时序）

冻结 MorphMimic `v0.1` 的 `motion` 底座，以抓取、放置两个状态副驾为 Teacher，分别用 Online DAgger 蒸馏 64×64 头部深度 Student。Student 使用深度、本体和遥操指令替代策略输入中的果篮和桌面真值；外围抓放锁存、空间门控和阶段切换仍使用仿真信息。

32 环境同轮结果（`seed=42`、噪声 1.0、36 s、交接高度 0.045 m）：

| 模式 | 完成交接 | 进入 Skill 2 | 完成放置并退手 | 桌 B 接触率 | 掉篮 |
|---|---:|---:|---:|---:|---:|
| 仅底座 | 0/32 | 0/32 | 0/32 | 0.00% | 0/32 |
| 状态 Teacher | 32/32 | 32/32 | 23/32 | 0.02% | 0/32 |
| 深度 Student | 30/32 | 29/32 | 22/32 | 2.30% | 1/32 |

单环境视频展示一次成功回合。

**冻结权重多种子基线（本机 RTX 5080）**：速度倍率固定为 1.0，其他设置同上。每格为成功环境数，分母均为 32；最后一列为机器人碰桌 B 的平均步数占比。

| 种子 | Teacher 撤手 | Student 交接 | Student 进入 Skill 2 | Student 放置 | Student 撤手 | Student 桌 B 接触率 |
|---|---:|---:|---:|---:|---:|---:|
| 123 | 25 | 28 | 28 | 23 | 23 | 0.10% |
| 456 | 25 | 25 | 24 | 15 | 15 | 0.39% |
| 789 | 26 | 30 | 30 | 20 | 20 | 0.05% |

合计 Teacher 撤手 76/96（79.2%），Student 58/96（60.4%），仅底座 0/96。Student 失败的 38 个环境中，14 个未进入 Skill 2，24 个进入后未完成放置；未观察到放置成功但未撤手、跌倒或掉篮。`seed=789` 碰桌步数最少，却有 10 个环境进入 Skill 2 后未完成放置，因此不能仅凭接触率归因。原始日志：`logs/morphmimic_baseline_multiseed/seed_{123,456,789}.log`。

**扰动对照设置**：冻结 Teacher、底座和原始 Student；两个新 Student 使用各自原来 80 轮 DAgger 配置另起训练。合成深度扰动为 4 mm 高斯噪声、1.5% 像素空洞、深度跳变超过 5 cm 处额外 10% 空洞、18 cm 近距盲区和 1 帧延迟。每回合相机位移每轴 ±4 mm、旋转每轴 ±1°；两桌桌面滑动摩擦倍率 0.8–1.2，篮子起始 XY 范围两端各扩 1.5 cm（Skill 2 移动持篮人的起点）。这些是仿真压力测试参数，尚无实机标定。旧/新权重各在干净和扰动设置上用同三种子测试；按回合输出首次进入 Skill 2、机器人首次碰桌 B、释放、撤手时间与位移，保存在 `logs/morphmimic_depth_scene_v1/`。

**本轮 E2E 对照结果**（每行均为 96 回合，最终成功指放置并撤手）：

| 条件 | 进入 Skill 2 | 最终成功（123 / 456 / 789，各 32 回合） | 合计 | 掉篮 |
|---|---:|---:|---:|---:|
| 原权重，干净复测 | 82 | 19 / 14 / 20 | 53 | 2 |
| 新权重，干净 | 83 | 23 / 21 / 20 | 64 | 1 |
| 原权重，扰动 | 87 | 17 / 19 / 19 | 55 | 0 |
| 新权重，扰动 | 83 | 21 / 19 / 18 | 58 | 3 |

干净复测比原权重首次基线少 5 个成功回合，本表只做同批次比较。扰动下新增 3 个成功回合，逐种子变化为 +4、0、−1，且出现 3 次掉篮，尚不能确认抗扰动表现稳定改善。新模型扰动下有 25 个回合进入 Skill 2 后未记录到释放；58 个记录到释放的回合全部完成撤手。上述对照均保留原来的外围仿真控制。

**释放条件复查**：原始 25 个进入 Skill 2 后未释放的回合中，2 个记录到机器人碰桌 B，3 个掉篮；原日志没有逐子步释放判据。同权重、同扰动、同种子另跑 96 回合，在锁存器更新时采样，得到 59 次释放、59 次完成撤手。23 个进入 Skill 2 后未释放的回合中：12 个从未进入桌心 8 cm 半径，8 个进入半径但未同时满足落桌高度和直立条件，2 个达到目标姿态但线速度与角速度未同时达标，1 个连续稳定最多 40 ms（门槛 200 ms）。未观察到满足完整门槛后漏触发。两轮未释放样本只有 11 个 seed/env 编号重合，因此这组分解只代表诊断复跑，不可逐例回填原来的 25 个回合。逐回合记录：`logs/morphmimic_depth_scene_v1/touchdown_check/`。

**Skill 2 感知 vs. 控制归因诊断**（同扰动、3 种子 × 32 envs = 96 回合，逐回合记录在 `logs/morphmimic_depth_scene_v1/s2_failure_diag/`）：

| 模式 | 进入 Skill 2 | 完成放置并撤手 | 进入后成功率 | 掉篮 | 未进 8 cm | 进 8 cm 但单纯偏高 | 速度/停留不足 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vision Student E2E | 83 | 56 | 67.5% | 3 | 15 | 9（全直立 ≥0.976，最低 2.7–5.5 cm） | 3 |
| S1 Vision + S2 State Teacher | 83 | 59 | 71.1% | 2 | 11 | 11（全直立 ≥0.972，最低 2.6–7.8 cm） | 2 |

- **“已进 8 cm 但未放好”100% 是篮底偏高（门槛 ≤2.5 cm），零例因篮子倾斜失败**（两种模式均如此）。
- **即使把 Skill 2 换成拥有精确真值的 State Teacher，进入后成功率也只从 67.5% 升至 71.1%（+3.6%，仅多 3 个回合）**，失败结构与 Vision Student 高度一致。说明大部分 Skill 2 失败并非纯视觉蒸馏损失，而是 **E2E 入场/下放控制与 Teacher 上限本身的瓶颈**（失败回合的 `entry_dy_m` 普遍偏小，且卡在最后 2–3 cm 水平对准与 1–3 cm 垂直下放）。
- Vision Student 在最接近桌心时刻确实存在感知与动作误差放大（成功 vs 失败中位数：`b2t_xy_err` 6.8 cm vs 10.1 cm，`dz_err` 1.9 cm vs 2.5 cm，`act_mse` 0.041 vs 0.097），但这只解释了约 3–4 个百分点的差距。

**路线 A 交接对齐修复与正式复测**（[e2e_morphmimic_copilot.py](../src/supermimic/tasks/basket/e2e_morphmimic_copilot.py) 对齐 `ls_iterations=40`、`max_carry_s=5.5`、`transit_target=(1.68, 0.50)`、`transit_entry_radius=0.24`、`transit_fallback_min_x=1.50`、`transit_facing_yaw_tol=0.20`，不改变 Skill 2 遥操分布；逐回合记录在 `logs/morphmimic_depth_scene_v1/route_a_aligned/`）：

| 条件与模式（96 回合 = 123/456/789 各 32） | 进入 Skill 2 | 完成放置并撤手（123 / 456 / 789） | 合计 | 进入 S2 后成功率 | 桌 B 接触率均值 | 掉篮 |
|---|---:|---:|---:|---:|---:|---:|
| 干净 · Vision Student E2E | 87 | 26 / 21 / 23 | **70/96（72.9%）** | **80.5%** | 0.05% | 2 |
| 干净 · S1 Vision + S2 Teacher | 85 | 21 / 25 / 24 | **70/96（72.9%）** | 82.4% | 0.07% | 1 |
| 扰动 · Vision Student E2E | 85 | 23 / 19 / 25 | **67/96（69.8%）** | **78.8%** | **0.02%** | 2 |
| 扰动 · S1 Vision + S2 Teacher | 81 | 20 / 23 / 23 | **66/96（68.8%）** | 81.5% | 0.63% | 0 |

与修复前同权重相比，Vision Student 在干净条件下由 64/96（66.7%）提升至 **70/96（72.9%）**，在扰动条件下由 58/96（60.4%）提升至 **67/96（69.8%，+9.4 个百分点）**，且在两种条件下均已追平 `S1 Vision + S2 State Teacher`。

**零特权控制改造与验证**（[e2e_copilot.py](../src/supermimic/tasks/basket/e2e_copilot.py) 新增 4 个独立开关及一键 `--zero-privilege`）：
- 推理期外围控制完全不读取仿真果篮/桌面真值：空间门控改用 `priv1_pred[:, 0:3]` 与 `priv2_pred[:, 9:12]` 估计距离；Phase 0→1 阶段切换改用 `priv1_pred[:, 9]`（提举高度）与 `priv1_pred[:, 0:3]`；视觉抓握锁存改用 EMA 平滑后的视觉距离 + 提手轴向对齐连续 60 ms 单向锁存（避免手部遮挡误松手）；视觉释放锁存限定在 Phase 2，用 EMA 平滑后的视觉 `xy_err` / `dz` + 视觉提手水平度 + 机器人本体手腕线/角速度触发。
- 4 级渐进消融（`logs/morphmimic_zero_priv_v1/ablation/`）：视觉空间门控 + 阶段切换几乎无损（67.2% → 65.6%）；最初直接用视觉坐标做毫米级穿拱几何判定导致抓握掉至 28.1%，改为距离+对齐单向停留锁存后立刻恢复至 **69.8%**（与特权基线持平）。
- 完整 3 种子 `--zero-privilege` 正式结果（96 回合 = 123/456/789 各 32，日志在 `logs/morphmimic_zero_priv_v1/final_eval/`）：

| 条件（完全零特权 `--zero-privilege`） | 进入 Skill 2 | 完成放置并撤手（123 / 456 / 789） | 合计 | 进入 S2 后成功率 | 跌倒 | 掉篮 |
|---|---:|---:|---:|---:|---:|---:|
| 干净条件 | 85 | 24 / 18 / 26 | **68/96（70.8%）** | **80.0%** | 0 | 8 |
| 深度 + 场景扰动 | 83 | 18 / 24 / 23 | **65/96（67.7%）** | **78.3%** | 0 | 5 |

- 与特权外围控制相比，干净（72.9% → 70.8%）和扰动（69.8% → 67.7%）均仅差 **2.1 个百分点**，跌倒均为 0%。主要残余差距为掉篮率略升（5–8% vs 特权 2%），后续如需继续压低可在 Student 网络中增加专门的抓握/释放就绪二分类头微调。
- 零特权单环境对比视频（`seed=123`，全 100% 成功、桌 A/桌 B 接触 0.00%）：`videos/morphmimic_e2e_vision/morphmimic_e2e_zero_priv_clean_vision_s123.mp4`、`videos/morphmimic_e2e_vision/morphmimic_e2e_zero_priv_stress_vision_s123.mp4`（扰动下最小桌心误差 0.73 cm）。

**多速度域随机化拓宽甜蜜区（`speed_scale_range=(0.75, 1.25)`，2026-12-17）**：
- 修复 `e2e_morphmimic_copilot.py` 中 Copilot 观测 `human_teleop_goal[:, :3]` 与底座实际速度的失配，并在单技能 PPO / DAgger 接入 `speed_scale_range=(0.75, 1.25)`。
- 新权重：
  - Skill 1 Teacher：`logs/rsl_rl/g1_basket_copilot_v1/2026-12-17_16-20-20_morphmimic_s1_speed_dr_v1/model_1748.pt`
  - Skill 2 Teacher：`logs/rsl_rl/g1_basket_place_copilot_v1/2026-12-17_16-29-17_morphmimic_s2_speed_dr_v1/model_1548.pt`
  - Skill 1/2 Depth Student：`logs/vision_student/morphmimic_s{1,2}_depth_64px_s42_speed_dr_v1/best.pt`
- 32-env 零特权 + 深度/场景扰动对照（`seed=123`，`episode_length_s=42s`，日志在 `logs/morphmimic_speed_dr_v1/`）：

| 速度 | Base Only 撤手 | Speed-DR State Teacher（EnterS2 / 撤手 / 掉篮） | Speed-DR Zero-Priv Vision（EnterS2 / 撤手 / 桌 A 接触 / 掉篮） |
|---:|---:|---:|---:|
| **`0.75×`** | 0.0% | 75.0% / **53.1%** / 0.0% | 71.9% / **46.9%** / 0.02% / **3.1%** |
| **`1.00×`** | 0.0% | 100.0% / **68.8%** / 9.4% | 87.5% / **71.9%** / 0.03% / **6.2%** |
| **`1.25×`** | 0.0% | 93.8% / **37.5%** / 9.4% | 62.5% / **21.9%** / **1.52%**（原 7.80%）/ **9.4%**（原 34.4%） |

- 三档速度零特权 + 扰动全成功展示视频：`videos/morphmimic_e2e_vision/morphmimic_e2e_speed_dr_zero_priv_spd075_vision_s123.mp4`、`morphmimic_e2e_speed_dr_zero_priv_spd100_vision_s123.mp4`、`morphmimic_e2e_speed_dr_zero_priv_spd125_vision_s789.mp4`。

## 1. 更新实验室已有工作区

在**实验室主机**进入已有 `supermimic` Git 仓库（`git remote -v` 的 `origin` 应为 `DoraZemon/supermimic`），执行：

```bash
git status -sb
git fetch origin
git switch experiment/basket-v1
git pull --ff-only origin experiment/basket-v1
git log -1 --oneline
```

若有未提交的改动，先保存自己的工作；若分支已分叉，保留本地提交并单独处理。新主机首次安装按 [README](../README.md) 配置同级 `mjlab_research@dd51a9f` 和锁定环境。

## 2. 同步复现所需产物

当前 Speed-DR 直接拉取 Git 中的发布包即可，详见[发布说明](../release_weights/morphmimic_basket_v1/README.md)。以下仅用于复现早期版本。以下命令仍在**实验室主机的 `supermimic` 仓库根目录**执行，需能 SSH 访问 3090。`rsync -R` 会保留仓库相对路径，只传指定实验，不拉整个 `logs/`。

```bash
rsync -avR --progress -e 'ssh -p 4102' --files-from=- \
  chenxinzhe@10.184.17.53:/data1/zsz/ws/supermimic/ ./ <<'FILES'
checkpoints/morphmimic_v01/morphmimic_g1_motion.pt
logs/rsl_rl/g1_basket_copilot_v1/2026-12-08_17-48-19_morphmimic_s1_v3_rot6dfix/model_1399.pt
logs/rsl_rl/g1_basket_place_copilot_v1/2026-12-08_20-15-55_morphmimic_s2_v2_rot6dfix/model_1199.pt
logs/vision_student/morphmimic_s1_depth_64px_s42/
logs/vision_student/morphmimic_s2_depth_64px_s42/
logs/morphmimic_s1_vision_gpu0.log
logs/morphmimic_s2_vision_gpu1.log
logs/morphmimic_e2e_vision_auto.log
videos/morphmimic_e2e_vision/morphmimic_e2e_depth_overview_vision_s42.mp4
FILES
```

两个 Student 目录各含 `best.pt`（用于 E2E）、`latest.pt`、`config.json`、`summary.json`。下载后可直接核对结果（日志末尾另有单环境录像成绩）：

```bash
ls -lh logs/vision_student/morphmimic_s{1,2}_depth_64px_s42/best.pt
grep -E 'num_envs=|^Base Only|^State Teacher|^Vision Student' logs/morphmimic_e2e_vision_auto.log
```
