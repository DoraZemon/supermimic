# MorphMimic 视觉实验交接 · 2026-12-09

冻结 MorphMimic `v0.1` 的 `motion` 底座，以抓取、放置两个状态副驾为 Teacher，分别用 Online DAgger 蒸馏 64×64 头部深度 Student。Student 使用深度、本体和遥操指令替代策略输入中的果篮和桌面真值；外围抓放锁存、空间门控和阶段切换仍使用仿真信息。

32 环境同轮结果（`seed=42`、噪声 1.0、36 s、交接高度 0.045 m）：

| 模式 | 完成交接 | 进入 Skill 2 | 完成放置并退手 | 桌 B 接触率 | 掉篮 |
|---|---:|---:|---:|---:|---:|
| 仅底座 | 0/32 | 0/32 | 0/32 | 0.00% | 0/32 |
| 状态 Teacher | 32/32 | 32/32 | 23/32 | 0.02% | 0/32 |
| 深度 Student | 30/32 | 29/32 | 22/32 | 2.30% | 1/32 |

单环境视频展示一次成功回合。下一步固定权重和默认速度做多种子对照，优先诊断桌 B 接触和退手失败，再逐项加入场景与深度扰动。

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

Git 只同步代码和文档。以下命令仍在**实验室主机的 `supermimic` 仓库根目录**执行，需能 SSH 访问 3090。`rsync -R` 会保留仓库相对路径，只传指定实验，不拉整个 `logs/`。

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
