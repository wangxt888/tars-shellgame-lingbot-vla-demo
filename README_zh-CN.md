# TARS 三仙归洞真机 Demo

[English](README.md) | **简体中文**

> 🏆 **赛事后续进展**：TARS 团队后续在 **蚂蚁灵波首届具身大模型挑战赛（Robbyant First Embodied AI Challenge）** 中斩获 **总决赛第一名（一等奖）**。初赛 50 任务仿真与决赛三天真机完整方案及复盘仓库见：[**wangxt888/ant-lingbot-embodied-challenge**](https://github.com/wangxt888/ant-lingbot-embodied-challenge)。

基于 **LingBot-VLA 2.0 与 SO-ARM101** 的桌面揭杯演示。人展示瓶盖、盖杯并交换三个相同纸杯，系统根据观察历史判断目标杯最终位置，将左、中、右目标映射为语言任务，由经过杯子示范微调的 LingBot-VLA 控制机械臂揭杯。

**[按提交模板编排的技术说明](docs/技术说明.md)** · [原始运行证明图片](upload/01_real_robot_original.png)

本仓库提供初赛 Demo 的技术说明、SO101 适配与执行源码、选杯实验代码、训练配置和已有运行证据。技术说明提交时可直接填写本仓库链接。

![真实揭杯记录](upload/01_real_robot_original.png)

## 系统组成

Windows 本机采集固定相机、腕部相机和关节状态，负责交互界面、停稳触发、目标队列与 LeRobot 动作发送；Ubuntu GPU 运行 LingBot-VLA。录像选杯通过兼容 Responses 的多图接口完成。历史模型名 `gpt-6-astra`、`gpt-6.1-sol` 和 `deepseek-flash` 是当时接口记录的别名，不代表对服务商底层模型身份的核验。

流程：展示瓶盖 → 盖杯并交换 → 手离开且画面停稳 → 分析交换录像 → 得到目标位置 → VLA 生成动作 → SO101 揭杯 → 独立记录揭秘与人工答案。左右统一以固定相机未镜像画面为准；选杯后假设杯子静止。

现场自动 Demo 与离线轨迹实验分别实现：现场由 Astra 选杯并驱动 VLA；离线实验使用 SAMURAI 跟踪证据与 64 帧图像联合判断。GUI 的“64帧＋上下文演示”卡复用 Astra 结果，原始 JSON 中 `is_demo=true`、`method_executed=false`，不能作为独立在线轨迹方法成绩。

## LingBot VLA 真机适配

动作基座为官方 LingBot-VLA V2 6B，本仓库保存的是项目适配层，官方基础工程需另行获取。

| 项目 | 实现 |
|---|---|
| 机器人 | SO-ARM101，从臂执行；主臂用于遥操作采集 |
| 观测 | 固定与腕部双路 RGB，加 5 个臂关节和 1 个夹爪状态 |
| 相机映射 | `fixed → camera_top`，`handeye → camera_wrist_left` |
| 状态与动作映射 | 前 5 维为臂关节，第 6 维为夹爪；臂动作配置 `subtract_state=true`，夹爪为 false |
| 归一化 | 杯子训练划分对应的 `so101_cup108_20261025.json`，mean/std；与机器人配置绑定 |
| 语言任务 | `Lift the left cup`、`Lift the middle cup`、`Lift the right cup` |
| 推理入口 | `LingbotVLAv2Server.infer`，`use_length=50`、`chunk_ret=True`、BF16、不启用 compile |
| 动作执行 | 官方变换还原为 50×6 动作块，LeRobot `SO101Follower.send_action` 按 30 Hz 顺序发送，再读取新观测；单回合 15 秒 |

代码位于 [机器人执行入口](robot/eval_official_25s.py)、[GPU 推理进程](robot/official_ssh_worker.py)、[动作块发送](robot/full_chunk_execution.py) 和 [机器人配置](configs/so101.yaml)。现有执行源码消费完整 50 步动作块，不能据此声称执行 25 步重规划或已加入 sw5/ns05 优化。

模型跨回合预加载，通过本地目标队列接收指令。队列检查就绪状态、回合 ID、重复与过期任务；执行回执与相机交接文件关联当前回合。执行日志保存模型目标、状态及发送记录，Esc 可停止发送。

## 数据与微调

自采杯子示范共 120 回合，经裁剪、标签修正后划分训练与验证；本次模型使用 108 回合训练划分及其归一化统计。保存的正式运行完成 3000 步，返回码为 0，并导出标准 HF 检查点。

| 训练项 | 已保存配置与运行结果 |
|---|---|
| 并行与批量 | 2 卡 DDP，每卡微批 4、梯度累积 4，有效批量 32 |
| 适配 | 冻结视觉编码器，语言主干 36 层 LoRA；训练动作专家及配置指定的投影 |
| 步数 | 3000；保存 2000、3000 步检查点 |
| 学习率 | 基础峰值 3.5e-5，动作专家峰值约 9.8995e-5，语言 LoRA 峰值 7e-6 |
| 调度 | 150 步预热，余弦衰减，基础学习率下限 3.5e-6 |
| 训练代码 | `tracking/train_cup120_entry.py`、`tracking/cup120_lora.py` |

完整参数见 [训练配置](configs/train_2gpu_b32_3k.yaml)、[正式训练结果](evidence/training/formal_2gpu_3k_result.json)、[归一化映射核对](evidence/training/normalization_mapping_check.json) 和 [检查点保存日志节选](evidence/training/checkpoint_save_log_excerpt.txt)。归档检查点约 12.75 GB，保存在本地，不随仓库上传。

![3000步训练曲线](evidence/training/training_curves_3000.png)

## 历史信息选杯与离线评测

瓶盖被遮住后，末帧不能单独确定目标身份。轨迹方案先识别开头露盖对应的杯子，再用 SAMURAI 处理全视频，提取目标框与异常提示；按运动信息采样 64 帧杯区图像，将图像、时间顺序及 24 个时间点的轨迹上下文送入视觉模型复核。机器末帧候选作为线索，允许视觉模型推翻。

同一批 **15 段既有录像**的原始结果如下，统计的是选杯判断，不等同于抓取或整局成功率。

| 方法 | 选杯正确 | 准确率 | 含初始化的 API 输入 token | 主视觉 API 平均耗时 |
|---|---:|---:|---:|---:|
| 原整段抽帧基线 | 13/15 | 86.7% | 708571 | 44.2 秒 |
| 64 帧任务上下文，无轨迹 | 7/15 | 46.7% | 288553 | 38.5 秒 |
| 64 帧与 SAMURAI 轨迹上下文 | 14/15 | 93.3% | 399331 | 45.7 秒 |

轨迹方案 API 输入 token 较基线减少 43.6%，串行组件平均耗时约 117.7 秒，包含开头识别、GPU 跟踪与最终视觉调用；上传与调度另计。该方案并未降低端到端等待时间。这批录像用于方案探索和回归，不能视为独立泛化测试。原始统计见 [final_metrics.json](evidence/evaluation/final_metrics.json) 和 [逐条结果](evidence/evaluation/all15_strict_scores.json)。

## 运行证据

1. [真实揭杯原始截图](upload/01_real_robot_original.png)：回合 `20261026_002553_307e4e`。可见机械臂夹持抬起右杯，右侧瓶盖露出；[人工揭秘记录](evidence/trial_20261026_002553/ground_truth.json) 与 [结果快照](evidence/trial_20261026_002553/result_reveal.json) 对应同一回合。保留截图中的演示卡原标识，不把它计为独立方法。
2. [该回合15秒抓取展示视频](evidence/trial_20261026_002553/predictions_grasp_15s.mp4) 与 [动作结果记录](evidence/trial_20261026_002553/result.json)。展示视频是 GUI 输出副本，原交换与揭秘录像分开保存。
3. [训练曲线原图](upload/02_training_curves_original.png)、训练 CSV、配置和完成日志，支持模型训练与配置核查。

上传表单的证明图片可选第 1 张，大小小于 10 MB。这里未报告 100 段统计、99% 抓取成功率或物理整局成功率。

## 代码目录

```text
tracking/   录像、界面、选杯、离线跟踪实验、训练适配
robot/      SSH推理调用、SO101动作执行、队列与相机记录
configs/    机器人映射、训练参数、归一化统计、视觉配置示例
evidence/   原始截图、单回合记录、训练与评测结果
upload/     可直接用于表单上传的原始证明图片
```

## 部署与运行

这是已有工程的源码与材料归档，依赖原有 Windows LeRobot 环境、Ubuntu CUDA 推理环境、机器人标定、模型权重和相机；不是一键安装包。源码保留原现场路径 `D:/tracking`、`D:/vla` 与 `/root/soarm101`，恢复到其他目录时需修改路径。相机编号也需按实际设备核对。

GPU 端使用官方 LingBot-VLA V2 工程与其环境，加入仓库 `configs/so101.yaml` 对应映射和匹配归一化文件，准备 HF 检查点。Windows 端使用能连接 SO101 的 LeRobot 环境，并安装源码依赖（如 numpy、opencv-python、Pillow、paramiko）；离线轨迹实验另需 PyTorch、SciPy、SAMURAI/SAM2 及权重。

SSH 主机、端口由 `SO101_SSH_HOST` 与 `SO101_SSH_PORT` 环境变量指定，主机公钥须在已知主机列表中。视觉接口按 `configs/vision_config.example.json` 配置，密钥保存在仓库外。历史视觉模型别名能否继续使用由接口服务决定。

原现场三个入口如下，路径与云端文件需先恢复，确认机械臂标定和相机配置后再执行：

```powershell
# 预加载杯子模型，并监听目标队列。
python robot/eval_official_25s.py --model /root/soarm101/outputs/lingbot_so101_cup108_lora_b32_3k_20261025/checkpoints/global_step_3000/hf_ckpt --norm /root/soarm101/lingbot-vla-v2/assets/norm_stats/so101_cup108_20261025.json --command-dir D:/tracking/cup_commands --seconds 15 --episodes 100

# 自动选杯监听器，需在已配置的原现场跟踪目录运行。
python tracking/cup_auto_pipeline.py --watch --execute

# 固定相机交互界面。
python tracking/vlm_test_ui.py --camera 0 --auto-stop --api-mode
```

## 现有限制

视觉模型分数未经校准，不能当作真实成功率。遮挡与身份切换可能造成选杯错误，机械臂还可能抓空、滑脱；当前代码没有完整的抓取结果自动检查与失败恢复闭环。跟踪融合实验与现场演示的指标需分别理解，完整动作块发送也不是持续 30 Hz 的观测反馈闭环。

上游基础工程：[LingBot-VLA V2](https://github.com/Robbyant/lingbot-vla-v2)。本仓库依据 2026 年 10 月本地保存的代码、配置和记录整理，未在 2026 年 11 月重新运行真机。
