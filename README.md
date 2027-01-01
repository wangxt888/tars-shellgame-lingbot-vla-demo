# TARS Shell-Game Real-Robot Demo (`LingBot-VLA 2.0 × SO-ARM101`)

**English** | [简体中文](README_zh-CN.md)

> 🏆 **Related Competition Milestone**: Team TARS subsequently won **1st Place (First Prize)** in the **Robbyant First Embodied AI Challenge Grand Finals** (*蚂蚁灵波首届具身大模型挑战赛*). See the full Preliminary 50-task simulation & 3-day Grand Finals real-robot repository here: [**wangxt888/ant-lingbot-embodied-challenge**](https://github.com/wangxt888/ant-lingbot-embodied-challenge).

A tabletop memory-guided cup-revealing ("Three-Immortal Shell Game") real-robot demonstration built on **LingBot-VLA 2.0 (6B)** and **SO-ARM101**. After a human operator shows a bottle cap, covers it under one of three identical paper cups, and shuffles the cups, the system tracks observation history to infer the target cup's final slot (`left` / `middle` / `right`), maps it to a natural-language command, and executes closed-loop cup lifting via a fine-tuned LingBot-VLA policy.

**[Technical Report (Chinese Template)](docs/技术说明.md)** · [Original Real-Robot Proof Snapshot](upload/01_real_robot_original.png)

![Real-Robot Cup Reveal Proof](upload/01_real_robot_original.png)

## System Overview

A local Windows workstation captures fixed + wrist RGB cameras and joint states, manages the operator UI, motion-settle trigger, command queue, and LeRobot actuator streaming, while an Ubuntu GPU server runs `LingBot-VLA 2.0` inference. Video-based cup selection queries a multi-image `Responses`-compatible VLM endpoint (historical endpoint aliases `gpt-6-astra`, `gpt-6.1-sol`, and `deepseek-flash` record API route names at test time rather than verified provider identities).

**Execution Flow**: Show cap → Cover & shuffle cups → Hand leaves & scene settles → Analyze shuffle video → Infer target cup slot → VLA generates action chunk → SO-ARM101 lifts cup → Log reveal & human ground truth independently.

Online live demos and offline trajectory-fusion experiments are separated cleanly: live physical runs used VLM video selection driving VLA execution, whereas offline benchmarks evaluated **SAMURAI** object-tracking cues fused with 64 motion-sampled frames.

## LingBot-VLA Real-Robot Adaptation

| Item | Implementation |
|---|---|
| **Robot Hardware** | `SO-ARM101` follower arm execution (leader arm used for teleop collection) |
| **Observation** | Fixed + wrist RGB streams + 5 arm joints + 1 gripper state |
| **Camera Mapping** | `fixed → camera_top`, `handeye → camera_wrist_left` |
| **State & Action Space** | Dimensions `0..4`: arm joints (`subtract_state=true`); Dimension `5`: gripper (`subtract_state=false`) |
| **Normalization** | `so101_cup108_20261025.json` (`mean/std` computed on 108 training episodes) |
| **Language Instructions** | `Lift the left cup` · `Lift the middle cup` · `Lift the right cup` |
| **Inference Entry** | `LingbotVLAv2Server.infer`, `use_length=50`, `chunk_ret=True`, `BF16` |
| **Actuation Loop** | Unnormalized `50×6` action chunks streamed sequentially at `30 Hz` via LeRobot `SO101Follower.send_action` (15 s episode cap) |

Core adaptation files: [robot/eval_official_25s.py](robot/eval_official_25s.py) · [robot/official_ssh_worker.py](robot/official_ssh_worker.py) · [robot/full_chunk_execution.py](robot/full_chunk_execution.py) · [configs/so101.yaml](configs/so101.yaml).

## Demonstration Data & Fine-Tuning

We collected 120 real-robot cup-lifting demonstrations (108 training episodes after trimming and label audit) and fine-tuned `LingBot-VLA 2.0 (6B)` for 3,000 steps:

| Setting | Configuration |
|---|---|
| **Parallelism & Batch** | 2-GPU DDP, micro-batch 4 × grad-accum 4 = effective batch size `32` |
| **Trainable Modules** | Frozen ViT; 36-layer LoRA on VLM backbone + full action expert & projections |
| **Schedule** | 3,000 steps (150-step warmup, cosine decay; base peak LR `3.5e-5`, expert peak `~9.9e-5`, language LoRA `7e-6`) |
| **Training Entry** | `tracking/train_cup120_entry.py`, `tracking/cup120_lora.py` ([configs/train_2gpu_b32_3k.yaml](configs/train_2gpu_b32_3k.yaml)) |

![3000-Step Training Curves](evidence/training/training_curves_3000.png)

## Memory-Guided Cup Selection (Offline 15-Video Evaluation)

Once the bottle cap is covered, the final frame alone is visually ambiguous across identical cups. Our trajectory-augmented pipeline identifies the initially covered cup, tracks bounding boxes and occlusion anomalies across the full video with **SAMURAI**, and feeds 64 motion-weighted cup-region crops plus 24 structured trajectory timestamps into the VLM for final verification:

| Method | Correct | Accuracy | API Input Tokens (incl. init) | Mean VLM API Latency |
|---|---:|---:|---:|---:|
| Full-video uniform frame baseline | 13 / 15 | 86.7% | 708,571 | 44.2 s |
| 64 frames + task prompt (no trajectory) | 7 / 15 | 46.7% | 288,553 | 38.5 s |
| **64 frames + SAMURAI trajectory context** | **14 / 15** | **93.3%** | **399,331** | **45.7 s** |

*Note: Evaluated on 15 recorded shuffle videos ([final_metrics.json](evidence/evaluation/final_metrics.json), [all15_strict_scores.json](evidence/evaluation/all15_strict_scores.json)); reflects cup-slot selection accuracy rather than end-to-end physical grasp rate.*

## Execution Evidence & Repository Layout

- **Physical Trial Proof**: [upload/01_real_robot_original.png](upload/01_real_robot_original.png), [15 s Grasp Video (`predictions_grasp_15s.mp4`)](evidence/trial_20261026_002553/predictions_grasp_15s.mp4), [ground_truth.json](evidence/trial_20261026_002553/ground_truth.json), and [result.json](evidence/trial_20261026_002553/result.json) (trial `20261026_002553_307e4e`).

```text
tracking/   Video capture, operator UI, cup selection, SAMURAI tracking & LoRA training scripts
robot/      SSH GPU inference worker, SO-ARM101 chunk execution & target command queue
configs/    Robot mapping, training config, normalization stats & VLM config template
evidence/   Trial logs, 15 s grasp video, training curves & offline evaluation metrics
upload/     Original real-robot proof snapshots
```

Upstream foundation codebase: [LingBot-VLA V2](https://github.com/Robbyant/lingbot-vla-v2). For full deployment commands and environment notes, see [README_zh-CN.md](README_zh-CN.md) and [docs/技术说明.md](docs/技术说明.md).
