#!/usr/bin/env bash
# Day5：DPO 偏好对齐（ms-swift 4.3.0），在 Day4 SFT adapter 基础上继续。
#
# 注意（沿用 Day4 的修法，详见 docs/DEVLOG.md）：
# - 经 cognition/_swift_launcher.py 启动，补 torch 2.3 缺失的 init_device_mesh
#   / FSDPModule 符号（避免升级 torch 破坏既有 TRT/ultralytics 环境）。
# - ms-swift 4.3.0 参数 train_type 已改名 tuner_type。
# - MODEL 用本地路径；SFT_ADAPTER 指向具体 checkpoint 目录。
#
# ⚠️ 超参经验（详见 docs/DEVLOG.md Day5 过优化复盘）：
#   首版 beta=0.1 + 2epoch + 单一负例 → reward margin 飙到 28+（过优化），
#   合规率从 SFT 10/10 跌到 4/10。修复：负例多样化（make_dpo_data.py）+
#   提高 beta（0.1→0.3，增强对参考模型的 KL 约束）+ 减 epoch（2→1）+
#   降 lr（5e-5→3e-5）。训练后务必用 benchmark/bench_vlm.py 复测合规率，
#   只有 ≥ SFT 才采用，否则部署回退 SFT adapter。
# - max_length=768：样本短（prompt ~106 + 回复 ~50 tok），768 足够；降 max_length
#   省 KV cache 显存，适配共享 GPU 被他人进程占用时的剩余显存（见 DEVLOG Day5）。
set -euo pipefail

MODEL="${MODEL:-/root/autodl-tmp/models/modelscope/Qwen/Qwen3-VL-8B-Instruct}"
SFT_ADAPTER="${SFT_ADAPTER:-adapters/sft/v0-20260615-213504/checkpoint-180}"
DATA="${DATA:-cognition/data/dpo.jsonl}"
OUT="${OUT:-adapters/dpo}"

python cognition/_swift_launcher.py rlhf \
  --rlhf_type dpo \
  --model "$MODEL" \
  --model_type qwen3_vl \
  --adapters "$SFT_ADAPTER" \
  --dataset "$DATA" \
  --tuner_type lora \
  --lora_rank 16 \
  --lora_alpha 32 \
  --freeze_vit true \
  --torch_dtype bfloat16 \
  --beta 0.3 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 3e-5 \
  --gradient_checkpointing true \
  --max_length 768 \
  --save_steps 100 \
  --logging_steps 5 \
  --output_dir "$OUT"

echo "DPO 完成，adapter -> $OUT"
echo "⚠️ 务必复测：PYTHONPATH=. python benchmark/bench_vlm.py --adapter <导出目录>"
echo "   合规率 ≥ SFT 才可采用；否则部署回退 SFT adapter。"
