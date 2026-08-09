#!/usr/bin/env bash
# Day4：LoRA SFT 微调 Qwen3-VL-8B-Instruct（ms-swift 4.3.0）
# 单卡 4090：冻结 ViT，仅训语言层 + 投影层；rank 16。
#
# 注意（详见 docs/DEVLOG.md Day4）：
# - 经 cognition/_swift_launcher.py 启动，补 torch 2.3 缺失的 init_device_mesh
#   符号（避免升级 torch 破坏既有 TRT/ultralytics 环境）。
# - ms-swift 4.3.0 参数 train_type 已改名 tuner_type（默认即 lora）。
set -euo pipefail

MODEL="${MODEL:-/root/autodl-tmp/models/modelscope/Qwen/Qwen3-VL-8B-Instruct}"
DATA="${DATA:-cognition/data/sft.jsonl}"
OUT="${OUT:-adapters/sft}"

python cognition/_swift_launcher.py sft \
  --model "$MODEL" \
  --model_type qwen3_vl \
  --dataset "$DATA" \
  --tuner_type lora \
  --lora_rank 16 \
  --lora_alpha 32 \
  --freeze_vit true \
  --torch_dtype bfloat16 \
  --num_train_epochs 3 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-4 \
  --gradient_checkpointing true \
  --max_length 1024 \
  --warmup_ratio 0.05 \
  --save_steps 100 \
  --logging_steps 5 \
  --output_dir "$OUT"

echo "SFT 完成，adapter -> $OUT"
