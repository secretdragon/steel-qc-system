#!/usr/bin/env bash
# 可选亮点：GRPO + 可验证奖励（RLVR）。
# reward = JSON 可解析 + 字段完整 + 缺陷类别与检测一致。
# 见 cognition/reward.py。显存吃紧时优先保 SFT->DPO 主线，GRPO 作为 future work。
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
SFT_ADAPTER="${SFT_ADAPTER:-adapters/sft}"
DATA="${DATA:-cognition/data/sft.jsonl}"   # GRPO 用 prompt+image，复用 SFT 的输入
OUT="${OUT:-adapters/grpo}"

swift rlhf \
  --rlhf_type grpo \
  --model "$MODEL" \
  --model_type qwen3_vl \
  --adapters "$SFT_ADAPTER" \
  --dataset "$DATA" \
  --train_type lora \
  --external_plugins cognition/reward.py \
  --reward_funcs qc_json_reward \
  --num_generations 8 \
  --torch_dtype bfloat16 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-6 \
  --gradient_checkpointing true \
  --max_length 2048 \
  --max_completion_length 512 \
  --logging_steps 5 \
  --output_dir "$OUT"

echo "GRPO 完成，adapter -> $OUT"
