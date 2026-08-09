#!/usr/bin/env bash
# Day3：ONNX -> TensorRT engine（FP16）。
#
# 注意：pip 安装的 tensorrt 包不含 trtexec 命令行，仅有 Python API。
# 因此实际构建走 perception/build_engine.py（TensorRT Python API），本脚本
# 仅作便捷封装。需在含 GPU + TensorRT 的环境内执行。
#
# 关键经验（详见 docs/DEVLOG.md Day3）：
# - ONNX 必须用 nms=False 导出。ultralytics 端到端 NMS（nms=True）内嵌的
#   TopK/Slice 子图在 TRT FP16 下触发 myelin 编译错误
#   "Stride order set illegally"，engine 构建失败。
# - ONNX 保持 FP32 导出，FP16 由 TRT 构建时开启（不要在 ONNX 里预转 FP16）。
# - NMS 移到客户端（gateway）后处理 raw 输出 [batch, 4+nc, anchors]。
set -euo pipefail

ONNX="${1:-perception/runs/pruned/finetuned_best.onnx}"

python perception/build_engine.py \
  --onnx "$ONNX" \
  --out model_repository/yolo_trt/1/model.plan \
  --imgsz 640 --min-batch 1 --opt-batch 8 --max-batch 16

echo "engine 已生成: model_repository/yolo_trt/1/model.plan"
echo "下一步：Triton 加载 model_repository/yolo_trt（config.pbtxt 已配 dynamic_batching）"
