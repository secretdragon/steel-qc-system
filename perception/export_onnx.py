"""Day3：导出 ONNX（raw 输出，无 NMS），供 build_engine.py 构建 TensorRT engine。

关键经验（详见 docs/DEVLOG.md Day3）：
- nms=False：ultralytics 端到端 NMS（nms=True）内嵌的 TopK/Slice 子图在
  TRT FP16 下触发 myelin 编译错误 "Stride order set illegally"，engine
  构建直接失败。改用 raw 输出 [batch, 4+nc, anchors]，NMS 移到客户端做。
- half=False：ONNX 保持 FP32，FP16 由 build_engine.py 在 TRT 构建时开启。
  在 ONNX 里预转 FP16 会引入多余 cast 节点，同样触发 FP16 构建报错。
- dynamic=True + batch=16：导出动态 batch 维，配合 Triton dynamic_batching。
"""
from __future__ import annotations

import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="perception/runs/pruned/finetuned_best.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--max-batch", type=int, default=16,
                    help="动态 batch 上限，与 Triton max_batch_size 对齐")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    # nms=False + half=False + dynamic：raw 输出、FP32、动态 batch
    path = model.export(format="onnx", imgsz=args.imgsz, half=False, nms=False,
                        opset=17, dynamic=True, batch=args.max_batch)
    print(f"ONNX 导出完成: {path}")
    print("下一步: bash perception/build_trt.sh <onnx路径>  # 构建 FP16 engine")


if __name__ == "__main__":
    main()
