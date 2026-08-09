"""感知层延迟基准：PyTorch vs ONNX vs TensorRT。

部署阶段填入真实引擎路径后运行，产出延迟对比表（ms / FPS / 加速比）。
当前提供可直接运行的计时框架与结果汇总，未装 TRT 时自动跳过对应项。
"""
from __future__ import annotations

import argparse
import statistics
import time


def _time_it(fn, warmup: int, iters: int) -> dict:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    mean = statistics.fmean(samples)
    return {
        "mean_ms": round(mean, 3),
        "p50_ms": round(samples[len(samples) // 2], 3),
        "p99_ms": round(samples[min(len(samples) - 1, int(len(samples) * 0.99))], 3),
        "fps": round(1000.0 / mean, 1) if mean > 0 else 0.0,
    }


def bench_pytorch(weights: str, size: int, warmup: int, iters: int):
    try:
        import numpy as np
        from ultralytics import YOLO
    except ImportError:
        print("[pytorch] ultralytics 未安装，跳过")
        return None
    model = YOLO(weights)
    import numpy as np
    dummy = (np.random.rand(size, size, 3) * 255).astype("uint8")
    return _time_it(lambda: model.predict(dummy, verbose=False, imgsz=size), warmup, iters)


def bench_trt(engine: str, size: int, warmup: int, iters: int):
    """真实 TRT engine 计时：复用 gateway.local_detector.TRTDetector。

    计的是纯推理（GPU execute + 同步 + 拷回），不含 letterbox 前处理与
    解码 NMS 后处理，与 Day3 的 B=1 推理口径一致。engine 与 GPU/TRT 版本绑定。
    """
    import os
    import sys
    if not engine or not os.path.exists(engine):
        print("[tensorrt] engine 不存在，跳过（部署阶段填入 model.plan）")
        return None
    try:
        import numpy as np
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from gateway.local_detector import TRTDetector
    except Exception as e:  # noqa: BLE001
        print(f"[tensorrt] 依赖缺失，跳过: {e}")
        return None
    det = TRTDetector(engine, imgsz=size)
    chw = (np.random.rand(3, size, size)).astype("float32")
    return _time_it(lambda: det.infer(chw), warmup, iters)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="perception/runs/baseline/weights/best.pt")
    ap.add_argument("--engine", default="model_repository/yolo_trt/1/model.plan")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=100)
    args = ap.parse_args()

    table = {}
    if (r := bench_pytorch(args.weights, args.size, args.warmup, args.iters)):
        table["pytorch_fp32"] = r
    if (r := bench_trt(args.engine, args.size, args.warmup, args.iters)):
        table["tensorrt"] = r

    print("\n=== 感知层延迟基准 ===")
    for k, v in table.items():
        print(f"{k:16s} mean={v['mean_ms']}ms  p99={v['p99_ms']}ms  fps={v['fps']}")
    if "pytorch_fp32" in table and "tensorrt" in table:
        sp = table["pytorch_fp32"]["mean_ms"] / table["tensorrt"]["mean_ms"]
        print(f"加速比(TRT vs PyTorch): {sp:.2f}x")


if __name__ == "__main__":
    main()
