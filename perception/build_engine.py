"""Day3：用 TensorRT Python API 把 ONNX 构建成 FP16 engine。

为什么不用 trtexec：pip 安装的 tensorrt 包只含 Python API 与运行库，
不含 trtexec 命令行。因此用 Builder API 直接构建，更透明可控
（FP16 / 动态 batch optimization profile / workspace 都显式设置）。

产出：model_repository/yolo_trt/1/model.plan —— Triton tensorrt_plan 直接加载。
注意：engine 与具体 GPU/TRT 版本绑定，换卡或换 TRT 版本需重建。
"""
from __future__ import annotations

import argparse
from pathlib import Path


def build(onnx_path: str, out_path: str, fp16: bool = True,
          min_b: int = 1, opt_b: int = 8, max_b: int = 16,
          imgsz: int = 640, workspace_gb: int = 4):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print("[ONNX parse error]", parser.get_error(i))
            raise SystemExit("ONNX 解析失败")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    if fp16:
        if not builder.platform_has_fast_fp16:
            print("[warn] 平台无快速 FP16，仍按 FP16 构建")
        config.set_flag(trt.BuilderFlag.FP16)

    # 动态 batch：为输入设置 optimization profile（min/opt/max）
    inp = network.get_input(0)
    name = inp.name
    profile = builder.create_optimization_profile()
    profile.set_shape(name,
                      (min_b, 3, imgsz, imgsz),
                      (opt_b, 3, imgsz, imgsz),
                      (max_b, 3, imgsz, imgsz))
    config.add_optimization_profile(profile)

    print(f"输入 '{name}' profile: min={min_b} opt={opt_b} max={max_b} "
          f"imgsz={imgsz}  FP16={fp16}")
    print("构建 engine 中（首次较慢，TRT 在搜索 kernel）...")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise SystemExit("engine 构建失败")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(serialized)
    size_mb = Path(out_path).stat().st_size / 1e6
    print(f"engine 已保存 -> {out_path} ({size_mb:.2f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="perception/runs/pruned/finetuned_best.onnx")
    ap.add_argument("--out", default="model_repository/yolo_trt/1/model.plan")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--min-batch", type=int, default=1)
    ap.add_argument("--opt-batch", type=int, default=8)
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--workspace-gb", type=int, default=4)
    ap.add_argument("--fp32", action="store_true", help="禁用 FP16，纯 FP32 构建")
    args = ap.parse_args()

    build(args.onnx, args.out, fp16=not args.fp32,
          min_b=args.min_batch, opt_b=args.opt_batch, max_b=args.max_batch,
          imgsz=args.imgsz, workspace_gb=args.workspace_gb)
    print("下一步：Triton 加载 model_repository/yolo_trt（config.pbtxt 已配 dynamic_batching）")


if __name__ == "__main__":
    main()
