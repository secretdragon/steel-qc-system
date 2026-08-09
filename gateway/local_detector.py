"""本地 TensorRT 直推后端（路线 A：无 Triton 时的检测层）。

为什么需要：本环境跑在无 Docker 守护进程的容器里，起不了 Triton。
但本机有 tensorrt 10.x runtime + 已构建的 model.plan + torch CUDA。
故直接用 TensorRT Python API 加载 engine 推理，GPU 缓冲区复用 torch
CUDA tensor 的 data_ptr()（免 pycuda/cuda-python）。

I/O 与 Triton 路径严格一致：输入 images FP32[B,3,640,640]，
输出 output0 FP32[B,10,8400]，后处理沿用 detection_postproc.decode。
engine 与 GPU/TRT 版本绑定，换卡需用 build_engine.py 重建。
"""
from __future__ import annotations

import threading

import numpy as np


class TRTDetector:
    """单例式 TensorRT engine 持有者 + 同步推理。

    线程安全：用锁串行化 execute（engine context 非线程安全）。
    网关在 asyncio 线程池里调用，单卡单 context 串行足够，
    并发吞吐由上层批处理与 VLM 闸门控制。
    """

    def __init__(self, engine_path: str, input_name: str = "images",
                 output_name: str = "output0", imgsz: int = 640):
        import tensorrt as trt
        import torch

        self._trt = trt
        self._torch = torch
        self.input_name = input_name
        self.output_name = output_name
        self.imgsz = imgsz
        self._lock = threading.Lock()

        if not torch.cuda.is_available():
            raise RuntimeError("本地 TRT 推理需要 CUDA，但 torch.cuda 不可用")
        self.device = torch.device("cuda")

        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"反序列化 engine 失败: {engine_path}")
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()

        # 输出 anchor 维 = output shape 的最后一维（动态 batch 下随 batch 变）
        out_shape = self.engine.get_tensor_shape(output_name)
        self.out_ch = int(out_shape[1])     # 4 + nc = 10
        self.out_anchors = int(out_shape[2])  # 8400

    def infer(self, chw: np.ndarray) -> np.ndarray:
        """单图推理：输入 [3,H,W] float32 -> raw 输出 [1,out_ch,anchors] numpy。"""
        torch = self._torch
        inp = chw[None]  # [1,3,H,W]
        with self._lock:
            d_in = torch.from_numpy(np.ascontiguousarray(inp)).to(
                self.device, non_blocking=True)
            self.context.set_input_shape(self.input_name, tuple(inp.shape))
            d_out = torch.empty(
                (inp.shape[0], self.out_ch, self.out_anchors),
                dtype=torch.float32, device=self.device)

            self.context.set_tensor_address(self.input_name, int(d_in.data_ptr()))
            self.context.set_tensor_address(self.output_name, int(d_out.data_ptr()))
            ok = self.context.execute_async_v3(self.stream.cuda_stream)
            if not ok:
                raise RuntimeError("TRT execute_async_v3 失败")
            self.stream.synchronize()
            return d_out.cpu().numpy()
