"""ms-swift 4.3.0 启动垫片：在 torch 2.3.0+cu121 上补齐 swift 期望的
torch 2.4+ 符号，避免升级 torch 破坏既有 TRT/ultralytics 环境。

两处 shim（均为单卡 LoRA 训练用不到的分布式特性，桩掉即可）：
1. torch.distributed.init_device_mesh —— 2.4+ 才暴露到顶层；从
   torch.distributed.device_mesh 取出补上。
2. torch.distributed.fsdp.FSDPModule（FSDP2）—— 2.4+ 才有。swift 的
   activation_cpu_offload 回调仅用它做 isinstance 判断。注入一个占位类，
   isinstance 恒为 False，等价于"环境无 FSDP2"，单卡训练不受影响。

用法: python cognition/_swift_launcher.py <swift子命令> [args...]
  例: python cognition/_swift_launcher.py sft --model ... --tuner_type lora ...
"""
import sys
import torch.distributed as dist

# shim 1: init_device_mesh
if not hasattr(dist, "init_device_mesh"):
    from torch.distributed.device_mesh import init_device_mesh
    dist.init_device_mesh = init_device_mesh

# shim 2: FSDPModule (FSDP2)，仅用于 isinstance 检查，占位即可
import torch.distributed.fsdp as _fsdp
if not hasattr(_fsdp, "FSDPModule"):
    class FSDPModule:  # noqa: D401  占位类型，单卡训练不会有实例命中
        """torch 2.3 占位 FSDP2 类型；isinstance 恒为 False。"""
    _fsdp.FSDPModule = FSDPModule

if __name__ == "__main__":
    sub = sys.argv[1]
    sys.argv = [f"swift-{sub}"] + sys.argv[2:]

    # 复刻 swift CLI 的初始化序列（见 swift/cli/sft.py）
    from swift.cli.utils import try_use_single_device_mode
    try_use_single_device_mode()
    from swift.ray_utils import try_init_ray
    try_init_ray()

    from swift.pipelines import sft_main, rlhf_main, export_main
    if sub == "sft":
        sft_main()
    elif sub == "rlhf":
        rlhf_main()
    elif sub == "export":
        export_main()
    else:
        raise SystemExit(f"未支持的子命令: {sub}")
