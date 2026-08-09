"""Day6：把训练产出的最终 checkpoint 整理成 vLLM 可直接加载的稳定目录。

ms-swift 产出在 adapters/{sft,dpo}/v0-时间戳/checkpoint-N/ 这种带时间戳+
子目录的路径里，且混有 optimizer.pt/scheduler.pt 等训练态文件。vLLM
--lora-modules qc=<dir> 期望目录下直接是 adapter_config.json + adapter_model.safetensors。

本脚本：自动找最新 run 的最终 checkpoint，复制 vLLM 所需的最小文件集到
adapters/<stage>-final/（与 docker-compose 挂载路径对齐）。
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

# vLLM/peft 加载 LoRA 只需这两个；config 决定结构，safetensors 是权重
NEEDED = ["adapter_config.json", "adapter_model.safetensors"]


def latest_checkpoint(stage_dir: Path) -> Path:
    """在 adapters/<stage>/ 下找最新 run 的最大 step checkpoint。"""
    runs = sorted(stage_dir.glob("v*-*"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise SystemExit(f"未找到训练 run：{stage_dir}/v*-*")
    run = runs[-1]
    cks = list(run.glob("checkpoint-*"))
    if not cks:
        raise SystemExit(f"run 内无 checkpoint：{run}")
    # 按 step 数取最大
    def step(p: Path) -> int:
        m = re.search(r"checkpoint-(\d+)", p.name)
        return int(m.group(1)) if m else -1
    return max(cks, key=step)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["sft", "dpo"], default="dpo",
                    help="导出哪个阶段的 adapter（部署默认用 dpo）")
    ap.add_argument("--src", default=None, help="直接指定 checkpoint 目录（覆盖自动查找）")
    ap.add_argument("--out", default=None, help="输出目录（默认 adapters/<stage>-final）")
    args = ap.parse_args()

    if args.src:
        ck = Path(args.src)
    else:
        ck = latest_checkpoint(Path("adapters") / args.stage)
    out = Path(args.out) if args.out else Path("adapters") / f"{args.stage}-final"

    if not ck.exists():
        raise SystemExit(f"checkpoint 不存在：{ck}")
    out.mkdir(parents=True, exist_ok=True)

    copied = []
    for name in NEEDED:
        srcf = ck / name
        if not srcf.exists():
            raise SystemExit(f"缺少 {name}：{srcf}（该 checkpoint 不完整）")
        shutil.copy2(srcf, out / name)
        copied.append(name)

    print(f"已导出 {args.stage} adapter：{ck}  ->  {out}")
    for c in copied:
        sz = (out / c).stat().st_size / 1e6
        print(f"  {c}  ({sz:.1f} MB)")
    print(f"\nvLLM 加载：--lora-modules qc={out}")


if __name__ == "__main__":
    main()
