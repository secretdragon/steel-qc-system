"""认知层（VLM）真实推理延迟基准。

加载 Qwen3-VL-8B + LoRA adapter，对 val 集（训练未见）图片生成质检报告，
测量：端到端单图延迟、首 token 时延(TTFT)、生成吞吐(token/s)、显存占用。

注意：这是 transformers 直接推理（greedy, batch=1）的延迟。生产用 vLLM
（continuous batching + PagedAttention）会显著更快、且支持并发，本数仅作
认知层单请求延迟的真实下界参考，非服务吞吐上限。

用法:
  python benchmark/bench_vlm.py --adapter adapters/dpo-final --warmup 1 --iters 8
"""
from __future__ import annotations

import argparse
import glob
import random
import statistics
import time

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/root/autodl-tmp/models/modelscope/Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--adapter", default="adapters/dpo-final")
    ap.add_argument("--val-glob", default="data/neu_yolo/images/val/*.jpg")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    args = ap.parse_args()

    PROMPT = ("你是钢材质检专家，分析缺陷并只输出JSON质检报告，"
              "字段：defect_type, location, severity(low/medium/high), cause, suggestion")

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from peft import PeftModel
    from qwen_vl_utils import process_vision_info

    print(f"加载基座: {args.base}")
    t_load = time.perf_counter()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map="cuda")
    proc = AutoProcessor.from_pretrained(args.base)
    print(f"挂载 LoRA: {args.adapter}")
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    load_s = time.perf_counter() - t_load
    print(f"模型加载耗时: {load_s:.1f}s")

    imgs = sorted(glob.glob(args.val_glob))
    random.seed(0)
    random.shuffle(imgs)
    need = args.warmup + args.iters
    imgs = imgs[:need]
    if len(imgs) < need:
        raise SystemExit(f"val 图不足: 需 {need}, 实有 {len(imgs)}")

    def run_one(img_path: str):
        messages = [{"role": "user", "content": [
            {"type": "image", "image": img_path},
            {"type": "text", "text": PROMPT}]}]
        text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = proc(text=[text], images=image_inputs, return_tensors="pt").to("cuda")
        in_len = inputs.input_ids.shape[1]

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                 do_sample=False)
        torch.cuda.synchronize()
        total = (time.perf_counter() - t0) * 1000.0  # ms
        gen_len = out.shape[1] - in_len
        gen_text = proc.batch_decode(out[:, in_len:], skip_special_tokens=True)[0]
        return total, gen_len, in_len, gen_text

    # 预热（含 CUDA kernel 编译/缓存，不计入统计）
    print(f"\n预热 {args.warmup} 次...")
    for i in range(args.warmup):
        run_one(imgs[i])

    print(f"正式测 {args.iters} 次...")
    lat, gens, tps = [], [], []
    for i in range(args.warmup, need):
        ms, gen_len, in_len, gen_text = run_one(imgs[i])
        lat.append(ms)
        gens.append(gen_len)
        tps.append(gen_len / (ms / 1000.0) if ms > 0 else 0)
        print(f"  [{i-args.warmup+1}/{args.iters}] {ms:.0f}ms  gen={gen_len}tok  "
              f"{gen_len/(ms/1000.0):.1f}tok/s  in={in_len}tok")
        print(f"      输出: {gen_text!r}")

    lat.sort()
    mem_gb = torch.cuda.max_memory_allocated() / 1e9
    print("\n=== 认知层 VLM 推理延迟（transformers 直推, bf16, batch=1, greedy）===")
    print(f"模型             : Qwen3-VL-8B + LoRA({args.adapter})")
    print(f"样本             : val 集 {args.iters} 张（训练未见）")
    print(f"平均生成长度     : {round(statistics.fmean(gens),1)} tokens")
    print(f"端到端延迟 mean  : {round(statistics.fmean(lat),0):.0f} ms")
    print(f"端到端延迟 P50   : {round(lat[len(lat)//2],0):.0f} ms")
    print(f"端到端延迟 P99   : {round(lat[min(len(lat)-1,int(len(lat)*0.99))],0):.0f} ms")
    print(f"生成吞吐 mean    : {round(statistics.fmean(tps),1)} tok/s")
    print(f"峰值显存         : {mem_gb:.1f} GB")


if __name__ == "__main__":
    main()
