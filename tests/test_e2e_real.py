"""端到端真实集成测试（不依赖 Docker/Triton/vLLM 服务）。

在当前环境验证完整业务链：
  图片输入 → ONNX 检测 → 级联触发判断 → VLM 生成质检报告 → JSON 合规校验

用 onnxruntime 替代 Triton，transformers+peft 替代 vLLM，逻辑代码完全复用
gateway 的前后处理和级联模块，证明生产路径正确。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# 项目根
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gateway.detection_postproc import decode, letterbox
from gateway.cascade import should_trigger_vlm, select_roi, build_prompt
from gateway.schemas import BBox

# ─── 配置 ───
ONNX_PATH = ROOT / "perception/runs/pruned/finetuned_best.onnx"
ADAPTER_PATH = ROOT / "adapters/dpo-final"
BASE_MODEL = "/root/autodl-tmp/models/modelscope/Qwen/Qwen3-VL-8B-Instruct"
VAL_DIR = ROOT / "data/neu_yolo/images/val"
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
CONF_THR = 0.35
IOU_THR = 0.45
NUM_IMAGES = 6  # 每类取 1 张

REQUIRED_FIELDS = {"defect_type", "location", "severity", "cause", "suggestion"}
VALID_SEVERITY = {"low", "medium", "high"}


def get_test_images(n_per_class: int = 1) -> list[Path]:
    """每类取 n 张 val 图，保证覆盖。"""
    imgs = []
    for cls in CLASSES:
        candidates = sorted(VAL_DIR.glob(f"{cls}_*.jpg"))
        imgs.extend(candidates[:n_per_class])
    return imgs


def run_detection_onnx(img_path: Path, session) -> tuple[list[dict], float]:
    """ONNX 推理 + 后处理，返回检测框和延迟。"""
    img = cv2.imread(str(img_path))
    oh, ow = img.shape[:2]
    chw, ratio, pad = letterbox(img, 640)
    inp = chw[None].astype(np.float32)  # [1,3,640,640]

    t0 = time.perf_counter()
    raw = session.run(None, {"images": inp})[0]  # [1,10,8400]
    det_ms = (time.perf_counter() - t0) * 1000

    dets = decode(raw, ratio, pad, (oh, ow), CLASSES, conf_thr=CONF_THR, iou_thr=IOU_THR)
    return dets, det_ms


def run_vlm(img_path: Path, prompt: str, model, processor) -> tuple[str, float]:
    """transformers 直推 VLM，返回生成文本和延迟。"""
    import torch
    from qwen_vl_utils import process_vision_info

    messages = [{"role": "user", "content": [
        {"type": "image", "image": str(img_path)},
        {"type": "text", "text": prompt}
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, return_tensors="pt").to("cuda")

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    torch.cuda.synchronize()
    vlm_ms = (time.perf_counter() - t0) * 1000

    in_len = inputs.input_ids.shape[1]
    gen_text = processor.batch_decode(out[:, in_len:], skip_special_tokens=True)[0]
    return gen_text, vlm_ms


def validate_report(text: str) -> tuple[bool, str]:
    """校验 VLM 输出是否为合规 JSON 质检报告。"""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return False, f"无 JSON 对象: {text[:80]}"
    try:
        data = json.loads(text[start:end+1])
    except json.JSONDecodeError as e:
        return False, f"JSON 解析失败: {e}"
    
    missing = REQUIRED_FIELDS - set(data.keys())
    if missing:
        return False, f"缺字段: {missing}"
    if data.get("severity") not in VALID_SEVERITY:
        return False, f"severity 非法: {data.get('severity')}"
    if len(data.get("defect_type", "")) < 2:
        return False, f"defect_type 太短: {data.get('defect_type')}"
    return True, "OK"


def main():
    import onnxruntime as ort
    
    print("=" * 70)
    print("  Steel-QC 端到端真实集成测试（ONNX 检测 + VLM 认知）")
    print("=" * 70)

    # ─── 1. 加载检测模型 ───
    print(f"\n[1/4] 加载 ONNX 检测模型: {ONNX_PATH.name}")
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    print(f"  ✓ provider: {sess.get_providers()[0]}")

    # ─── 2. 加载 VLM ───
    print(f"\n[2/4] 加载 VLM: Qwen3-VL-8B + LoRA({ADAPTER_PATH.name})")
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from peft import PeftModel

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        BASE_MODEL, dtype=torch.bfloat16, device_map="cuda")
    processor = AutoProcessor.from_pretrained(BASE_MODEL)
    model = PeftModel.from_pretrained(model, str(ADAPTER_PATH))
    model.eval()
    print(f"  ✓ VLM 就绪，显存: {torch.cuda.memory_allocated()/1e9:.1f} GB")

    # ─── 3. 逐图跑完整级联 ───
    print(f"\n[3/4] 端到端级联测试 ({NUM_IMAGES} 张图)")
    print("-" * 70)
    
    test_imgs = get_test_images(n_per_class=1)
    results = []
    
    for i, img_path in enumerate(test_imgs):
        print(f"\n  [{i+1}/{len(test_imgs)}] {img_path.name}")
        t_total = time.perf_counter()
        
        # 检测
        dets, det_ms = run_detection_onnx(img_path, sess)
        boxes = [BBox(**d) for d in dets]
        print(f"    检测: {len(boxes)} 框, {det_ms:.1f}ms", end="")
        if boxes:
            top = max(boxes, key=lambda b: b.conf)
            print(f" (最高: {top.cls} {top.conf:.2f})")
        else:
            print(" (无检出)")
        
        # 级联判断
        triggered = should_trigger_vlm(boxes)
        print(f"    级联: {'✓ 触发 VLM' if triggered else '✗ 跳过 VLM（降本）'}")
        
        report_text = None
        vlm_ms = 0
        valid = False
        reason = "未触发"
        
        if triggered:
            roi = select_roi(boxes)
            prompt = build_prompt(boxes, roi)
            report_text, vlm_ms = run_vlm(img_path, prompt, model, processor)
            valid, reason = validate_report(report_text)
            print(f"    VLM:  {vlm_ms:.0f}ms, 合规={'✓' if valid else '✗'} ({reason})")
            if report_text:
                # 截取显示
                display = report_text[:120] + ("..." if len(report_text) > 120 else "")
                print(f"    输出: {display}")
        
        total_ms = (time.perf_counter() - t_total) * 1000
        results.append({
            "img": img_path.name,
            "n_boxes": len(boxes),
            "det_ms": det_ms,
            "triggered": triggered,
            "vlm_ms": vlm_ms,
            "valid": valid if triggered else None,
            "total_ms": total_ms,
        })

    # ─── 4. 汇总 ───
    print("\n" + "=" * 70)
    print("  汇总")
    print("=" * 70)
    
    n_total = len(results)
    n_triggered = sum(1 for r in results if r["triggered"])
    n_valid = sum(1 for r in results if r["valid"] is True)
    n_skipped = n_total - n_triggered
    
    det_times = [r["det_ms"] for r in results]
    vlm_times = [r["vlm_ms"] for r in results if r["triggered"]]
    total_times = [r["total_ms"] for r in results]
    
    print(f"\n  图片总数:       {n_total}")
    print(f"  检测有框:       {sum(1 for r in results if r['n_boxes'] > 0)}/{n_total}")
    print(f"  级联触发 VLM:   {n_triggered}/{n_total} (触发率 {n_triggered/n_total*100:.0f}%)")
    print(f"  级联跳过:       {n_skipped}/{n_total} (降本率 {n_skipped/n_total*100:.0f}%)")
    print(f"  VLM 合规率:     {n_valid}/{n_triggered} ({n_valid/n_triggered*100 if n_triggered else 0:.0f}%)")
    
    print(f"\n  检测延迟:  mean={np.mean(det_times):.1f}ms  "
          f"P50={np.median(det_times):.1f}ms  max={max(det_times):.1f}ms")
    if vlm_times:
        print(f"  VLM 延迟:  mean={np.mean(vlm_times):.0f}ms  "
              f"P50={np.median(vlm_times):.0f}ms  max={max(vlm_times):.0f}ms")
    print(f"  端到端:    mean={np.mean(total_times):.0f}ms  "
          f"P50={np.median(total_times):.0f}ms  max={max(total_times):.0f}ms")
    
    # Docker 部署预估
    print("\n" + "=" * 70)
    print("  Docker 部署性能预估")
    print("=" * 70)
    det_trt_ms = 1.26  # Day3 实测 TRT FP16 B=1
    vlm_vllm_factor = 0.7  # vLLM continuous batching 比 transformers 直推快约 30%
    
    print(f"""
  基于已有实测数据推算 Docker 部署（Triton + vLLM + Gateway）性能：

  ┌─────────────────────────────────────────────────────────┐
  │ 组件          │ 本环境实测        │ Docker 预估          │
  ├─────────────────────────────────────────────────────────┤
  │ 检测 (B=1)    │ ONNX {np.mean(det_times):.1f}ms      │ TRT FP16 ~1.3ms      │
  │ VLM (单请求)  │ transformers {np.mean(vlm_times):.0f}ms │ vLLM ~{np.mean(vlm_times)*vlm_vllm_factor:.0f}ms        │
  │ 网关          │ P99 0.62ms(MOCK)  │ <1ms (非瓶颈)       │
  │ 级联端到端    │ {np.mean(total_times):.0f}ms (触发时)   │ ~{det_trt_ms + np.mean(vlm_times)*vlm_vllm_factor:.0f}ms (触发时)  │
  │ 级联降本率    │ {n_skipped/n_total*100:.0f}%            │ 同比例               │
  └─────────────────────────────────────────────────────────┘

  关键结论：
  1. 检测：TRT FP16 比 ONNX 快 ~{np.mean(det_times)/det_trt_ms:.0f}x（已验证）
  2. VLM：vLLM continuous batching + PagedAttention 预计比 transformers 直推
     快 20-30%（单请求），并发场景优势更大（共享 KV cache）
  3. 级联降本：{n_skipped/n_total*100:.0f}% 请求不调 VLM，实际 GPU 成本节省显著
  4. 端到端：触发时 ~{det_trt_ms + np.mean(vlm_times)*vlm_vllm_factor:.0f}ms，未触发时 ~2ms（纯检测）
  5. 吞吐瓶颈在 VLM（单卡 ~{1000/(np.mean(vlm_times)*vlm_vllm_factor):.1f} QPS 触发请求），
     检测层 TRT 不是瓶颈（~800 FPS）
""")
    
    # 最终判定
    all_pass = (n_triggered > 0) and (n_valid == n_triggered)
    print(f"  测试结果: {'✅ 全部通过' if all_pass else '❌ 存在失败'}")
    print("=" * 70)
    
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
