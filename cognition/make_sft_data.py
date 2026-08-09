"""Day4：半自动构造 LoRA SFT 多模态指令数据。

用 "已知类别+框坐标 + 规则模板" 生成质检/巡检报告标准答案。
支持 --domain steel|road 切换业务场景。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from domains.registry import get_domain


def severity_by_area(box, img_w=200, img_h=200) -> str:
    x1, y1, x2, y2 = box
    area_ratio = ((x2 - x1) * (y2 - y1)) / (img_w * img_h + 1e-6)
    if area_ratio > 0.25:
        return "high"
    if area_ratio > 0.08:
        return "medium"
    return "low"


def build_answer(cfg, cls: str, box) -> dict:
    kb = cfg.defect_kb
    name, loc, cause, sug = kb.get(cls, (cls, "路面", "未知", "复检"))
    return {
        "defect_type": name,
        "location": loc,
        "severity": severity_by_area(box),
        "cause": cause,
        "suggestion": sug,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="steel", choices=["steel", "road"])
    ap.add_argument("--labels-dir", default=None)
    ap.add_argument("--images-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = get_domain(args.domain)
    labels_dir = args.labels_dir or str(Path(cfg.data_yaml).parent / "labels/train")
    images_dir = args.images_dir or str(Path(cfg.data_yaml).parent / "images/train")
    out_path = Path(args.out or f"cognition/data/sft_{args.domain}.jsonl")

    import random

    classes = list(cfg.classes)
    labels = sorted(Path(labels_dir).glob("*.txt"))
    if not labels:
        raise SystemExit(f"标签目录为空：{labels_dir}，请先准备 {args.domain} 数据集")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    by_cls: dict[int, list] = {i: [] for i in range(len(classes))}
    for lb in labels:
        lines = lb.read_text().strip().splitlines()
        if not lines:
            continue
        cls_id = int(lines[0].split()[0])
        if cls_id in by_cls:
            by_cls[cls_id].append(lb)

    rng = random.Random(args.seed)
    per_cls = max(1, args.limit // len(classes))
    picked: list = []
    for _cid, items in by_cls.items():
        rng.shuffle(items)
        picked.extend(items[:per_cls])
    rng.shuffle(picked)

    n = 0
    with out_path.open("w", encoding="utf-8") as f:
        for lb in picked:
            lines = lb.read_text().strip().splitlines()
            parts = lines[0].split()
            cls_id = int(parts[0])
            cx, cy, w, h = map(float, parts[1:5])
            box = ((cx - w / 2) * 200, (cy - h / 2) * 200,
                   (cx + w / 2) * 200, (cy + h / 2) * 200)
            cls = classes[cls_id] if cls_id < len(classes) else classes[-1]
            answer = build_answer(cfg, cls, box)

            img = Path(images_dir) / (lb.stem + ".jpg")
            if not img.exists():
                img = Path(images_dir) / (lb.stem + ".png")
            rec = {
                "messages": [
                    {"role": "user", "content": cfg.sft_user_prompt},
                    {"role": "assistant",
                     "content": json.dumps(answer, ensure_ascii=False)},
                ],
                "images": [str(img.resolve())],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1

    print(f"[{args.domain}] 已生成 {n} 条 SFT -> {out_path}（每类约 {per_cls} 条）")


if __name__ == "__main__":
    main()
