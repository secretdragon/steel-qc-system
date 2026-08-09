"""Day1：YOLOv11n baseline 训练，产出 mAP@0.5 基线。"""
from __future__ import annotations

import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/neu_yolo/data.yaml")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--project", default="perception/runs")
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--amp", action="store_true",
                    help="开启 AMP 自检（会从 GitHub 下 yolo26n.pt，外网慢时勿开）")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    # amp 默认关：4090 必然支持 AMP，关掉自检可避免依赖 GitHub 下载探测权重。
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        project=args.project, name=args.name, device=0, amp=args.amp,
    )
    metrics = model.val(data=args.data, project=args.project, name=f"{args.name}_val")
    print(f"mAP@0.5 = {metrics.box.map50:.4f}  mAP@0.5:0.95 = {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
