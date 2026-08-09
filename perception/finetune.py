"""Day2：剪枝后 fine-tune，恢复被结构化剪枝损失的精度。

剪枝直接砍掉通道后 mAP 会掉，需在原数据上再训练若干 epoch 让剩余通道
重新适配。学习率通常比 baseline 小（从已训练权重继续），epoch 也更少。

产出：fine-tune 后的权重 + 恢复后的 mAP，用于和 baseline 对比，
填 docs 第 8 节"剪枝：压缩 50%，mAP 损失 <2%"那张表。

关键点：不能用 `YOLO(pruned.pt).train()`。ultralytics 的 Model.train 会
执行 `trainer.model = trainer.get_model(cfg=self.model.yaml, weights=...)`，
用原始架构 YAML（通道数还是未剪枝的）重建网络，只迁移形状匹配的层，
剪枝结构整个丢失（参数量退回 2.59M）。
正确做法：直接构造 DetectionTrainer，把剪枝后的 nn.Module 赋给
trainer.model。BaseTrainer.setup_model 见到 self.model 已是 nn.Module 即
早退、不再重建，剪枝结构得以保留。
"""
from __future__ import annotations

import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="perception/runs/pruned/pruned.pt",
                    help="prune_slim 产出的剪枝后权重")
    ap.add_argument("--data", default="data/neu_yolo/data.yaml")
    ap.add_argument("--epochs", type=int, default=50,
                    help="恢复训练通常比 baseline 少")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr0", type=float, default=0.001,
                    help="比 baseline 小，避免破坏已学到的特征")
    ap.add_argument("--project", default="perception/runs")
    ap.add_argument("--name", default="pruned_finetune")
    args = ap.parse_args()

    import torch
    from ultralytics.models.yolo.detect import DetectionTrainer

    # 1) 取出剪枝后的 nn.Module（DetectionModel），还原成 float 训练精度
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    pruned = ckpt["model"].float()
    pruned_params = sum(p.numel() for p in pruned.parameters()) / 1e6
    print(f"载入剪枝模型: {pruned_params:.3f}M 参数")
    for p in pruned.parameters():
        p.requires_grad_(True)

    # 2) 直接构造 DetectionTrainer，注入剪枝模型（绕开 Model.train 的重建）
    #    amp=False：AMP 自检会下载参考模型 yolo26n.pt，离线环境下载失败会中断；
    #    剪枝微调不依赖该自检，直接关闭。
    overrides = dict(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        lr0=args.lr0, project=args.project, name=args.name, device=0, amp=False,
        model=args.weights,  # 仅作元信息，setup_model 不会用它重建
    )
    trainer = DetectionTrainer(overrides=overrides)
    trainer.model = pruned  # 关键：setup_model 见到 nn.Module 即早退，保留剪枝结构
    trainer.train()

    # 3) 训练后验证恢复精度
    from ultralytics import YOLO

    best = trainer.best if trainer.best.exists() else trainer.last
    model = YOLO(str(best))
    final_params = sum(p.numel() for p in model.model.parameters()) / 1e6
    print(f"fine-tune 后模型参数: {final_params:.3f}M（确认剪枝结构保留）")
    metrics = model.val(data=args.data, project=args.project, name=f"{args.name}_val")
    print(f"[fine-tune 后] mAP@0.5 = {metrics.box.map50:.4f}  "
          f"mAP@0.5:0.95 = {metrics.box.map:.4f}")
    print("对比 baseline 的 mAP，记录精度恢复情况 -> 压缩-精度曲线。")


if __name__ == "__main__":
    main()
