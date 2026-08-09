"""Day2：Network Slimming 结构化通道剪枝（研究亮点）。

流程（Liu et al. 2017）：
  1) 稀疏训练：BN 层 γ(scale) 加 L1 正则，使不重要通道的 γ 趋近 0
  2) 剪枝：按 γ 重要度做依赖图感知的结构化通道裁剪（真正减 FLOPs）
  3) fine-tune：恢复精度（见 finetune.py）

要点：
- 必须是结构化（通道级）剪枝。非结构化稀疏在 GPU 上不真正加速。
- 用 torch-pruning 的 DependencyGraph 处理 YOLO 的跳连 / concat / C3k2 分支，
  否则手工裁剪通道会因依赖不一致而 shape 崩溃。
- 重要度判据用 BN 的 γ（BNScaleImportance），与 Network Slimming 一致；
  稀疏训练(add_bn_l1_grad)能让 γ 分布更"该剪的趋零"，剪枝损失更小。

本脚本输出：
- 剪枝后权重（保留 ultralytics 可重载的 ckpt 结构，供 finetune.py 继续训练）
- 剪枝前后 params / MACs / 各层通道对比
"""
from __future__ import annotations

import argparse


def add_bn_l1_grad(model, l1_lambda: float = 1e-4):
    """稀疏训练用：在 backward 之后、optimizer.step 之前给 BN 的 γ 梯度加 L1。

    用法（在自定义训练循环里）：
        loss.backward()
        add_bn_l1_grad(model, l1_lambda)
        optimizer.step()
    """
    import torch.nn as nn

    for m in model.modules():
        if isinstance(m, (nn.BatchNorm2d,)):
            if m.weight.grad is not None:
                m.weight.grad.add_(l1_lambda * m.weight.data.sign())


def gamma_stats(model):
    """收集所有 BN γ 的绝对值（诊断 γ 分布用）。"""
    import torch
    import torch.nn as nn

    gammas = []
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            gammas.append(m.weight.data.abs().clone())
    return torch.cat(gammas) if gammas else None


def _find_detect(model):
    """返回 Detect 头模块（YOLO 检测头，输出层不可剪）。"""
    from ultralytics.nn.modules.head import Detect

    for m in model.modules():
        if isinstance(m, Detect):
            return m
    return None


def _ignored_layers(model):
    """不可剪的层：
    1) Detect 头输出分支(cv2/cv3 末层)与 DFL —— 输出通道与 reg(4*reg_max)/cls(nc)
       语义绑定，剪了会破坏解码。
    2) C2PSA 注意力模块内的全部 Conv —— 其 Attention 有 qkv split，torch-pruning
       的依赖图索引映射处理不了这种 split（会 IndexError），整块跳过。
    3) C2f/C3k2 的 cv1 —— 其 forward 用 `cv1(x).chunk(2,1)` 切分后，一半进
       bottleneck、一半直连，最终 concat。该 split 切片被多个消费者使用，
       torch-pruning（1.4~1.6 均如此）无法把切片映射回 split 索引：
       split_sizes 长度为 2 但 split 节点的 outputs 边数 >2，导致
       `split_sizes[i]` 越界 / BN 重要度索引越界。把 cv1 输出通道固定（加入
       ignored），即可绕开整个 split-concat 耦合，cv2/bottleneck/backbone 等
       其余 Conv 仍正常参与剪枝。
    其余 backbone/neck 的常规 Conv 都可作为剪枝目标。
    """
    import torch.nn as nn
    from ultralytics.nn.modules.block import C2PSA, C2f

    det = _find_detect(model)
    ignored = []
    if det is not None:
        # cv2: 回归分支, cv3: 分类分支，二者每条都是 Sequential，末层 Conv2d 是输出层
        for seq in list(getattr(det, "cv2", [])) + list(getattr(det, "cv3", [])):
            last_conv = None
            for sub in seq.modules():
                if isinstance(sub, nn.Conv2d):
                    last_conv = sub
            if last_conv is not None:
                ignored.append(last_conv)
        # DFL 的卷积是固定权重，不参与剪枝
        if hasattr(det, "dfl") and hasattr(det.dfl, "conv"):
            ignored.append(det.dfl.conv)
    # C2PSA 注意力整块跳过（含 qkv split，torch-pruning 不兼容）
    for m in model.modules():
        if isinstance(m, C2PSA):
            for sub in m.modules():
                if isinstance(sub, nn.Conv2d):
                    ignored.append(sub)
    # C2f/C3k2 的 cv1 跳过（chunk→concat 多消费者，torch-pruning 索引映射缺陷）
    for m in model.modules():
        if isinstance(m, C2f):
            for sub in m.cv1.modules():
                if isinstance(sub, nn.Conv2d):
                    ignored.append(sub)
    return ignored


def prune_model(model, prune_ratio: float, imgsz: int = 640, device: str = "cpu"):
    """对 DetectionModel 做依赖图感知的结构化通道剪枝。

    返回 (剪枝后的 model, 统计 dict)。
    """
    import torch
    import torch_pruning as tp

    model.to(device)
    # 关键点 1：必须 train 模式追踪依赖图。eval 模式下 Detect 头会解码出
    # anchor/stride（buffer 运算），切断 grad_fn 链，torch-pruning 无法回溯。
    model.train()
    # 关键点 2：ultralytics 加载推理权重时冻结了所有参数(requires_grad=False)，
    # 导致 forward 不建计算图，依赖图为空。剪枝前必须解冻。
    for p in model.parameters():
        p.requires_grad_(True)

    example = torch.randn(1, 3, imgsz, imgsz, device=device)

    # 关键点 3：train 模式下 DetectionModel 返回 dict，需提取特征图张量
    # 供 torch-pruning 反向追踪依赖。
    def output_transform(out):
        if isinstance(out, dict) and "feats" in out:
            return list(out["feats"])
        if isinstance(out, (list, tuple)):
            return [t for t in out if torch.is_tensor(t)]
        return out

    base_macs, base_params = tp.utils.count_ops_and_params(model, example)

    # BNScaleImportance：用 BN γ 的绝对值作为通道重要度 —— 即 Network Slimming 判据
    importance = tp.importance.BNScaleImportance()
    ignored = _ignored_layers(model)

    pruner = tp.pruner.MetaPruner(
        model,
        example,
        importance=importance,
        pruning_ratio=prune_ratio,
        ignored_layers=ignored,
        global_pruning=True,  # 全局阈值：跨层统一比较 γ，与 Network Slimming 一致
        output_transform=output_transform,
    )
    pruner.step()

    pruned_macs, pruned_params = tp.utils.count_ops_and_params(model, example)
    stats = {
        "base_params_M": base_params / 1e6,
        "pruned_params_M": pruned_params / 1e6,
        "params_drop": 1 - pruned_params / base_params,
        "base_macs_G": base_macs / 1e9,
        "pruned_macs_G": pruned_macs / 1e9,
        "macs_drop": 1 - pruned_macs / base_macs,
    }
    return model, stats


def save_pruned_ckpt(yolo, out_path: str):
    """保存剪枝后权重，保留 ultralytics ckpt 结构以便 finetune.py 重载。"""
    import torch
    from pathlib import Path

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    dm = yolo.model
    ckpt = {
        "model": dm.half() if next(dm.parameters()).is_cuda else dm,
        "epoch": -1,
        "best_fitness": None,
        "ema": None,
        "updates": None,
        "optimizer": None,
        "train_args": getattr(yolo, "overrides", {}) or {},
        "date": "",
        "version": "",
    }
    torch.save(ckpt, out_path)
    dm.float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/detect/perception/runs/baseline-3/weights/best.pt")
    ap.add_argument("--prune-ratio", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu",
                    help="剪枝本身在 CPU 上做即可，避免占显存；fine-tune 再上 GPU")
    ap.add_argument("--out", default="perception/runs/pruned/pruned.pt")
    ap.add_argument("--scan", default="",
                    help="逗号分隔的多个剪枝率，仅统计 params/MACs 不保存，用于画压缩曲线")
    args = ap.parse_args()

    from ultralytics import YOLO

    if args.scan:
        ratios = [float(x) for x in args.scan.split(",")]
        print(f"{'ratio':>6} | {'params(M)':>9} | {'MACs(G)':>8} | {'params↓':>7} | {'MACs↓':>6}")
        for r in ratios:
            y = YOLO(args.weights)  # 每个比例重载干净权重
            _, s = prune_model(y.model, r, args.imgsz, args.device)
            print(f"{r:>6.2f} | {s['pruned_params_M']:>9.3f} | {s['pruned_macs_G']:>8.3f} | "
                  f"{s['params_drop']*100:>6.1f}% | {s['macs_drop']*100:>5.1f}%")
        return

    y = YOLO(args.weights)
    g = gamma_stats(y.model)
    if g is None:
        raise SystemExit("未找到 BN 层，无法剪枝")
    print(f"BN γ 统计: n={g.numel()} mean={g.mean():.4f} "
          f"min={g.min():.4f} max={g.max():.4f}")

    y.model, stats = prune_model(y.model, args.prune_ratio, args.imgsz, args.device)
    print("\n=== 剪枝前后对比 ===")
    print(f"params: {stats['base_params_M']:.3f}M -> {stats['pruned_params_M']:.3f}M "
          f"(↓{stats['params_drop']*100:.1f}%)")
    print(f"MACs  : {stats['base_macs_G']:.3f}G -> {stats['pruned_macs_G']:.3f}G "
          f"(↓{stats['macs_drop']*100:.1f}%)")

    save_pruned_ckpt(y, args.out)
    print(f"\n剪枝后权重已保存 -> {args.out}")
    print("下一步：python perception/finetune.py "
          f"--weights {args.out}  # 小学习率恢复精度")


if __name__ == "__main__":
    main()
