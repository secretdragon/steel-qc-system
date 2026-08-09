"""NEU-DET 数据准备。

支持两种数据来源：

A) HF 镜像（本机网络默认走这条，外网不通时用 hf-mirror.com）
   数据集 newguyme/neu_det_caption 含: image(原图) / label_str(6类) / location_map(缺陷位置图)。
   本脚本用 scipy 连通域从 location_map 派生 bounding box -> YOLO 标注。
   已验证各类别框面积占比有区分度（scratches~0.17 细长，crazing~0.83 大面积），
   即派生框具备真实定位意义、非退化为整图。

   用法：
     python scripts/prepare_neu_det.py --source hf --dst data/neu_yolo

B) 本地 VOC（若你已另行拿到官方 VOC xml 版）
   期望: data/NEU-DET/{IMAGES,ANNOTATIONS}
   用法：
     python scripts/prepare_neu_det.py --source voc --src data/NEU-DET --dst data/neu_yolo

输出（YOLO 风格）：
  data/neu_yolo/
    images/{train,val}/*.jpg
    labels/{train,val}/*.txt
    data.yaml
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

# 固化 HF 镜像端点（外网不通时必需）。允许外部已设置则不覆盖。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

CLASSES = [
    "crazing", "inclusion", "patches",
    "pitted_surface", "rolled-in_scale", "scratches",
]
# NEU-DET 原始 xml 里类别名映射（不同来源命名略有差异，按需补充）
NAME_MAP = {
    "crazing": "crazing", "Cr": "crazing",
    "inclusion": "inclusion", "In": "inclusion",
    "patches": "patches", "Pa": "patches",
    "pitted_surface": "pitted_surface", "PS": "pitted_surface",
    "rolled-in_scale": "rolled-in_scale", "RS": "rolled-in_scale",
    "scratches": "scratches", "Sc": "scratches",
}
# caption 集 label_str 可能出现的同义写法 -> 标准类名
LABEL_NORM = {
    "crazing": "crazing", "cr": "crazing",
    "inclusion": "inclusion", "in": "inclusion",
    "patches": "patches", "pa": "patches",
    "pitted_surface": "pitted_surface", "pitted": "pitted_surface", "ps": "pitted_surface",
    "rolled-in_scale": "rolled-in_scale", "rolled_in_scale": "rolled-in_scale", "rs": "rolled-in_scale",
    "scratches": "scratches", "sc": "scratches",
}
CLS2ID = {c: i for i, c in enumerate(CLASSES)}


def _find_dir(root: Path, names: list[str]) -> Path | None:
    for n in names:
        p = root / n
        if p.is_dir():
            return p
    return None


def voc_to_yolo(xml_path: Path) -> list[str]:
    tree = ET.parse(xml_path)
    r = tree.getroot()
    size = r.find("size")
    w = float(size.find("width").text)
    h = float(size.find("height").text)
    lines = []
    for obj in r.findall("object"):
        raw = obj.find("name").text.strip()
        cls = NAME_MAP.get(raw, raw)
        if cls not in CLS2ID:
            continue
        b = obj.find("bndbox")
        x1, y1 = float(b.find("xmin").text), float(b.find("ymin").text)
        x2, y2 = float(b.find("xmax").text), float(b.find("ymax").text)
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"{CLS2ID[cls]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


# ----------------- location_map -> 多框派生（HF 源） -----------------
def boxes_from_location_map(lm, min_area_frac: float = 0.003):
    """从缺陷位置图用连通域提取多个 bounding box。

    返回归一化的 [(cx,cy,bw,bh), ...]。
    min_area_frac: 过滤掉面积小于全图该比例的噪声连通块。
    """
    import numpy as np
    from scipy import ndimage

    arr = np.asarray(lm.convert("L"))
    h, w = arr.shape
    mask = arr > 0
    if not mask.any():
        return []

    labeled, n = ndimage.label(mask)
    min_area = max(1, int(min_area_frac * h * w))
    out = []
    for i in range(1, n + 1):
        ys, xs = np.where(labeled == i)
        if xs.size < min_area:
            continue
        x1, x2 = xs.min(), xs.max()
        y1, y2 = ys.min(), ys.max()
        cx = (x1 + x2) / 2 / w
        cy = (y1 + y2) / 2 / h
        bw = (x2 - x1 + 1) / w
        bh = (y2 - y1 + 1) / h
        out.append((cx, cy, bw, bh))

    # 极端情况：连通块都被过滤掉，则退回用整体非零区域的外接框
    if not out:
        ys, xs = np.where(mask)
        x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
        out.append((
            (x1 + x2) / 2 / w, (y1 + y2) / 2 / h,
            (x2 - x1 + 1) / w, (y2 - y1 + 1) / h,
        ))
    return out


def prepare_from_hf(dst: Path, val_ratio: float, seed: int, limit: int | None):
    """从 HF 镜像下载 caption 集，派生检测框，转 YOLO。"""
    from datasets import load_dataset

    print(f"[HF] endpoint={os.environ.get('HF_ENDPOINT')}  加载 newguyme/neu_det_caption ...")
    ds = load_dataset("newguyme/neu_det_caption", split="train")
    n_total = len(ds)
    print(f"[HF] 样本总数={n_total}")

    idxs = list(range(n_total))
    random.seed(seed)
    random.shuffle(idxs)
    if limit:
        idxs = idxs[:limit]
    n_val = int(len(idxs) * val_ratio)
    val_set = set(idxs[:n_val])

    for sp in ["train", "val"]:
        (dst / "images" / sp).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / sp).mkdir(parents=True, exist_ok=True)

    n_ok, n_skip = 0, 0
    per_class = {c: 0 for c in CLASSES}
    for j, i in enumerate(idxs):
        row = ds[i]
        raw_label = str(row.get("label_str", "")).strip().lower()
        cls = LABEL_NORM.get(raw_label, raw_label if raw_label in CLS2ID else None)
        if cls is None or "location_map" not in row or row["location_map"] is None:
            n_skip += 1
            continue
        boxes = boxes_from_location_map(row["location_map"])
        if not boxes:
            n_skip += 1
            continue

        split = "val" if i in val_set else "train"
        stem = f"{cls}_{j:05d}"
        img = row["image"].convert("RGB")
        img.save(dst / "images" / split / f"{stem}.jpg")
        cid = CLS2ID[cls]
        lines = [f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cx, cy, bw, bh in boxes]
        (dst / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
        per_class[cls] += 1
        n_ok += 1

    _write_yaml(dst)
    print(f"[HF] 完成：{n_ok} 张转换，{n_skip} 张跳过。各类别：{per_class}")
    print(f"[HF] data.yaml -> {dst / 'data.yaml'}")


def _write_yaml(dst: Path):
    (dst / "data.yaml").write_text(
        f"path: {dst.resolve()}\n"
        f"train: images/train\nval: images/val\n"
        f"nc: {len(CLASSES)}\nnames: {CLASSES}\n"
    )


def _iter_images(d: Path):
    """递归收集图片（官方结构下 images 按类别分子目录）。"""
    exts = {".jpg", ".png", ".jpeg", ".bmp"}
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in exts)


def prepare_from_official(src: Path, dst: Path):
    """适配官方 NEU-DET 结构（已自带 train/validation 划分、真实 VOC 框）。

    期望:
      src/train/images/<class>/*.jpg + src/train/annotations/*.xml
      src/validation/images/<class>/*.jpg + src/validation/annotations/*.xml
    """
    split_map = {"train": "train", "validation": "val"}
    for sp in ["train", "val"]:
        (dst / "images" / sp).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / sp).mkdir(parents=True, exist_ok=True)

    totals = {}
    for src_split, dst_split in split_map.items():
        img_root = src / src_split / "images"
        ann_root = src / src_split / "annotations"
        if not img_root.is_dir() or not ann_root.is_dir():
            raise SystemExit(f"未找到 {img_root} 或 {ann_root}，请确认数据集结构。")

        n_ok, n_no_xml, n_empty = 0, 0, 0
        per_class = {c: 0 for c in CLASSES}
        for img in _iter_images(img_root):
            xml = ann_root / f"{img.stem}.xml"
            if not xml.exists():
                n_no_xml += 1
                continue
            lines = voc_to_yolo(xml)
            if not lines:
                n_empty += 1
                continue
            shutil.copy(img, dst / "images" / dst_split / img.name)
            (dst / "labels" / dst_split / f"{img.stem}.txt").write_text("\n".join(lines))
            cls = img.stem.rsplit("_", 1)[0]
            if cls in per_class:
                per_class[cls] += 1
            n_ok += 1
        totals[dst_split] = (n_ok, n_no_xml, n_empty, per_class)
        print(f"[official] {src_split}->{dst_split}: ok={n_ok} 无xml={n_no_xml} 空标注={n_empty} 各类={per_class}")

    _write_yaml(dst)
    print(f"[official] data.yaml -> {dst / 'data.yaml'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["hf", "voc", "official"], default="hf",
                    help="hf=HF镜像派生框; voc=平铺VOC xml; official=官方NEU-DET(train/validation二级结构,真实框)")
    ap.add_argument("--src", default="data/NEU-DET", help="VOC/official 源目录")
    ap.add_argument("--dst", default="data/neu_yolo")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None,
                    help="只转前 N 张（调试用，默认全量）")
    args = ap.parse_args()

    dst = Path(args.dst)
    if args.source == "hf":
        prepare_from_hf(dst, args.val_ratio, args.seed, args.limit)
        return
    if args.source == "official":
        prepare_from_official(Path(args.src), dst)
        return

    # ----- VOC 分支（后备） -----
    src = Path(args.src)
    img_dir = _find_dir(src, ["IMAGES", "images", "JPEGImages"])
    ann_dir = _find_dir(src, ["ANNOTATIONS", "annotations", "Annotations"])
    if not img_dir or not ann_dir:
        raise SystemExit(
            f"未找到 images/annotations 目录，请确认已下载并解压到 {src}\n"
            "参考脚本顶部的下载说明。"
        )

    dst = Path(args.dst)
    for sp in ["train", "val"]:
        (dst / "images" / sp).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / sp).mkdir(parents=True, exist_ok=True)

    imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".png", ".jpeg", ".bmp"}])
    random.seed(args.seed)
    random.shuffle(imgs)
    n_val = int(len(imgs) * args.val_ratio)
    val_set = set(imgs[:n_val])

    n_ok = 0
    for img in imgs:
        xml = ann_dir / f"{img.stem}.xml"
        if not xml.exists():
            continue
        split = "val" if img in val_set else "train"
        lines = voc_to_yolo(xml)
        shutil.copy(img, dst / "images" / split / img.name)
        (dst / "labels" / split / f"{img.stem}.txt").write_text("\n".join(lines))
        n_ok += 1

    yaml = dst / "data.yaml"
    yaml.write_text(
        f"path: {dst.resolve()}\n"
        f"train: images/train\nval: images/val\n"
        f"nc: {len(CLASSES)}\nnames: {CLASSES}\n"
    )
    print(f"完成：{n_ok} 张已转换。data.yaml -> {yaml}")


if __name__ == "__main__":
    main()
