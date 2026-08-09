"""道路缝隙/路面病害数据准备 → YOLO 格式。

支持 RDD 风格 VOC XML（D00/D10/D20/D40）或已有 YOLO 目录整理。

用法：
  # A) 官方 RDD VOC（train/validation 二级目录 + xml 标注）
  python scripts/prepare_road_crack.py --source voc --src data/RDD2022 --dst data/road_yolo

  # B) 平铺 VOC：images/ + annotations/
  python scripts/prepare_road_crack.py --source voc --src data/road_voc --dst data/road_yolo

  # C) 已有 YOLO 目录（含 images/train, labels/train, data.yaml）仅校验/重写 yaml
  python scripts/prepare_road_crack.py --source yolo --src data/road_raw --dst data/road_yolo

输出：
  data/road_yolo/
    images/{train,val}/*.jpg
    labels/{train,val}/*.txt
    data.yaml
"""
from __future__ import annotations

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from domains.registry import ROAD

CLASSES = list(ROAD.classes)
CLS2ID = {c: i for i, c in enumerate(CLASSES)}

# RDD / 常见道路病害标注名 -> 标准类名
NAME_MAP = {
    "d00": "longitudinal_crack", "d01": "longitudinal_crack",
    "longitudinal_crack": "longitudinal_crack", "longitudinal": "longitudinal_crack",
    "纵向裂缝": "longitudinal_crack", "纵向": "longitudinal_crack",
    "d10": "transverse_crack", "d11": "transverse_crack",
    "transverse_crack": "transverse_crack", "transverse": "transverse_crack",
    "横向裂缝": "transverse_crack", "横向": "transverse_crack",
    "d20": "alligator_crack", "alligator_crack": "alligator_crack",
    "alligator": "alligator_crack", "crack": "alligator_crack",
    "网状裂缝": "alligator_crack", "龟裂": "alligator_crack", "网裂": "alligator_crack",
    "d40": "pothole", "d43": "pothole", "d44": "pothole",
    "pothole": "pothole", "坑洞": "pothole",
}


def _norm_name(raw: str) -> str | None:
    key = raw.strip().lower().replace("-", "_").replace(" ", "_")
    return NAME_MAP.get(key) or NAME_MAP.get(raw.strip())


def voc_to_yolo(xml_path: Path) -> list[str]:
    tree = ET.parse(xml_path)
    r = tree.getroot()
    size = r.find("size")
    w = float(size.find("width").text)
    h = float(size.find("height").text)
    lines = []
    for obj in r.findall("object"):
        raw = obj.find("name").text.strip()
        cls = _norm_name(raw)
        if cls is None:
            continue
        b = obj.find("bndbox")
        x1, y1 = float(b.find("xmin").text), float(b.find("ymin").text)
        x2, y2 = float(b.find("xmax").text), float(b.find("ymax").text)
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"{CLS2ID[cls]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def _write_yaml(dst: Path):
    (dst / "data.yaml").write_text(
        f"path: {dst.resolve()}\n"
        f"train: images/train\nval: images/val\n"
        f"nc: {len(CLASSES)}\nnames: {CLASSES}\n"
    )


def _iter_images(d: Path):
    exts = {".jpg", ".png", ".jpeg", ".bmp"}
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in exts)


def prepare_from_official_rdd(src: Path, dst: Path):
    """RDD 官方结构：src/train|validation/{images,annotations}/。"""
    split_map = {"train": "train", "validation": "val", "val": "val"}
    for sp in ["train", "val"]:
        (dst / "images" / sp).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / sp).mkdir(parents=True, exist_ok=True)

    totals = {}
    for src_split, dst_split in split_map.items():
        img_root = src / src_split / "images"
        ann_root = src / src_split / "annotations"
        if not img_root.is_dir() or not ann_root.is_dir():
            continue
        n_ok, n_skip = 0, 0
        per_class = {c: 0 for c in CLASSES}
        for img in _iter_images(img_root):
            xml = ann_root / f"{img.stem}.xml"
            if not xml.exists():
                n_skip += 1
                continue
            lines = voc_to_yolo(xml)
            if not lines:
                n_skip += 1
                continue
            shutil.copy(img, dst / "images" / dst_split / img.name)
            (dst / "labels" / dst_split / f"{img.stem}.txt").write_text("\n".join(lines))
            cid = int(lines[0].split()[0])
            per_class[CLASSES[cid]] += 1
            n_ok += 1
        totals[dst_split] = (n_ok, n_skip, per_class)

    if not totals:
        raise SystemExit(f"未在 {src} 找到 RDD 风格 train/validation 目录。")
    for sp, (ok, skip, pc) in totals.items():
        print(f"[rdd] {sp}: ok={ok} skip={skip} 各类={pc}")
    _write_yaml(dst)


def prepare_from_flat_voc(src: Path, dst: Path, val_ratio: float, seed: int):
    img_dir = next((src / n for n in ["images", "IMAGES", "JPEGImages"] if (src / n).is_dir()), None)
    ann_dir = next((src / n for n in ["annotations", "ANNOTATIONS", "Annotations"] if (src / n).is_dir()), None)
    if not img_dir or not ann_dir:
        raise SystemExit(f"未找到 images/annotations，请检查 {src}")

    for sp in ["train", "val"]:
        (dst / "images" / sp).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / sp).mkdir(parents=True, exist_ok=True)

    imgs = _iter_images(img_dir)
    random.seed(seed)
    random.shuffle(imgs)
    n_val = int(len(imgs) * val_ratio)
    val_set = set(imgs[:n_val])
    n_ok = 0
    for img in imgs:
        xml = ann_dir / f"{img.stem}.xml"
        if not xml.exists():
            continue
        lines = voc_to_yolo(xml)
        if not lines:
            continue
        split = "val" if img in val_set else "train"
        shutil.copy(img, dst / "images" / split / img.name)
        (dst / "labels" / split / f"{img.stem}.txt").write_text("\n".join(lines))
        n_ok += 1
    print(f"[voc] 完成 {n_ok} 张")
    _write_yaml(dst)


def prepare_from_yolo(src: Path, dst: Path):
    """复制/整理已有 YOLO 数据集并强制写入标准 data.yaml。"""
    for sp in ["train", "val"]:
        for kind in ["images", "labels"]:
            s, d = src / kind / sp, dst / kind / sp
            if not s.is_dir():
                raise SystemExit(f"缺少 {s}")
            d.mkdir(parents=True, exist_ok=True)
            for f in s.iterdir():
                if f.is_file():
                    shutil.copy2(f, d / f.name)
    _write_yaml(dst)
    n_train = len(list((dst / "images" / "train").glob("*")))
    n_val = len(list((dst / "images" / "val").glob("*")))
    print(f"[yolo] 复制完成 train={n_train} val={n_val}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["voc", "yolo"], default="voc")
    ap.add_argument("--src", default="data/RDD2022")
    ap.add_argument("--dst", default="data/road_yolo")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    if args.source == "yolo":
        prepare_from_yolo(src, dst)
    else:
        if (src / "train" / "images").is_dir():
            prepare_from_official_rdd(src, dst)
        else:
            prepare_from_flat_voc(src, dst, args.val_ratio, args.seed)
    print(f"data.yaml -> {dst / 'data.yaml'}")


if __name__ == "__main__":
    main()
