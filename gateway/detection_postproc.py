"""感知层前/后处理：letterbox 预处理 + YOLO raw 输出解码 + NMS。

与 Day3 导出/Triton 配置严格对齐：
- 输入：FP32 [B,3,640,640]，letterbox（保持长宽比 + 灰边填充）。
- 输出：raw [B, 4+nc, anchors] = [B,10,8400]（4 box(cx,cy,w,h) + 6 类分数）。
  端到端 NMS 子图在 TRT FP16 下编译失败，故 NMS 在此客户端侧做（详见 DEVLOG Day3）。

纯 NumPy 实现，不依赖 Triton/torch，便于单测覆盖解码与 NMS 正确性。
"""
from __future__ import annotations

import numpy as np


def letterbox(img: np.ndarray, new_size: int = 640,
              color: int = 114) -> tuple[np.ndarray, float, tuple[int, int]]:
    """等比缩放 + 居中灰边填充到 new_size×new_size。

    返回 (chw_float32_norm, ratio, (pad_w, pad_h))，供后处理把框还原到原图坐标。
    """
    h, w = img.shape[:2]
    r = min(new_size / h, new_size / w)
    nh, nw = int(round(h * r)), int(round(w * r))

    import cv2
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_size, new_size, 3), color, dtype=np.uint8)
    pad_w, pad_h = (new_size - nw) // 2, (new_size - nh) // 2
    canvas[pad_h:pad_h + nh, pad_w:pad_w + nw] = resized

    # BGR->RGB, HWC->CHW, [0,255]->[0,1]
    chw = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.ascontiguousarray(chw), r, (pad_w, pad_h)


def _xywh2xyxy(x: np.ndarray) -> np.ndarray:
    y = np.empty_like(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2
    y[..., 1] = x[..., 1] - x[..., 3] / 2
    y[..., 2] = x[..., 0] + x[..., 2] / 2
    y[..., 3] = x[..., 1] + x[..., 3] / 2
    return y


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """标准 NMS，返回保留框的索引（按分数降序）。"""
    if boxes.shape[0] == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = (xx2 - xx1).clip(0)
        h = (yy2 - yy1).clip(0)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


def decode(raw: np.ndarray, ratio: float, pad: tuple[int, int],
           orig_shape: tuple[int, int], classes: list[str],
           conf_thr: float = 0.25, iou_thr: float = 0.45) -> list[dict]:
    """解码单图 raw 输出 [4+nc, anchors] -> 还原到原图坐标的检测框列表。

    raw[:4]=box(cx,cy,w,h, letterbox坐标系)，raw[4:]=各类分数。
    """
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim == 3:  # [1,10,8400] -> [10,8400]
        raw = raw[0]
    pred = raw.T  # [anchors, 4+nc]

    boxes_xywh = pred[:, :4]
    cls_scores = pred[:, 4:]
    cls_ids = cls_scores.argmax(axis=1)
    confs = cls_scores.max(axis=1)

    m = confs >= conf_thr
    if not m.any():
        return []
    boxes_xywh, cls_ids, confs = boxes_xywh[m], cls_ids[m], confs[m]
    boxes = _xywh2xyxy(boxes_xywh)

    # letterbox 坐标 -> 原图坐标
    pad_w, pad_h = pad
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_w) / ratio
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_h) / ratio
    oh, ow = orig_shape
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, ow)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, oh)

    # 逐类 NMS
    results = []
    for c in np.unique(cls_ids):
        idx = np.where(cls_ids == c)[0]
        keep = _nms(boxes[idx], confs[idx], iou_thr)
        for k in keep:
            j = idx[k]
            cls_name = classes[int(c)] if int(c) < len(classes) else str(int(c))
            results.append({
                "x1": float(boxes[j, 0]), "y1": float(boxes[j, 1]),
                "x2": float(boxes[j, 2]), "y2": float(boxes[j, 3]),
                "cls": cls_name, "conf": float(confs[j]),
            })
    results.sort(key=lambda d: d["conf"], reverse=True)
    return results
