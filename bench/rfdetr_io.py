"""Framework-free post-processing for RF-DETR raw outputs (shared by verification, TensorRT bench and mAP eval).

Raw graph outputs (rfdetr 1.13.2 export):
  dets   [B, Q, 4]  boxes, normalized (cx, cy, w, h) in [0, 1]
  labels [B, Q, C]  class logits (C = 91: COCO category-id space, sigmoid / focal-style, no background softmax)
This mirrors rfdetr's PostProcess box path: sigmoid -> top-k over the flattened Q*C scores -> label = idx % C.
"""

from __future__ import annotations

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def postprocess(
    dets: np.ndarray,
    logits: np.ndarray,
    orig_hw: tuple[int, int],
    num_select: int = 300,
    threshold: float | None = None,
) -> dict[str, np.ndarray]:
    """Decode one image (dets [Q,4], logits [Q,C]) into absolute xyxy boxes in the original image."""
    q, c = logits.shape
    prob = sigmoid(logits.astype(np.float32)).reshape(-1)
    k = min(num_select, prob.size)
    idx = np.argpartition(-prob, k - 1)[:k]
    idx = idx[np.argsort(-prob[idx], kind="stable")]
    scores = prob[idx]
    labels = idx % c
    query = idx // c
    cx, cy, w, h = dets[query].astype(np.float32).T
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    H, W = orig_hw
    boxes *= np.array([W, H, W, H], dtype=np.float32)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, W)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, H)
    out = {"scores": scores, "labels": labels, "boxes": boxes, "query": query}
    if threshold is not None:
        keep = scores > threshold
        out = {k_: v[keep] for k_, v in out.items()}
    return out


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU, a [N,4], b [M,4] xyxy."""
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod((br - tl).clip(0), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)
