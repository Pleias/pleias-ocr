"""Unified Page-Level Router v2 (RouteV2 ONNX, pure NumPy, zero 256x256 thumbnail)."""
from __future__ import annotations

import math
import cv2
import numpy as np

from .runtime import OrtSession, sigmoid, softmax

LINE_HEIGHT = 32
PAD_Y = 0.2
PAD_X = 0.3
WIDTH_MULTIPLE = 8


def is_dark_box(gray: np.ndarray, box: list[float]) -> bool:
    H, W = gray.shape[:2]
    x0, y0, x1, y1 = (float(v) for v in box[:4])
    b = gray[max(0, int(y0)):min(H, int(y1) + 1), max(0, int(x0)):min(W, int(x1) + 1)]
    if not b.size:
        return False
    lo, med, hi = np.percentile(b, (2, 50, 98))
    return bool(hi - med > 2 * (med - lo) + 8)


def tighten_strip_box(gray: np.ndarray, box: list[float]) -> list[float]:
    """Trim ONLY solid pure-white (>= 252) outer padding bands on isolated single-line crops.
    Never crops inside natural paper/parchment margins or faint handwriting strokes."""
    H, W = gray.shape[:2]
    x0, y0, x1, y1 = (float(v) for v in box[:4])
    ix0, iy0 = max(0, int(math.floor(x0))), max(0, int(math.floor(y0)))
    ix1, iy1 = min(W, int(math.ceil(x1))), min(H, int(math.ceil(y1)))
    sub = gray[iy0:iy1, ix0:ix1]
    if sub.size < 64:
        return box
    row_nonwhite = (sub < 252).any(axis=1)
    col_nonwhite = (sub < 252).any(axis=0)
    if not row_nonwhite.any() or not col_nonwhite.any():
        return box
    ty0 = int(np.argmax(row_nonwhite))
    ty1 = int(len(row_nonwhite) - np.argmax(row_nonwhite[::-1]))
    tx0 = int(np.argmax(col_nonwhite))
    tx1 = int(len(col_nonwhite) - np.argmax(col_nonwhite[::-1]))
    th, tw = ty1 - ty0, tx1 - tx0
    if th < 8 or tw < 8:
        return box
    if th >= 0.85 * sub.shape[0] and tw >= 0.85 * sub.shape[1]:
        return box
    pad = max(2.0, 0.08 * th)
    return [
        max(0.0, ix0 + tx0 - pad),
        max(0.0, iy0 + ty0 - pad),
        min(float(W), ix0 + tx1 + pad),
        min(float(H), iy0 + ty1 + pad),
    ]


def crop_route_line(gray: np.ndarray, box: list[float], height: int = LINE_HEIGHT,
                    pad_y: float = PAD_Y, pad_x: float = PAD_X, max_width: int = 512,
                    window: int = 1, dark_line: bool = False) -> np.ndarray:
    pad_y = (window * (1.0 + 2.0 * pad_y) - 1.0) / 2.0
    height = height * window
    x0, y0, x1, y1 = (float(v) for v in box[:4])
    h = max(1.0, y1 - y0)
    X0, X1, Y0, Y1 = x0 - pad_x * h, x1 + pad_x * h, y0 - pad_y * h, y1 + pad_y * h
    H, W = gray.shape[:2]
    ix0, iy0, ix1, iy1 = int(math.floor(X0)), int(math.floor(Y0)), int(math.ceil(X1)), int(math.ceil(Y1))
    cw, ch = max(1, ix1 - ix0), max(1, iy1 - iy0)
    sx0, sy0, sx1, sy1 = max(0, ix0), max(0, iy0), min(W, ix1), min(H, iy1)
    dark = is_dark_box(gray, box) if dark_line else False
    crop = np.full((ch, cw), 0 if dark else 255, np.uint8)
    if sx1 > sx0 and sy1 > sy0:
        crop[sy0 - iy0:sy1 - iy0, sx0 - ix0:sx1 - ix0] = gray[sy0:sy1, sx0:sx1]
    out_w = max(WIDTH_MULTIPLE, min(max_width, round(cw * height / ch)))
    resized = cv2.resize(crop, (out_w, height), interpolation=cv2.INTER_AREA if ch > height else cv2.INTER_LINEAR)
    ink = resized.astype(np.float32) / 255.0
    return ink if dark else 1.0 - ink


def pad_route_batch(crops: list[np.ndarray], multiple: int = WIDTH_MULTIPLE) -> tuple[np.ndarray, np.ndarray]:
    H = crops[0].shape[0]
    Wm = max(32, int(math.ceil(max(x.shape[1] for x in crops) / multiple) * multiple))
    out = np.zeros((len(crops), 1, H, Wm), np.float32)
    widths = np.zeros(len(crops), np.int64)
    for i, x in enumerate(crops):
        out[i, 0, :, :x.shape[1]] = x
        widths[i] = x.shape[1]
    return out, widths


class UnifiedRouterV2:
    """Unified page-level Transformer router (route_v2): aspect-safe line Enc + 2-layer page TF, zero thumbnail."""

    def __init__(self, enc: OrtSession, page_head: OrtSession, window: int = 1, max_w: int = 512, dark_line: bool = False):
        self.enc = enc
        self.page_head = page_head
        self.window = window
        self.max_w = max_w
        self.dark_line = dark_line

    def _run_enc(self, n: int, batches) -> np.ndarray:
        e = [None] * n
        for idx, xf, wdi in batches:
            z = self.enc(xf, wdi)[0]
            for j, i in enumerate(idx):
                e[i] = z[j]
        return np.stack(e, axis=0).astype(np.float32, copy=False)

    def _prep_v2(self, gray: np.ndarray, boxes: list[list[float]], strip_mode: bool = False):
        H, W = gray.shape[:2]
        eff_boxes = [tighten_strip_box(gray, b) for b in boxes] if (strip_mode and len(boxes) == 1) else boxes
        keep, crops, geo = [], [], []
        hs = sorted(max(1.0, b[3] - b[1]) for b in eff_boxes)
        mh = hs[len(hs) // 2] if hs else 1.0
        for i, b in enumerate(eff_boxes):
            if b[2] <= b[0] + 1 or b[3] <= b[1] + 1:
                continue
            c = crop_route_line(gray, b, max_width=self.max_w, window=self.window, dark_line=self.dark_line)
            if c is None or c.shape[1] < 2:
                continue
            keep.append(i)
            crops.append(c)
            ink_m = float(c.mean())
            con = float(np.percentile(c, 95) - np.percentile(c, 5))
            geo.append([b[0] / W, b[1] / H, b[2] / W, b[3] / H,
                        min(4.0, (b[3] - b[1]) / mh), (b[2] - b[0]) / W, ink_m, con])
        if not crops:
            return keep, geo, []
        order = sorted(range(len(crops)), key=lambda i: crops[i].shape[1])
        batches = []
        for k in range(0, len(order), 384):
            idx = order[k:k + 384]
            xf, wdi = pad_route_batch([crops[i] for i in idx])
            batches.append((idx, xf, wdi))
        return keep, geo, batches

    def route(self, gray: np.ndarray, boxes: list[list[float]], strip_mode: bool = False):
        """Returns (p_script4 [N,4], p_math [N], p_hand [N], doc_hm [2], non_text_mask [N])."""
        n = len(boxes)
        ps = np.zeros((n, 5), np.float32); ps[:, 0] = 1.0
        pi = np.zeros(n, np.float32)
        pm = np.zeros(n, np.float32)
        keep, geo, batches = self._prep_v2(gray, boxes, strip_mode=strip_mode)
        if not keep:
            return ps[:, :4], pm, pi, np.zeros(2, np.float32), np.zeros(n, dtype=bool)
        emb = self._run_enc(len(keep), batches)
        geo_arr = np.array(geo, np.float32)
        lg_s, lg_i, lg_m, lg_hw = self.page_head(emb, geo_arr)
        ps[keep] = softmax(lg_s)
        pi[keep] = sigmoid(lg_i).reshape(-1)
        pm[keep] = sigmoid(lg_m).reshape(-1)
        hw_pg = float(sigmoid(lg_hw).reshape(-1)[0])
        nt_mask = ps.argmax(axis=-1) == 4
        doc_m = float((pm[~nt_mask] >= 0.5).sum() >= 2) if (~nt_mask).any() else 0.0
        return ps[:, :4], pm, pi, np.array([hw_pg, doc_m], np.float32), nt_mask
