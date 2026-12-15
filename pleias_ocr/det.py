"""Orientation (orient2) and text-line / region detection (DetFast ONNX, pure NumPy)."""
from __future__ import annotations

import math
import cv2
import numpy as np

from .runtime import OrtSession, sigmoid, softmax

STRIDE = 2
REG_CLASSES = [
    "checkbox_on", "checkbox_off", "image", "signature", "stamp",
    "table", "barcode", "qr_code", "separator", "equation",
]


def normalize_dark_microfilm(img: np.ndarray) -> np.ndarray:
    """Gentle global p95 lift ONLY for dark microfilm/dim scans (no-op on white scans & dark-mode strips)."""
    p50, p95 = np.percentile(img, (50, 95))
    if 40.0 <= p95 < 200.0 and 25.0 <= p50 < 150.0:
        return np.clip(img.astype(np.float32) * (242.0 / p95), 0.0, 255.0).astype(np.uint8)
    return img


def detect_vertical_rules(gray: np.ndarray, min_len_frac: float = 0.08) -> np.ndarray:
    """Detect thin continuous vertical column rules (returns uint8 0/1 mask at image resolution)."""
    h, w = gray.shape[:2]
    b = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    vl = max(60, int(h * min_len_frac))
    vr = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, vl)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(vr, connectivity=8)
    clean = np.zeros_like(vr)
    for i in range(1, n):
        x, y, cw, ch, _ = st[i]
        if cw <= 12 and ch >= vl and x > 15 and x + cw < w - 15:
            clean[y:y + ch, x:x + cw] = (lab[y:y + ch, x:x + cw] == i).astype(np.uint8)
    return clean


def letterbox(img: np.ndarray, H: int, W: int) -> tuple[np.ndarray, float, int, int]:
    h, w = img.shape[:2]
    s = min(H / h, W / w)
    nh, nw = max(1, int(h * s)), max(1, int(w * s))
    can = np.zeros((H, W), np.float32)
    can[:nh, :nw] = 1.0 - cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return can, s, 0, 0


def decode_boxes(core_logit: np.ndarray, dist: np.ndarray, thr: float = 0.5, min_area: int = 3) -> list[list[float]]:
    m = (sigmoid(core_logit) > thr).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < min_area:
            continue
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
        ys, xs = ys + y, xs + x
        top = float(np.mean(ys + 0.5 - dist[0, ys, xs]))
        bot = float(np.mean(ys + 0.5 + dist[1, ys, xs]))
        lh = max(1.0, bot - top)
        out.append([(x - 0.15 * lh) * STRIDE, top * STRIDE, (x + w + 0.15 * lh) * STRIDE, bot * STRIDE])
    return out


def decode_quads(core_logit: np.ndarray, dist: np.ndarray, thr: float = 0.5, min_area: int = 3):
    m = (sigmoid(core_logit) > thr).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < min_area:
            continue
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
        ys, xs = ys + y + 0.5, xs + x + 0.5
        if h >= 6 and h >= 3 * w:
            top = float(np.mean(ys - dist[0, ys.astype(int), xs.astype(int)]))
            bot = float(np.mean(ys + dist[1, ys.astype(int), xs.astype(int)]))
            if bot - top >= 2.5 * w / 0.4:
                xc, th_ = x + w / 2, w / 0.4
                q = [[(xc - th_ / 2) * STRIDE, top * STRIDE], [(xc + th_ / 2) * STRIDE, top * STRIDE],
                     [(xc + th_ / 2) * STRIDE, bot * STRIDE], [(xc - th_ / 2) * STRIDE, bot * STRIDE]]
                out.append(([q[0][0], q[0][1], q[2][0], q[2][1]], q))
                continue
        k = float(np.polyfit(xs, ys, 1)[0]) if w >= 4 and np.ptp(xs) > 0 else 0.0
        k = max(-0.6, min(0.6, k))
        c0 = float(np.mean(ys - k * xs))
        top = float(np.mean(ys - dist[0, ys.astype(int), xs.astype(int)] - k * xs)) - c0
        bot = float(np.mean(ys + dist[1, ys.astype(int), xs.astype(int)] - k * xs)) - c0
        lh = max(1.0, (bot - top) / math.sqrt(1.0 + k * k))
        xa, xb = x - 0.15 * lh, x + w + 0.15 * lh
        q = [[xa * STRIDE, (c0 + k * xa + top) * STRIDE], [xb * STRIDE, (c0 + k * xb + top) * STRIDE],
             [xb * STRIDE, (c0 + k * xb + bot) * STRIDE], [xa * STRIDE, (c0 + k * xa + bot) * STRIDE]]
        qa = np.array(q)
        out.append(([float(qa[:, 0].min()), float(qa[:, 1].min()), float(qa[:, 0].max()), float(qa[:, 1].max())], q))
    return out


def decode_regions(reg_logits: np.ndarray, thr: float = 0.5, min_area: int = 4, close: dict | None = None):
    pr = sigmoid(reg_logits)
    out = []
    for k in range(pr.shape[0]):
        m = (pr[k] > thr).astype(np.uint8)
        if close and REG_CLASSES[k] in close:
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, close[REG_CLASSES[k]]))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < min_area:
                continue
            ex, ey = w / 0.8 * 0.1, h / 0.8 * 0.1
            out.append((REG_CLASSES[k], [(x - ex) * STRIDE, (y - ey) * STRIDE,
                                         (x + w + ex) * STRIDE, (y + h + ey) * STRIDE], float(pr[k][lab == i].mean())))
    return out


def orient_page(page_sess: OrtSession, img: np.ndarray, size: int = 512) -> tuple[int, float]:
    h, w = img.shape[:2]
    sc = size / max(h, w)
    t = cv2.resize(img, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
    c = np.full((size, size), 255, np.uint8)
    c[:t.shape[0], :t.shape[1]] = t
    x = (1.0 - c.astype(np.float32) / 255.0)[None, None]
    pr = softmax(page_sess(x)[0][0])
    return int(pr.argmax()), float(pr.max())


def _crop_box_32(img: np.ndarray, box: list[float], max_w: int = 4096) -> np.ndarray | None:
    x0, y0, x1, y1 = box
    h, w = y1 - y0, x1 - x0
    if h < 3 or w < 3:
        return None
    pad = 0.18
    q = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    q += np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32) * pad * 0.5 * h
    h2, w2 = h * (1.0 + pad), w + pad * h
    W = int(round(w2 * 32 / h2))
    if W < 4 or W > max_w:
        return None
    M = cv2.getPerspectiveTransform(q, np.array([[0, 0], [W, 0], [W, 32], [0, 32]], np.float32))
    return cv2.warpPerspective(img, M, (W, 32), flags=cv2.INTER_AREA if h2 > 32 else cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def line_flip_vote(line_sess: OrtSession, det_sess: OrtSession, img: np.ndarray,
                   canvas_hw: tuple[int, int], n: int = 30, det_landscape: bool = True,
                   adaptive: bool = True, adaptive_max: int = 2048):
    """Run landscape-aware line detection + 180-degree line-level flip vote (with zoomed tiny-print fallback)."""
    Hh, Ww = img.shape[:2]
    H0, W0 = canvas_hw
    if det_landscape and (Ww > Hh * 1.15) and (H0 > W0):
        H0, W0 = W0, H0
    can, s, ox, oy = letterbox(img, H0, W0)
    o = det_sess(can[None, None])
    # Cache pass-1 (with regions) so detect_page never duplicates pass-1
    cached = (can, s, ox, oy, o)

    # On tiny-print broadsheets (mh < 8px on pass 1), zoom before voting so orient2_line sees readable glyphs
    can_v, s_v, ox_v, oy_v, o_v = can, s, ox, oy, o
    if adaptive:
        pm = sigmoid(o[0][0, 0]) > 0.5
        if pm.sum() > 50:
            mh = float(np.median(((o[1][0, 0] + o[1][0, 1]) * 2.0)[pm]))
            if mh < 8.0:
                amax = max(adaptive_max, 2560)
                k = min(amax / max(Hh, Ww), 20.0 / max(mh, 1.0) * s) / s
                if k > 1.15:
                    nh = int(math.ceil(Hh * s * k / 32) * 32)
                    nw = int(math.ceil(Ww * s * k / 32) * 32)
                    can_v, s_v, ox_v, oy_v = letterbox(img, nh, nw)
                    o_v = det_sess(can_v[None, None])

    bs = decode_boxes(o_v[0][0, 0], o_v[1][0], 0.5)
    bs = [[(b[0] - ox_v) / s_v, (b[1] - oy_v) / s_v, (b[2] - ox_v) / s_v, (b[3] - oy_v) / s_v] for b in bs]
    bs = sorted([b for b in bs if b[2] - b[0] > 3 * (b[3] - b[1]) and b[3] - b[1] >= 6],
                key=lambda b: -(b[2] - b[0]))[:n]
    cs = []
    for b in bs:
        c = _crop_box_32(img, b)
        if c is None or c.shape[1] < 12:
            continue
        lo, hi = np.percentile(c, (5, 95))
        if hi - lo >= 15 and hi < 220:
            c = np.clip((c.astype(np.float32) - lo) * (245.0 / max(hi - lo, 1.0)), 0.0, 255.0).astype(np.uint8)
        if c.shape[1] > 384:
            x0 = (c.shape[1] - 384) // 2
            c = c[:, x0:x0 + 384]
        cs.append(c)
    if not cs:
        return 0, 0.0, 0.0, cached
    W_ = max(16, -(-max(c.shape[1] for c in cs) // 16) * 16)
    x = np.zeros((len(cs), 1, 32, W_), np.float32)
    for i, c in enumerate(cs):
        x[i, 0, :, :c.shape[1]] = 1.0 - c.astype(np.float32) / 255.0
    lg = line_sess(x, np.array([c.shape[1] for c in cs], np.int64))[0]
    p = sigmoid(lg)
    return len(cs), float(p.mean()), float((p > 0.5).mean()), cached


def detect_page(det_sess: OrtSession, img: np.ndarray, cfg: dict, det_cache=None):
    """Run DetFast ONNX with optional landscape canvas swap, adaptive 2nd-pass zoom, and dense column-rule cut."""
    Hh, Ww = img.shape[:2]
    H0, W0 = int(cfg["det_canvas"][0]), int(cfg["det_canvas"][1])
    is_land = bool(cfg.get("det_landscape", True)) and (Ww > Hh * 1.15) and (H0 > W0)
    if is_land:
        H0, W0 = W0, H0

    if det_cache is not None and det_cache[0].shape == (H0, W0):
        can, s, ox, oy, o = det_cache
    else:
        can, s, ox, oy = letterbox(img, H0, W0)
        o = det_sess(can[None, None])
    c_, d_ = o[0], o[1]
    o_reg = o[2] if len(o) > 2 else None

    # Decode regions from pass 1
    regs = []
    if o_reg is not None:
        rc_allow = set(cfg.get("region_classes") or [])
        rclose = int(cfg.get("reg_close", 15))
        close_map = {c: (rclose, rclose) for c in ("signature", "stamp")} if rclose else None
        for cls_, rb, sc in decode_regions(o_reg[0], float(cfg.get("reg_thr", 0.5)), close=close_map):
            if rc_allow and cls_ not in rc_allow:
                continue
            rb = [(rb[0] - ox) / s, (rb[1] - oy) / s, (rb[2] - ox) / s, (rb[3] - oy) / s]
            regs.append({"cls": cls_, "bbox": [max(0.0, rb[0]), max(0.0, rb[1]), min(float(Ww), rb[2]), min(float(Hh), rb[3])], "score": sc})

    # Adaptive 2nd-pass zoom for tiny print / dense broadsheets
    det_thr = float(cfg.get("det_thr", 0.5))
    dense_zoomed = False
    if cfg.get("adaptive", True):
        if cfg.get("adaptive_core", True):
            pm = sigmoid(c_[0, 0]) > det_thr
            hh = (d_[0, 0] + d_[0, 1]) * 2.0
            b0 = [[0, 0, 0, float(np.median(hh[pm]))]] * 8 if pm.sum() > 50 else []
        else:
            b0 = decode_boxes(c_[0, 0], d_[0], det_thr)
        min_b0 = 4 if max(Hh, Ww) >= 2400 else 8
        if len(b0) >= min_b0:
            mh = float(np.median([b[3] - b[1] for b in b0]))
            is_ultra_dense = mh < float(cfg.get("adaptive_dense_trig", 9.0))
            amax = max(int(cfg.get("adaptive_max", 2048)), 2560) if (max(Hh, Ww) >= 2400 or is_ultra_dense) else int(cfg.get("adaptive_max", 2048))
            atrig = float(cfg.get("adaptive_trig", 12.0))
            amh = float(cfg.get("adaptive_mh_dense", 22.0)) if is_ultra_dense else float(cfg.get("adaptive_mh", 18.0))
            k = min(amax / max(Hh, Ww), amh / max(mh, 1.0) * s) / s
            if (k > 1.15) and (atrig <= 0.0 or mh < atrig):
                nh = int(math.ceil(Hh * s * k / 32) * 32)
                nw = int(math.ceil(Ww * s * k / 32) * 32)
                can, s, ox, oy = letterbox(img, nh, nw)
                o2 = det_sess(can[None, None])
                c_, d_ = o2[0], o2[1]
                dense_zoomed = is_ultra_dense
                if is_ultra_dense:
                    det_thr = float(cfg.get("det_dense_thr", 0.60))

    c_log = c_[0, 0]
    # On ultra-dense multi-column broadsheets, prevent horizontal bridging across thin vertical column rules
    if dense_zoomed and bool(cfg.get("det_col_rule_cut", True)):
        vr = detect_vertical_rules(img)
        if int(vr.sum()) > 0:
            c_log = c_log.copy()
            fH, fW = c_log.shape
            vr_c = np.zeros((can.shape[0], can.shape[1]), np.uint8)
            nh_i, nw_i = max(1, int(Hh * s)), max(1, int(Ww * s))
            vr_c[:nh_i, :nw_i] = (cv2.resize(vr * 255, (nw_i, nh_i), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
            vr_s2 = vr_c.reshape(fH, 2, fW, 2).max(axis=(1, 3))
            vr_s2 = cv2.dilate(vr_s2, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)))
            c_log[vr_s2 > 0] = -10.0

    # Decode boxes / slanted quads
    qmap = {}
    if cfg.get("slant", True):
        for b, q in decode_quads(c_log, d_[0], det_thr):
            b = [max(0.0, (b[0] - ox) / s), max(0.0, (b[1] - oy) / s),
                 min(float(Ww), (b[2] - ox) / s), min(float(Hh), (b[3] - oy) / s)]
            qmap[tuple(np.round(b, 1))] = [[(px - ox) / s, (py - oy) / s] for px, py in q]
        boxes = [list(k) for k in qmap]
    else:
        boxes = [[max(0.0, (b[0] - ox) / s), max(0.0, (b[1] - oy) / s),
                  min(float(Ww), (b[2] - ox) / s), min(float(Hh), (b[3] - oy) / s)]
                 for b in decode_boxes(c_log, d_[0], det_thr)]
    return boxes, qmap, regs


def unrotate(obj, k: int) -> None:
    """Map upright 0..1000 coordinates (rotated k CCW quarter turns) back to input image in place."""
    if not k:
        return
    f = {1: lambda X, Y: (1000 - Y, X), 2: lambda X, Y: (1000 - X, 1000 - Y), 3: lambda X, Y: (Y, 1000 - X)}[k]
    if isinstance(obj, dict):
        for key, v in obj.items():
            if key in ("bbox", "value_bbox", "box_bbox") and isinstance(v, list) and len(v) == 4 and all(isinstance(t, (int, float)) for t in v):
                (a0, b0), (a1, b1) = f(v[0], v[1]), f(v[2], v[3])
                obj[key] = [min(a0, a1), min(b0, b1), max(a0, a1), max(b0, b1)]
            elif key == "quad" and isinstance(v, list) and v and isinstance(v[0], (list, tuple)):
                obj[key] = [list(f(*pt)) for pt in v]
            elif key != "page":
                unrotate(v, k)
    elif isinstance(obj, list):
        for v in obj:
            unrotate(v, k)
