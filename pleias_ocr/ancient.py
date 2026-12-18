"""Pure-CPU ONNX Voynich & Historical Scripts inference for Pleias-OCR-Extended (zero PyTorch).

Combines `onnx/det.onnx` (DetFast 0.23M slanted line detector) with `onnx/rec_ancient.onnx`
(5.07M, 22 historical scripts + IPA + Voynich EVA, 3.34 ms/line on 4 CPU threads).

Usage:
    from infer_ancient_onnx import PleiasAncientOCR
    ocr = PleiasAncientOCR(onnx_dir, threads=4)
    res = ocr.predict_file("samples/voynich_01_herbal.jpg")
    print(res["text"])
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

STRIDE = 2


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def _letterbox(img: np.ndarray, H: int, W: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    s = min(H / h, W / w)
    nh, nw = max(1, int(h * s)), max(1, int(w * s))
    can = np.zeros((H, W), np.float32)
    can[:nh, :nw] = 1.0 - cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return can, s


def _decode_quads(core_logit: np.ndarray, dist: np.ndarray, thr: float = 0.5, min_area: int = 3):
    m = (_sigmoid(core_logit) > thr).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < min_area:
            continue
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
        ys, xs = ys + y + 0.5, xs + x + 0.5
        k = float(np.polyfit(xs, ys, 1)[0]) if w >= 4 and np.ptp(xs) > 0 else 0.0
        k = max(-0.6, min(0.6, k))
        c0 = float(np.mean(ys - k * xs))
        top = float(np.mean(ys - dist[0, ys.astype(int), xs.astype(int)] - k * xs)) - c0
        bot = float(np.mean(ys + dist[1, ys.astype(int), xs.astype(int)] - k * xs)) - c0
        lh = max(1.0, (bot - top) / math.sqrt(1.0 + k * k))
        xa, xb = x - 0.15 * lh, x + w + 0.15 * lh
        q = [
            [xa * STRIDE, (c0 + k * xa + top) * STRIDE],
            [xb * STRIDE, (c0 + k * xb + top) * STRIDE],
            [xb * STRIDE, (c0 + k * xb + bot) * STRIDE],
            [xa * STRIDE, (c0 + k * xa + bot) * STRIDE],
        ]
        qa = np.array(q)
        box = [float(qa[:, 0].min()), float(qa[:, 1].min()), float(qa[:, 0].max()), float(qa[:, 1].max())]
        out.append((box, q))
    return out


def _crop_quad(img: np.ndarray, quad: list[list[float]], H: int = 64, max_w: int = 4096) -> np.ndarray | None:
    pad = 0.18
    q = np.array(quad, np.float32)
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2.0
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2.0
    if h < 3 or w < 3:
        return None
    up = (q[0] - q[3]) / max(h, 1e-3)
    side = (q[1] - q[0]) / max(w, 1e-3)
    q = q + np.array([up - side * 0.5, up + side * 0.5, -up + side * 0.5, -up - side * 0.5], np.float32) * pad * h
    h2, w2 = h * (1.0 + 2.0 * pad), w + pad * h
    W = int(round(w2 * H / h2))
    if W < 4 or W > max_w:
        return None
    M = cv2.getPerspectiveTransform(q, np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32))
    return cv2.warpPerspective(
        img, M, (W, H),
        flags=cv2.INTER_AREA if h2 > H else cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _p95_normalize(crop: np.ndarray, lo: float = 60.0, hi: float = 238.0, target: float = 245.0) -> np.ndarray:
    """Normalize aged parchment / vellum background (p95 in [60, 238] -> scaled to 245)."""
    p95 = float(np.percentile(crop, 95))
    if lo <= p95 <= hi and p95 > 1.0:
        crop = np.clip(crop.astype(np.float32) * (target / p95), 0.0, 255.0).astype(np.uint8)
    return crop


class PleiasAncientOCR:
    """Pure-CPU ONNX reader for Voynich (EVA) + 21 historical scripts + IPA."""

    def __init__(self, onnx_dir: str | Path, threads: int = 4):
        onnx_dir = Path(onnx_dir)
        if (onnx_dir / "onnx").is_dir():
            onnx_dir = onnx_dir / "onnx"
        self.onnx_dir = onnx_dir
        self.cfg = json.loads((onnx_dir / "rec_ancient_config.json").read_text())
        vocabs = json.loads((onnx_dir / "vocabs.json").read_text())
        self.itos: list[str] = vocabs["ancient"]
        self.H = int(self.cfg.get("H", 64))
        self.p95_lo, self.p95_hi = self.cfg.get("p95_norm_range", [60.0, 238.0])
        self.p95_target = float(self.cfg.get("p95_target", 245.0))

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.det = ort.InferenceSession(str(onnx_dir / "det.onnx"), so, providers=["CPUExecutionProvider"])
        self.rec = ort.InferenceSession(str(onnx_dir / "rec_ancient.onnx"), so, providers=["CPUExecutionProvider"])
        self.det_in = self.det.get_inputs()[0].name

    def detect_lines(self, gray: np.ndarray, thr: float = 0.5, min_area: int = 12, skip_figures: bool = True) -> list[dict]:
        h, w = gray.shape[:2]
        cH, cW = (768, 1024) if w > 1.15 * h else (1024, 768)
        can, s = _letterbox(gray, cH, cW)
        outs = self.det.run(None, {self.det_in: can[None, None]})
        core, dist = outs[0][0, 0], outs[1][0]
        img_mask = (_sigmoid(outs[2][0, 2]) > 0.5) if (skip_figures and len(outs) > 2) else None
        raw = _decode_quads(core, dist, thr=thr, min_area=min_area)
        lines = []
        for box, quad in raw:
            if img_mask is not None:
                cx = int(np.clip(((box[0] + box[2]) * 0.5) / STRIDE, 0, img_mask.shape[1] - 1))
                cy = int(np.clip(((box[1] + box[3]) * 0.5) / STRIDE, 0, img_mask.shape[0] - 1))
                if img_mask[cy, cx]:
                    continue
            b = [v / s for v in box]
            q = [[p[0] / s, p[1] / s] for p in quad]
            lines.append({"box": b, "quad": q})
        # Simple top-to-bottom, left-to-right reading order
        lines.sort(key=lambda d: (round((d["box"][1] + d["box"][3]) * 0.5 / 20.0), d["box"][0]))
        return lines

    def recognize_crops(self, crops: list[np.ndarray], batch_size: int = 16) -> list[tuple[str, float]]:
        results: list[tuple[str, float]] = []
        for i in range(0, len(crops), batch_size):
            chunk = crops[i:i + batch_size]
            prepped = []
            for c in chunk:
                c = _p95_normalize(c, self.p95_lo, self.p95_hi, self.p95_target)
                if c.shape[0] != self.H:
                    nw = max(4, int(round(c.shape[1] * self.H / c.shape[0])))
                    c = cv2.resize(c, (nw, self.H), interpolation=cv2.INTER_AREA if c.shape[0] > self.H else cv2.INTER_LINEAR)
                prepped.append(1.0 - c.astype(np.float32) / 255.0)
            mw = max(8, ((max(c.shape[1] for c in prepped) + 15) // 16) * 16)
            x = np.zeros((len(prepped), 1, self.H, mw), dtype=np.float32)
            ws = np.array([c.shape[1] for c in prepped], dtype=np.int64)
            for j, c in enumerate(prepped):
                x[j, 0, :, :c.shape[1]] = c
            ids, pr, ln, _, _, _ = self.rec.run(None, {"x": x, "w": ws})
            for j in range(len(prepped)):
                t = int(ln[j])
                seq = ids[j, :t].tolist()
                conf = float(pr[j, :t].mean()) if t > 0 else 0.0
                chars, prev = [], 0
                for idx in seq:
                    if idx != prev and idx > 0:
                        chars.append(self.itos[idx])
                    prev = idx
                results.append(("".join(chars).strip(), round(conf, 4)))
        return results

    def predict_pil(self, im: Image.Image, single_line: bool = False, det_thr: float = 0.5) -> dict:
        t0 = time.perf_counter()
        gray = np.asarray(im.convert("L"), dtype=np.uint8)
        h, w = gray.shape
        if single_line or (h <= 220 and w / max(h, 1) >= 1.8):
            lines = [{"box": [0.0, 0.0, float(w), float(h)], "quad": [[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]]}]
            crops = [gray]
        else:
            raw_lines = self.detect_lines(gray, thr=det_thr)
            lines, crops = [], []
            for ln in raw_lines:
                c = _crop_quad(gray, ln["quad"], H=self.H)
                if c is not None:
                    lines.append(ln)
                    crops.append(c)
        preds = self.recognize_crops(crops) if crops else []
        out_lines = []
        for ln, (txt, conf) in zip(lines, preds):
            out_lines.append({"box": ln["box"], "quad": ln["quad"], "text": txt, "conf": conf})
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "text": "\n".join(x["text"] for x in out_lines if x["text"]),
            "lines": out_lines,
            "n_lines": len(out_lines),
            "latency_ms": round(dt_ms, 1),
        }

    @classmethod
    def from_pretrained(cls, repo_or_path: str | Path = "PleIAs/Pleias-OCR-Extended", *,
                        threads: int = 4, revision: str | None = None) -> "PleiasAncientOCR":
        p = Path(repo_or_path)
        if p.exists():
            return cls(p, threads=threads)
        from huggingface_hub import snapshot_download
        snap = Path(snapshot_download(
            str(repo_or_path),
            allow_patterns=["config.json", "onnx/det.onnx", "onnx/rec_ancient.onnx", "onnx/rec_ancient_config.json", "onnx/vocabs.json"],
            revision=revision,
        ))
        return cls(snap / "onnx", threads=threads)

    def predict_file(self, path: str | Path, single_line: bool = False, det_thr: float = 0.5) -> dict:
        return self.predict_pil(Image.open(path), single_line=single_line, det_thr=det_thr)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Pleias-OCR-Extended pure-CPU ONNX Voynich & Ancient Scripts OCR")
    ap.add_argument("image", help="Path to manuscript page or single line image")
    ap.add_argument("--onnx-dir", required=True, help="Path to onnx/ folder")
    ap.add_argument("--single-line", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    ocr = PleiasAncientOCR(args.onnx_dir, threads=args.threads)
    res = ocr.predict_file(args.image, single_line=args.single_line)
    print(f"Done in {res['latency_ms']:.1f} ms | {res['n_lines']} lines")
    print("=" * 60)
    print(res["text"])
