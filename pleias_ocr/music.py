"""Pure-CPU ONNX Sheet Music OMR inference for Pleias-OCR-Extended (6.12M, zero PyTorch).

Runs `onnx_music/{omr_det_trunk.onnx, omr_det_rel.onnx, omr_evidence.onnx}` with ONNX Runtime,
followed by the pure-NumPy staff/system front-end, rhythm/measure Viterbi writer (`omr_runtime/`),
and clean-room Apache-2.0 MusicXML -> ABC 2.1 serializer (`musicxml2abc.py`).

Usage:
    from infer_music_onnx import PleiasMusicOMR
    omr = PleiasMusicOMR(repo_dir, threads=4)
    res = omr.predict_file("samples/music_01_bravura.png")
    print(res["abc"])
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from .musicxml2abc import musicxml_to_abc
from .omr_runtime import features as omr_features
from .omr_runtime import front as omr_front
from .omr_runtime import write as omr_write
from .omr_runtime.vocab import (
    ALTERS,
    CLASSES,
    CLEFS,
    GRACE,
    KEYS,
    POS_MAX,
    TIMES,
    TUPLETS,
)

STRIDE = 4
K_INFER = 3500
MAX_TOK = 1024

ATTR_VOCAB = {
    "staff_position": ["<na>"] + [str(p) for p in range(-24, 25)],
    "stem_dir": ["<na>", "down", "up", "both"],
    "dots": ["<na>", "1", "2", "3", "4"],
    "grace": ["<na>", "acc", "unacc"],
    "voice_slot": ["<na>", "1", "2", "3", "4", "5", "6", "7", "8"],
}
ATTRS = tuple(ATTR_VOCAB)
ATTR_SIZES = {a: len(v) for a, v in ATTR_VOCAB.items()}
ATTR_OFFSETS: dict[str, int] = {}
_off = 0
for _a in ATTRS:
    ATTR_OFFSETS[_a] = _off
    _off += ATTR_SIZES[_a]

ATTR_CLASS_PREFIXES = {
    "note", "rest", "accidental", "clef", "key", "meterSig",
    "dynamic", "articulation", "ornament", "fermata", "arpeggio",
    "beam", "slur", "tie", "tuplet", "tupletNum", "tupletBracket",
    "barline", "ottava", "pedal", "trill", "breath", "caesura",
    "glissando", "fingering", "lyric", "chord", "tempo", "dir",
}

TOKEN_KEYS = (
    "fam", "cls_ids", "cls_p", "p", "geo", "staffpos", "nstaves",
    "sys", "col", "pos_v", "pos_p", "dots_p", "voice_p", "grace_p", "stem_p",
)


@dataclass
class Reading:
    layout: omr_front.Layout
    tok: dict
    attn: dict = field(default_factory=dict)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def _peaks_1ch(hm: np.ndarray, K: int, thresh: float) -> tuple[np.ndarray, np.ndarray]:
    """hm: [H, W] sigmoid map -> top-K 3x3 local maxima over thresh (pure NumPy)."""
    H, W = hm.shape
    padded = np.pad(hm, 1, mode="constant", constant_values=-1.0)
    max3 = np.maximum.reduce([
        padded[dy:dy + H, dx:dx + W]
        for dy in range(3)
        for dx in range(3)
    ])
    peaks = np.where(hm == max3, hm, 0.0).reshape(-1)
    idx = np.flatnonzero(peaks > thresh)
    if idx.size == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.int64)
    if idx.size > K:
        part = np.argpartition(-peaks[idx], K)[:K]
        idx = idx[part]
    order = np.argsort(-peaks[idx])
    idx = idx[order].astype(np.int64)
    return peaks[idx].astype(np.float32), idx


def _batched_nms(boxes: np.ndarray, scores: np.ndarray, cls: np.ndarray, iou_thr: float) -> np.ndarray:
    """Pure-NumPy class-wise NMS matching torchvision.ops.batched_nms."""
    if len(boxes) == 0:
        return np.zeros(0, np.int64)
    max_coord = float(np.max(boxes)) + 1.0
    offsets = cls.astype(np.float32) * max_coord
    b = boxes + offsets[:, None]
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(-scores)
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-6)
        order = rest[iou <= iou_thr]
    return np.array(keep, dtype=np.int64)


def _bilinear_sample_fpn(f: np.ndarray, boxes: list[list[float]], H: int, W: int) -> np.ndarray:
    """Pure-NumPy bilinear sample of f [1, C, Hs, Ws] at box centers matching F.grid_sample(align_corners=False)."""
    C, Hs, Ws = f.shape[1], f.shape[2], f.shape[3]
    if not boxes:
        return np.zeros((0, C), np.float16)
    b = np.asarray(boxes, dtype=np.float32)
    cx = (b[:, 0] + b[:, 2]) * 0.5
    cy = (b[:, 1] + b[:, 3]) * 0.5
    # align_corners=False mapping: ix = (cx / W) * Ws - 0.5
    ix = (cx / W) * Ws - 0.5
    iy = (cy / H) * Hs - 0.5
    x0 = np.floor(ix).astype(np.int64)
    y0 = np.floor(iy).astype(np.int64)
    x1 = x0 + 1
    y1 = y0 + 1
    wx = (ix - x0).astype(np.float32)
    wy = (iy - y0).astype(np.float32)

    f0 = f[0]  # [C, Hs, Ws]
    def _gather(yy, xx):
        valid = (yy >= 0) & (yy < Hs) & (xx >= 0) & (xx < Ws)
        yc = np.clip(yy, 0, Hs - 1)
        xc = np.clip(xx, 0, Ws - 1)
        v = f0[:, yc, xc]  # [C, N]
        return v * valid[None, :].astype(np.float32)

    out = (
        _gather(y0, x0) * ((1.0 - wx) * (1.0 - wy))[None, :]
        + _gather(y0, x1) * (wx * (1.0 - wy))[None, :]
        + _gather(y1, x0) * ((1.0 - wx) * wy)[None, :]
        + _gather(y1, x1) * (wx * wy)[None, :]
    )
    return out.T.astype(np.float16)


def _estimate_sp_rle(im: Image.Image) -> float:
    """Fast vertical white-gap run-length staff-space estimator (<1 ms CPU)."""
    gray = np.asarray(im.convert("L"), dtype=np.uint8)
    h, w = gray.shape
    if h < 16 or w < 16:
        return 0.0
    thr = min(200, int(np.percentile(gray, 25)) + 30)
    ink = (gray < thr).astype(np.uint8)
    step = max(1, w // 256)
    w_runs = np.zeros(64, np.int64)
    b_runs = np.zeros(16, np.int64)
    for x in range(0, w, step):
        col = ink[:, x]
        dif = np.diff(np.concatenate(([0], col, [0])))
        starts = np.nonzero(dif == 1)[0]
        ends = np.nonzero(dif == -1)[0]
        blens = ends - starts
        for bl in blens:
            if 1 <= bl < 16:
                b_runs[bl] += 1
        if len(starts) >= 2:
            gaps = starts[1:] - ends[:-1]
            thin = (blens[:-1] <= 5) & (blens[1:] <= 5)
            for gap in gaps[thin]:
                if 3 <= gap < 64:
                    w_runs[gap] += 1
    if w_runs[3:].sum() < 10:
        return 0.0
    w_mode = int(np.argmax(w_runs[3:]) + 3)
    lo, hi = max(3, w_mode - 1), min(63, w_mode + 2)
    idx = np.arange(lo, hi)
    w_est = float(np.sum(idx * w_runs[lo:hi]) / max(1, np.sum(w_runs[lo:hi])))
    b_mode = int(np.argmax(b_runs[1:6]) + 1) if b_runs[1:6].sum() else 1
    return w_est + b_mode


def _measure_space(dets: list[dict]) -> float:
    hs = [d["bbox"][3] for d in dets if d["cls"] == "measure" and d["conf"] >= 0.35 and d["bbox"][3] > 8]
    return float(np.median(hs) / 4.0) if hs else 0.0


def _imgsz_for(sp: float, long_side: int, target: float = 10.6) -> int:
    if sp <= 0:
        return min(2048, max(512, int(round(long_side / 32) * 32)))
    return int(min(4096, max(256, round(long_side * target / sp / 32) * 32)))


def _decode_head(k: str, z: np.ndarray):
    i = int(np.argmax(z))
    if k == "cls":
        return CLASSES[i]
    if k == "pos":
        return i - POS_MAX
    if k == "alter":
        return ALTERS[i]
    if k == "voice":
        return i + 1
    if k == "dots":
        return i
    if k == "grace":
        return GRACE[i]
    if k == "tup":
        return TUPLETS[i]
    if k == "key":
        return KEYS[i]
    if k == "time":
        return TIMES[i]
    if k == "clef":
        return CLEFS[i]
    raise KeyError(k)


class PleiasMusicOMR:
    """Pure-CPU ONNX Sheet Music OMR reader (6.12M params, zero PyTorch)."""

    def __init__(self, music_dir: str | Path, threads: int = 4):
        music_dir = Path(music_dir)
        if (music_dir / "onnx_music").is_dir():
            music_dir = music_dir / "onnx_music"
        self.music_dir = music_dir

        tax = json.loads((music_dir / "taxonomy.json").read_text())
        self.classes: list[str] = tax["classes"]
        self.n_cls = len(self.classes)
        self.attr_cls = [c.partition("_")[0] in ATTR_CLASS_PREFIXES for c in self.classes]
        self.meta = json.loads((music_dir / "omr_evidence.meta.json").read_text())
        self.ev_outputs: list[str] = self.meta["outputs"]

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.trunk = ort.InferenceSession(str(music_dir / "omr_det_trunk.onnx"), so, providers=["CPUExecutionProvider"])
        self.rel = ort.InferenceSession(str(music_dir / "omr_det_rel.onnx"), so, providers=["CPUExecutionProvider"])
        self.ev = ort.InferenceSession(str(music_dir / "omr_evidence.onnx"), so, providers=["CPUExecutionProvider"])

    def _detect(self, im: Image.Image, imgsz: int, conf: float = 0.05, cand_conf: float = 0.01):
        gray = im.convert("L")
        s = imgsz / max(gray.width, gray.height)
        w2, h2 = max(32, round(gray.width * s)), max(32, round(gray.height * s))
        arr = np.asarray(gray.resize((w2, h2), Image.LANCZOS), dtype=np.float32) / 255.0
        H, W = math.ceil(h2 / 32) * 32, math.ceil(w2 / 32) * 32
        x = np.ones((1, 1, H, W), dtype=np.float32)
        x[0, 0, :h2, :w2] = arr

        f, obj, reg = self.trunk.run(None, {"image": x})
        obj_p = _sigmoid(obj[0, 0])
        Ws = obj_p.shape[1]
        lo_t = min(conf, cand_conf)
        sc, idx = _peaks_1ch(obj_p, K_INFER, lo_t * 0.5)
        if idx.size == 0:
            return [], [], np.zeros((0, f.shape[1]), np.float16)

        cy = (idx // Ws)[None, :].astype(np.int64)
        cx = (idx % Ws)[None, :].astype(np.int64)
        cls_logit, ref, attr, r = self.rel.run(None, {"f": f, "reg": reg, "cy": cy, "cx": cx})

        p = _softmax(cls_logit[0].astype(np.float32), axis=-1)
        p_cls = p[:, :self.n_cls]
        cls = np.argmax(p_cls, axis=-1).astype(np.int64)
        pc = p_cls[np.arange(len(cls)), cls]
        score = sc * pc

        r0 = r[0].astype(np.float32) + ref[0].astype(np.float32)[:, [2, 3, 0, 1]]
        bw = np.exp(np.clip(r0[:, 0], -3.0, 6.0)) * STRIDE
        bh = np.exp(np.clip(r0[:, 1], -3.0, 6.0)) * STRIDE
        bx = (cx[0].astype(np.float32) + r0[:, 2]) * STRIDE
        by = (cy[0].astype(np.float32) + r0[:, 3]) * STRIDE
        boxes = np.stack([bx - bw * 0.5, by - bh * 0.5, bx + bw * 0.5, by + bh * 0.5], axis=1)
        attr0 = attr[0].astype(np.float32)

        def _pack(mask):
            if not np.any(mask):
                return []
            b_m, s_m, c_m, a_m = boxes[mask], score[mask], cls[mask], attr0[mask]
            k = _batched_nms(b_m, s_m, c_m, 0.7)
            return self._to_records(b_m[k], s_m[k], c_m[k], a_m[k], s)

        dets = _pack(score > conf)
        all_d = _pack(score > lo_t)
        cands = [d for d in all_d if d["conf"] < conf]
        all_boxes = [[v * s for v in d["xyxy"]] for d in dets + cands]
        feats = _bilinear_sample_fpn(f, all_boxes, H, W)
        return dets, cands, feats

    def _to_records(self, boxes, scores, cls, attrs_logits, s: float) -> list[dict]:
        recs = []
        for i in range(len(boxes)):
            b = [float(v) / s for v in boxes[i]]
            c = int(cls[i])
            rec = {
                "cls": self.classes[c],
                "conf": round(float(scores[i]), 3),
                "xyxy": [round(v, 1) for v in b],
                "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]],
            }
            if self.attr_cls[c]:
                attrs, attr_p, attr_dist = {}, {}, {}
                for a in ATTRS:
                    off, n = ATTR_OFFSETS[a], ATTR_SIZES[a]
                    p = _softmax(attrs_logits[i, off:off + n])
                    k = int(np.argmax(p))
                    voc = ATTR_VOCAB[a]
                    attrs[a] = voc[k]
                    attr_p[a] = round(float(p[k]), 4)
                    if len(voc) <= 12:
                        attr_dist[a] = {voc[j]: round(float(p[j]), 4) for j in range(len(voc)) if p[j] >= 0.005}
                rec["attrs"], rec["attr_p"], rec["attr_dist"] = attrs, attr_p, attr_dist
            recs.append(rec)
        return recs

    def _read_evidence(self, dets, width: int, height: int, im: Image.Image, cands, feats) -> Reading:
        L = omr_front.build(dets, width, height, image=im, cands=cands)
        a = omr_features.page_arrays(L, feats)
        tok: dict = {}
        n_sys = len(L.systems)
        for s in range(n_sys):
            lo, hi = max(0, s - 1), min(n_sys - 1, s + 1)
            sel = np.nonzero((a["sys"] >= lo) & (a["sys"] <= hi))[0]
            if len(sel) > MAX_TOK:
                lo = hi = s
                sel = np.nonzero(a["sys"] == s)[0]
            chunks = [sel] if len(sel) <= MAX_TOK else [sel[i:i + MAX_TOK] for i in range(0, len(sel), MAX_TOK)]
            for ch in chunks:
                n = len(ch)
                feed = {
                    "fam": a["fam"][ch].astype(np.int64)[None],
                    "cls_ids": a["cls_ids"][ch].astype(np.int64)[None],
                    "cls_p": a["cls_p"][ch].astype(np.float32)[None],
                    "p": a["p"][ch].astype(np.float32)[None],
                    "geo": a["geo"][ch].astype(np.float32)[None],
                    "staffpos": a["staffpos"][ch].astype(np.int64)[None],
                    "nstaves": a["nstaves"][ch].astype(np.int64)[None],
                    "sys": (a["sys"][ch] - lo).astype(np.int64)[None],
                    "col": (a["col"][ch] - int(a["col"][ch].min())).astype(np.int64)[None],
                    "pos_v": a["pos_v"][ch].astype(np.int64)[None],
                    "pos_p": a["pos_p"][ch].astype(np.float32)[None],
                    "dots_p": a["dots_p"][ch].astype(np.float32)[None],
                    "voice_p": a["voice_p"][ch].astype(np.float32)[None],
                    "grace_p": a["grace_p"][ch].astype(np.float32)[None],
                    "stem_p": a["stem_p"][ch].astype(np.float32)[None],
                    "cls_mask": np.zeros((1, n), dtype=np.int64),
                    "attr_mask": np.zeros((1, n), dtype=np.int64),
                    "pad": np.zeros((1, n), dtype=bool),
                    "feat": a["feat"][ch].astype(np.float32)[None],
                    "cand": a["cand"][ch].astype(np.int64)[None],
                }
                raw = self.ev.run(None, feed)
                out = dict(zip(self.ev_outputs, raw))

                own = np.nonzero(a["sys"][ch] == s)[0]
                syms = a["sym"][ch]
                for j in own:
                    si = int(syms[j])
                    fams = {
                        omr_front.family(L.syms[si].cls),
                        omr_front.family(_decode_head("cls", out["cls"][0, j])),
                    }
                    r = {}
                    pr = float(_sigmoid(out["real"][0, j, 0]))
                    r["real"] = {"det": round(float(a["p"][ch[j]]), 4), "p": round(pr, 4), "ev": 0.0}
                    heads = ["cls"]
                    if fams & {"note", "rest"}:
                        heads += ["dots", "pos", "voice", "tup"]
                    if "note" in fams:
                        heads += ["alter", "grace"]
                    if "measure" in fams:
                        heads += ["key", "time", "clef"]
                    for k in heads:
                        z = out[k][0, j].astype(np.float32)
                        p = _softmax(z)
                        r[k] = {"v": _decode_head(k, z), "p": round(float(p.max()), 4)}
                    if "measure" in fams:
                        r["time_p"] = np.round(_softmax(out["time"][0, j].astype(np.float32)), 5).tolist()
                    if "note" in fams:
                        for k in ("chord", "tie"):
                            r[k] = round(float(_sigmoid(out[k][0, j, 0])), 4)
                    if fams & {"note", "rest"}:
                        zb = out["onset_beat"][0, j].astype(np.float32)
                        zf = out["onset_frac"][0, j].astype(np.float32)
                        pb, pf = _softmax(zb), _softmax(zf)
                        r["onset"] = round(int(np.argmax(zb)) + int(np.argmax(zf)) / len(zf), 4)
                        r["onset_p"] = round(float(pb.max() * pf.max()), 4)
                        r["onset_beat_p"] = np.round(pb, 5).tolist()
                        r["onset_frac_p"] = np.round(pf, 5).tolist()
                        r["tup_p"] = np.round(_softmax(out["tup"][0, j].astype(np.float32)), 5).tolist()
                    tok[si] = r
        return Reading(layout=L, tok=tok)

    def predict_pil(self, im: Image.Image) -> dict:
        t0 = time.perf_counter()
        im = im.convert("RGB")
        # Modest white border for tightly cropped excerpts/incipits
        if min(im.width, im.height) < 500:
            pad = 32
            bg = Image.new("RGB", (im.width + 2 * pad, im.height + 2 * pad), (255, 255, 255))
            bg.paste(im, (pad, pad))
            im = bg
        w, h = im.size
        ink_sp = _estimate_sp_rle(im)
        imgsz = _imgsz_for(ink_sp, max(w, h), target=10.6)
        dets, cands, feats = self._detect(im, imgsz)
        box_sp = _measure_space(dets)
        if box_sp > 0:
            eff_sp = box_sp if ink_sp <= 0 or abs(ink_sp - box_sp) > 0.25 * box_sp else 0.5 * (ink_sp + box_sp)
            imgsz2 = _imgsz_for(eff_sp, max(w, h), target=10.6)
            if abs(imgsz2 - imgsz) > 0.2 * imgsz:
                dets, cands, feats = self._detect(im, imgsz2)
        rd = self._read_evidence(dets, w, h, im, cands, feats)
        xml = omr_write.write(rd, image=im)
        abc = musicxml_to_abc(xml)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "abc": abc,
            "musicxml": xml,
            "n_systems": len(rd.layout.systems),
            "n_staves": len(rd.layout.staves),
            "n_detections": len(dets),
            "detections": dets,
            "latency_ms": round(dt_ms, 1),
        }

    @classmethod
    def from_pretrained(cls, repo_or_path: str | Path = "PleIAs/Pleias-OCR-Extended", *,
                        threads: int = 4, revision: str | None = None) -> "PleiasMusicOMR":
        p = Path(repo_or_path)
        if p.exists():
            return cls(p, threads=threads)
        from huggingface_hub import snapshot_download
        snap = Path(snapshot_download(str(repo_or_path), allow_patterns=["config.json", "onnx_music/*"], revision=revision))
        return cls(snap / "onnx_music", threads=threads)

    def predict_file(self, path: str | Path) -> dict:
        return self.predict_pil(Image.open(path))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Pleias-OCR-Extended pure-CPU ONNX Sheet Music OMR")
    ap.add_argument("image", help="Path to sheet music image")
    ap.add_argument("--music-dir", required=True, help="Path to onnx_music/ folder")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    omr = PleiasMusicOMR(args.music_dir, threads=args.threads)
    res = omr.predict_file(args.image)
    print(f"Done in {res['latency_ms']:.1f} ms | {res['n_systems']} systems | {res['n_staves']} staves | {res['n_detections']} symbols")
    print("=" * 60)
    print(res["abc"])
