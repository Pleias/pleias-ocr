"""Pure greedy text line recognition (RecFast ONNX) and lazy handwriting (LineNet + RecHW specialists)."""
from __future__ import annotations

import math
from pathlib import Path
import re
import cv2
import numpy as np
from PIL import Image

from .runtime import LazyOrtSession, OrtSession, sigmoid
from .route import tighten_strip_box
from ._vendor import hw_crop as HWBL

Image.MAX_IMAGE_PIXELS = None

GROUPS = ("base", "cjk", "rtl", "world")
SCRIPT_ALIASES = {
    "auto": "auto",
    "base": "base",
    "latin": "base",
    "cyrillic": "base",
    "greek": "base",
    "cjk": "cjk",
    "rtl": "rtl",
    "arabic": "rtl",
    "hebrew": "rtl",
    "world": "world",
    "thai": "world",
    "indic": "world",
}
_LTR_RUN = re.compile(r"[0-9A-Za-z\u00C0-\u024F.,:;%/+()\-]+(?: [0-9A-Za-z\u00C0-\u024F.,:;%/+()\-]+)*")


def _count_script_chars(text: str, group: str) -> int:
    """Count characters native to non-Latin script group (`cjk`, `rtl`, `world`)."""
    n = 0
    if group == "cjk":
        for ch in text:
            o = ord(ch)
            if (0x3040 <= o <= 0x30FF) or (0x3400 <= o <= 0x9FFF) or (0xAC00 <= o <= 0xD7AF) or (0xF900 <= o <= 0xFAFF):
                n += 1
    elif group == "rtl":
        for ch in text:
            o = ord(ch)
            if (0x0590 <= o <= 0x06FF) or (0x0750 <= o <= 0x077F) or (0x08A0 <= o <= 0x08FF) or (0xFB50 <= o <= 0xFDFF) or (0xFE70 <= o <= 0xFEFF):
                n += 1
    elif group == "world":
        for ch in text:
            o = ord(ch)
            if (0x0900 <= o <= 0x109F) or (0x1780 <= o <= 0x17FF) or (0x1200 <= o <= 0x137F) or (0x0530 <= o <= 0x058F) or (0x10A0 <= o <= 0x10FF):
                n += 1
    return n


def is_dark_crop(c: np.ndarray | None) -> bool:
    if c is None or not c.size:
        return False
    h = np.bincount(c.ravel(), minlength=256).cumsum()
    n = int(h[-1])
    if n <= 1:
        return False
    lo = int(np.searchsorted(h, 0.02 * (n - 1) + 1e-9))
    med = int(np.searchsorted(h, 0.50 * (n - 1) + 1e-9))
    hi = int(np.searchsorted(h, 0.98 * (n - 1) + 1e-9))
    return bool(hi - med > 2 * (med - lo) + 8)


def crop_rec_line(img: np.ndarray, rec: dict, H: int = 64, max_w: int = 8192) -> np.ndarray | None:
    pad = 0.18
    if "quad" in rec:
        q = np.array(rec["quad"], np.float32)
        h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2.0
        w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2.0
        if h < 3 or w < 3:
            return None
        up = (q[0] - q[3]) / max(h, 1e-3)
        side = (q[1] - q[0]) / max(w, 1e-3)
        q = q + np.array([up - side * 0.5, up + side * 0.5, -up + side * 0.5, -up - side * 0.5], np.float32) * pad * h
        h2, w2 = h * (1.0 + 2.0 * pad), w + pad * h
    else:
        x0, y0, x1, y1 = rec["box"]
        h, w = y1 - y0, x1 - x0
        if h < 3 or w < 3:
            return None
        q = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
        q += np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32) * pad * 0.5 * h
        h2, w2 = h * (1.0 + pad), w + pad * h
    W = int(round(w2 * H / h2))
    if W < 4 or W > max_w:
        return None
    M = cv2.getPerspectiveTransform(q, np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32))
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_AREA if h2 > H else cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def ctc_decode(ids, chars: list[str]) -> str:
    out, prev = [], 0
    for i in ids:
        i = int(i)
        if i != prev and i > 1:
            tok = chars[i - 2]
            if out and len(out[-1]) > 1 and out[-1][0] == "\\" and out[-1][1:].isalpha() and tok[:1].isalpha():
                out.append(" ")
            out.append(tok)
        elif i != prev and i == 1:
            out.append("")
        prev = i
    return "".join(out)


def visual_rtl(t: str) -> str:
    return _LTR_RUN.sub(lambda m: m.group(0)[::-1], t[::-1])


def ctc_greedy(lg_row: np.ndarray, t_len: int, chars: list[str]) -> tuple[str, float]:
    """Greedy CTC decoding with exact mean max-probability confidence over valid frames."""
    if t_len <= 0:
        return "", 0.0
    lj = lg_row[:t_len].astype(np.float32, copy=False)
    ids = lj.argmax(axis=-1)
    mv = lj[np.arange(t_len), ids]
    lse = mv + np.log(np.exp(lj - mv[:, None]).sum(axis=-1))
    conf = float(np.exp(mv - lse).mean())
    return ctc_decode(ids.tolist(), chars).strip(), conf


def _ctc_log_softmax(lg_row: np.ndarray, t_len: int) -> np.ndarray:
    if t_len <= 0:
        return np.empty((0, lg_row.shape[-1]), dtype=np.float32)
    lj = lg_row[:t_len].astype(np.float32, copy=False)
    mv = lj.max(axis=-1, keepdims=True)
    lse = mv + np.log(np.exp(lj - mv).sum(axis=-1, keepdims=True))
    return lj - lse


def _make_batch(crops: list[np.ndarray], H: int = 64) -> tuple[np.ndarray, np.ndarray]:
    W = max(c.shape[1] for c in crops)
    W = ((W + 3) // 4) * 4
    x = np.zeros((len(crops), 1, H, W), np.float32)
    w = np.empty((len(crops),), np.int64)
    for i, c in enumerate(crops):
        cw = c.shape[1]
        x[i, 0, :, :cw] = 1.0 - c.astype(np.float32) / 255.0
        w[i] = cw
    return x, w


def _strip_crop(img: np.ndarray, box: list[float]) -> np.ndarray:
    tb = tighten_strip_box(img, box)
    H, W = img.shape[:2]
    x0, y0 = max(0, int(round(tb[0]))), max(0, int(round(tb[1])))
    x1, y1 = min(W, int(round(tb[2]))), min(H, int(round(tb[3])))
    sub = img[y0:y1, x0:x1]
    return sub if sub.size >= 64 else img


def _hw_prep(g: np.ndarray) -> np.ndarray:
    pad = int(round(0.09 * g.shape[0]))
    g = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    return cv2.resize(g, (min(4096, max(8, int(round(g.shape[1] * 64 / g.shape[0])))), 64), interpolation=cv2.INTER_AREA)


class LazyLineNet:
    """Lazy-loaded FP32 ONNX LineNet for handwritten page line segmentation."""

    STRIDE = 2
    CORE = 0.22
    SHRINK = 0.15

    def __init__(self, sess: LazyOrtSession):
        self.sess = sess

    def detect_and_crop(self, img: np.ndarray, long_side: int = 1600):
        H_img, W_img = img.shape[:2]
        k = long_side / max(H_img, W_img)
        g = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        bg, ink = np.percentile(g, 80), np.percentile(g, 0.5)
        gh, gw = g.shape[:2]
        PH, PW = math.ceil(gh / 32) * 32, math.ceil(gw / 32) * 32
        x = np.zeros((1, 1, PH, PW), np.float32)
        x[0, 0, :gh, :gw] = np.clip((bg - g.astype(np.float32)) / max(30.0, bg - ink), 0.0, 1.0)
        p = sigmoid(self.sess(x)[0][0, 0])
        lines = self._decode(p, k)
        ordered = self._order(lines, W_img)
        if len(ordered) < 2:
            return None, {}
        G = Image.fromarray(img)
        boxes, poly = [], {}
        for d in ordered:
            d["col"] = (0, W_img)
            xx = np.linspace(d["x0"], d["x1"], 24)
            yy = np.interp(xx, d["xs"], d["ys"])
            bb = [max(0.0, float(d["x0"])), max(0.0, float(yy.min() - 0.6 * d["p"])),
                  min(float(W_img), float(d["x1"])), min(float(H_img), float(yy.max() + 0.55 * d["p"]))]
            if bb[2] - bb[0] < 4 or bb[3] - bb[1] < 4:
                continue
            c = HWBL.crop_line(G, d, 1.0, ordered)
            if c is not None and c.width >= 8:
                poly[len(boxes)] = _hw_prep(np.asarray(c))
            boxes.append(bb)
        return boxes, poly

    def _decode(self, p: np.ndarray, k: float, thr: float = 0.5, min_len: int = 6):
        M = (p > thr).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(M, connectivity=8)
        f = self.STRIDE / k
        out = []
        for i in range(1, n):
            x, y, w, h, area = st[i]
            if w < min_len or area < 12:
                continue
            ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
            cols = np.bincount(xs, minlength=w)
            sy = np.bincount(xs, weights=ys, minlength=w)
            thick = float(np.median(cols[cols > 0]))
            pitch = max(2.0, thick / (2.0 * self.CORE))
            step = max(1, int(pitch / 2))
            bx, by = [], []
            for a in range(0, w, step):
                c = cols[a:a + step].sum()
                if c:
                    bx.append(x + a + step / 2.0)
                    by.append(y + sy[a:a + step].sum() / c)
            if len(bx) == 1:
                bx = [x, x + w]; by = by * 2
            x0 = x - self.SHRINK * pitch
            x1 = x + w + self.SHRINK * pitch
            out.append({"xs": [v * f for v in bx], "ys": [v * f for v in by],
                        "x0": x0 * f, "x1": x1 * f, "p": pitch * f, "ym": float(np.mean(by)) * f})
        return out

    def _order(self, lines: list[dict], W: int, depth: int = 0) -> list[dict]:
        if len(lines) < 6 or depth > 2:
            return sorted(lines, key=lambda l: l["ym"])
        a, b = min(l["x0"] for l in lines), max(l["x1"] for l in lines)
        best = None
        for g in np.linspace(a + 0.2 * (b - a), a + 0.8 * (b - a), 121):
            cross = sum(l["x0"] + 0.02 * (b - a) < g < l["x1"] - 0.02 * (b - a) for l in lines)
            L_ = [l for l in lines if (l["x0"] + l["x1"]) / 2 < g]
            nl, nr = len(L_), len(lines) - len(L_)
            if nl >= 3 and nr >= 3 and (best is None or (cross, abs(g - (a + b) / 2)) < best[:2]):
                best = (cross, abs(g - (a + b) / 2), g)
        if best is None or best[0] > max(1, 0.05 * len(lines)):
            return sorted(lines, key=lambda l: l["ym"])
        g = best[2]
        L_ = [l for l in lines if (l["x0"] + l["x1"]) / 2 < g]
        R_ = [l for l in lines if (l["x0"] + l["x1"]) / 2 >= g]
        return self._order(L_, W, depth + 1) + self._order(R_, W, depth + 1)


class LazyEngramDecoder:
    """Lazy-loaded Zero-Rule Formulation B+ 31-Language Engram Decoder (never loads on printed pages)."""

    def __init__(self, pack_dir: str | Path, lru_max: int = 6):
        self.pack_dir = str(pack_dir)
        self.lru_max = int(lru_max)
        self._dec = None

    def _get(self):
        if self._dec is None:
            from ._vendor.engram_decode import EngramDecoder
            self._dec = EngramDecoder.load(self.pack_dir, lru_max=self.lru_max)
        return self._dec

    def decode_page(self, lps, greedy_lines, chars, bw: int = 16):
        return self._get().decode_page(lps, greedy_lines, chars, bw=bw)


class TextRecognizer:
    """Pure greedy multi-script RecFast + lazy RecHW specialists (`base`/`cjk`/`rtl`/`world`) + optional Engram."""

    def __init__(self, models: dict[str, OrtSession], vocabs: dict[str, list[str]],
                 hw_model: LazyOrtSession | None = None, hw_vocab: list[str] | None = None,
                 cfg: dict | None = None, hw_engram: LazyEngramDecoder | None = None,
                 hw_models: dict[str, LazyOrtSession] | None = None,
                 hw_vocabs: dict[str, list[str]] | None = None):
        self.models = models
        self.vocabs = vocabs
        self.hw_models: dict[str, LazyOrtSession] = dict(hw_models or {})
        self.hw_vocabs: dict[str, list[str]] = dict(hw_vocabs or {})
        if hw_model is not None and "base" not in self.hw_models:
            self.hw_models["base"] = hw_model
        if hw_vocab is not None and "base" not in self.hw_vocabs:
            self.hw_vocabs["base"] = hw_vocab
        # Legacy attribute aliases for backwards compatibility
        self.hw_model = self.hw_models.get("base")
        self.hw_vocab = self.hw_vocabs.get("base")
        self.hw_engram = hw_engram
        self.cfg = cfg or {}
        self.last_hw_posterior: dict[str, float] | None = None

    def _run_rec(self, sess: OrtSession, chars: list[str], x: np.ndarray, w: np.ndarray, want_emb: bool = False):
        lg, ln, ink, emb = sess(x, w)
        res = []
        for j in range(x.shape[0]):
            text, conf = ctc_greedy(lg[j], int(ln[j]), chars)
            hw_flag = int(ink[j, 1] > ink[j, 0]) if ink.shape[-1] >= 2 else 0
            emb_v = emb[j].astype(np.float32, copy=False) if want_emb else None
            res.append((text, hw_flag, conf, emb_v))
        return res

    def _hw_read_group(self, group: str, crops: list[np.ndarray]):
        sess = self.hw_models.get(group)
        vocab = self.hw_vocabs.get(group)
        if sess is None or vocab is None or not crops:
            return [], None
        n = len(crops)
        greeds = [""] * n
        confs = [0.0] * n
        want_engram = (group == "base" and self.hw_engram is not None)
        is_rtl = (group == "rtl")
        lps = [None] * n if want_engram else None
        bs = 12 if group == "cjk" else 32
        order = sorted(range(n), key=lambda i: crops[i].shape[1])
        for k in range(0, n, bs):
            idx = order[k:k + bs]
            x, w = _make_batch([crops[i] for i in idx])
            lg, ln, _, _ = sess(x, w)
            for j, i in enumerate(idx):
                t_len = int(ln[j])
                text, conf = ctc_greedy(lg[j], t_len, vocab)
                if is_rtl:
                    text = visual_rtl(text)
                greeds[i] = text
                confs[i] = conf
                if want_engram:
                    lps[i] = _ctc_log_softmax(lg[j], t_len)
        if want_engram:
            bw = int(self.cfg.get("hw_engram_bw", 16))
            preds, weights = self.hw_engram.decode_page(lps, greeds, vocab, bw=bw)
            return [(preds[i], confs[i]) for i in range(n)], weights
        return [(greeds[i], confs[i]) for i in range(n)], None

    def _hw_read(self, crops: list[np.ndarray]):
        return self._hw_read_group("base", crops)

    def read_page(self, img: np.ndarray, boxes: list[list[float]], qmap: dict,
                  p_script4: np.ndarray | None, p_hand: np.ndarray | None,
                  hw_page: bool = False, hw_poly: dict | None = None, strip_mode: bool = False,
                  script: str = "auto", handwriting: str | bool = "auto"):
        """Pure greedy CTC recognition routed by route_v2 + Extended HW specialists + calibrated fallbacks."""
        cfg = self.cfg
        script_norm = SCRIPT_ALIASES.get(str(script).lower(), "auto")
        forced_gi = GROUPS.index(script_norm) if script_norm in GROUPS else None
        vertical = float(cfg.get("vertical", 3.0))
        dark_on = bool(cfg.get("dark_line", False))
        jobs = []
        for i, b in enumerate(boxes):
            x0, y0, x1, y1 = b
            qkey = tuple(np.round(b, 1))
            if vertical and (y1 - y0) > vertical * (x1 - x0):
                c4 = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                jobs.append((i, crop_rec_line(img, {"quad": [c4[3], c4[0], c4[1], c4[2]]})))
                jobs.append((i, crop_rec_line(img, {"quad": [c4[1], c4[2], c4[3], c4[0]]})))
            elif qkey in qmap and abs(qmap[qkey][1][1] - qmap[qkey][0][1]) > 0.5:
                jobs.append((i, crop_rec_line(img, {"quad": qmap[qkey]})))
            else:
                jobs.append((i, crop_rec_line(img, {"box": b})))
        n_crop_dropped = sum(1 for _, c in jobs if c is None)
        if dark_on:
            jobs = [(i, (255 - c) if is_dark_crop(c) else c) for i, c in jobs if c is not None]
        else:
            jobs = [(i, c) for i, c in jobs if c is not None]
        crops = sorted(jobs, key=lambda t: t[1].shape[1])
        c_map = {i: c for i, c in crops}

        rec_pix = int(cfg.get("rec_pix", 8192))
        chunks, cur = [], []
        for it in crops:
            if cur and (((len(cur) + 1) * it[1].shape[1] > rec_pix) or len(cur) >= 64):
                chunks.append(cur); cur = []
            cur.append(it)
        if cur:
            chunks.append(cur)

        def _group_idx(i: int) -> int:
            if forced_gi is not None:
                return forced_gi
            if p_script4 is not None and i < len(p_script4):
                return int(p_script4[i].argmax())
            return 0

        out, embs = {}, {}
        for ch in chunks:
            x, w = _make_batch([c for _, c in ch])
            g_of = [_group_idx(i) for i, _ in ch]
            row_out = [None] * len(ch)
            for gi, g in enumerate(GROUPS):
                sel = [j for j in range(len(ch)) if (g_of[j] == gi and g in self.models) or (gi == 0 and GROUPS[g_of[j]] not in self.models)]
                if not sel:
                    continue
                rg = self._run_rec(self.models[g], self.vocabs[g], x[sel], w[sel], want_emb=(g == "base"))
                for j, (t, hw, c, emb_v) in zip(sel, rg):
                    if g == "rtl":
                        t = visual_rtl(t)
                    row_out[j] = (t, hw, c, emb_v)
            for (i, _), r in zip(ch, row_out):
                t, hw, c, emb_v = r
                if i not in out or c > out[i][2]:
                    out[i] = (t, hw, c)
                    embs[i] = emb_v

        # Multi-script lazy handwriting dispatch (`base`, `cjk`, `rtl`, `world`)
        self.last_hw_posterior = None
        allow_hw = (handwriting is not False)
        force_hw = (handwriting is True)
        if allow_hw and self.hw_models and (out or strip_mode):
            if strip_mode:
                gi0 = _group_idx(0)
                g0 = GROUPS[gi0]
                r_p = float(p_hand[0]) if (p_hand is not None and len(p_hand)) else 0.0
                if (force_hw or r_p >= 0.5) and g0 in self.hw_models:
                    sc = _strip_crop(img, boxes[0]) if boxes else img
                    hr, post = self._hw_read_group(g0, [_hw_prep(sc)])
                    if post is not None:
                        self.last_hw_posterior = post
                    if hr and hr[0][0].strip():
                        out[0] = (hr[0][0], 1, hr[0][1])
            elif out:
                by_hw_g: dict[str, list[int]] = {}
                for i in sorted(out):
                    is_hw_line = force_hw or (
                        p_hand is not None and i < len(p_hand) and (hw_page or p_hand[i] >= 0.5)
                    )
                    if not is_hw_line:
                        continue
                    g = GROUPS[_group_idx(i)]
                    if g in self.hw_models:
                        by_hw_g.setdefault(g, []).append(i)
                for g, sel in by_hw_g.items():
                    if g == "base" and hw_page and hw_poly:
                        sel = [i for i in sel if i in hw_poly]
                        rd, post = self._hw_read_group(g, [hw_poly[i] for i in sel]) if sel else ([], None)
                    else:
                        sel = sorted([i for i in sel if i in c_map], key=lambda i: (boxes[i][1], boxes[i][0]))
                        rd, post = self._hw_read_group(g, [_hw_prep(c_map[i]) for i in sel]) if sel else ([], None)
                    if post is not None:
                        self.last_hw_posterior = post
                    for i, (ht, hc) in zip(sel, rd):
                        if ht.strip():
                            out[i] = (ht, 1, hc)

        # Fallback 1: if a non-base routed line returned empty or ultra-low-conf, try base / hw_latin
        # Fixes isolated historical cursive line crops misrouted to `world`/`cjk` returning empty string.
        if forced_gi is None and bool(cfg.get("rec_empty_fallback", True)) and out:
            fb_hw, fb_pr = [], []
            for i, (t, hw, c) in out.items():
                gi = _group_idx(i)
                if gi == 0:
                    continue
                is_empty = not t.strip()
                if (not is_empty) and c >= 0.45:
                    continue
                r_p = float(p_hand[i]) if (p_hand is not None and i < len(p_hand)) else 0.0
                p_b = float(p_script4[i, 0]) if (p_script4 is not None and i < len(p_script4)) else 0.0
                if allow_hw and (force_hw or r_p >= (0.20 if is_empty else 0.50)) and "base" in self.hw_models:
                    fb_hw.append(i)
                elif (is_empty or p_b >= 0.05) and "base" in self.models and i in c_map:
                    fb_pr.append(i)
            if fb_hw:
                fb_crops = [_hw_prep(_strip_crop(img, boxes[0]) if boxes else img) if (strip_mode and i == 0) else _hw_prep(c_map[i]) for i in fb_hw if (strip_mode and i == 0) or i in c_map]
                fb_ids = [i for i in fb_hw if (strip_mode and i == 0) or i in c_map]
                if fb_ids:
                    rd, post = self._hw_read_group("base", fb_crops)
                    if post is not None and self.last_hw_posterior is None:
                        self.last_hw_posterior = post
                    for i, (ht, hc) in zip(fb_ids, rd):
                        if ht.strip() and (not out[i][0].strip() or hc > out[i][2]):
                            out[i] = (ht, 1, hc)
            if fb_pr:
                x, w = _make_batch([c_map[i] for i in fb_pr])
                rg = self._run_rec(self.models["base"], self.vocabs["base"], x, w, want_emb=True)
                for i, (bt, bhw, bc, bemb) in zip(fb_pr, rg):
                    if bt.strip() and (not out[i][0].strip() or bc > out[i][2]):
                        out[i] = (bt, bhw, bc)
                        embs[i] = bemb

        # Fallback 2: bilingual printed second-pass recheck (e.g. sparse Thai/Arabic/CJK labels on an English form).
        # Strictly gated: only fires if the page ALREADY has >= 2 high-conf lines of non-Latin script `g`.
        if forced_gi is None and (not strip_mode) and bool(cfg.get("bilingual_recheck", True)) and p_script4 is not None and out:
            active_non_latin = []
            for gi in (1, 2, 3):
                g = GROUPS[gi]
                if g not in self.models:
                    continue
                n_strong = 0
                n_native = 0
                for i, (t, hw, c) in out.items():
                    if _group_idx(i) == gi and c >= 0.75:
                        cnt = _count_script_chars(t, g)
                        if cnt >= 2:
                            n_strong += 1
                            n_native += cnt
                if n_strong >= 2 and n_native >= 5:
                    active_non_latin.append((gi, g))
            for gi, g in active_non_latin:
                cands = [
                    i for i, (t, hw, c) in out.items()
                    if _group_idx(i) == 0 and not hw and i in c_map
                    and i < len(p_script4) and float(p_script4[i, gi]) >= 0.05
                ]
                if not cands:
                    continue
                cands.sort(key=lambda i: c_map[i].shape[1])
                for k in range(0, len(cands), 32):
                    sl = cands[k:k + 32]
                    x, w = _make_batch([c_map[i] for i in sl])
                    rg = self._run_rec(self.models[g], self.vocabs[g], x, w, want_emb=False)
                    for i, (gt, ghw, gc, _) in zip(sl, rg):
                        if g == "rtl":
                            gt = visual_rtl(gt)
                        if _count_script_chars(gt, g) >= 3 and gc > out[i][2] + 0.02:
                            out[i] = (gt, ghw, gc)

        return out, embs, n_crop_dropped
