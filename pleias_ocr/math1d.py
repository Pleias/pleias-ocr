"""Pure-ONNX/NumPy line-math reader (Math1D v2 KV-cache), pregate, accept, and prose-splicing."""
from __future__ import annotations

import difflib
import json
import math
import re
import unicodedata
from pathlib import Path

import cv2
import numpy as np

from .runtime import OrtSession

PAD, BOS, EOS, UNK = 0, 1, 2, 3
_CLOSE = {"}1", ")1", "]1", "\\right)1", "\\right]1", "\\right}1", "\\right|1"}
_PLAIN_RE = re.compile(r"\\[a-zA-Z]+|[{}$^_\s\\]")
_ACCENT_SPAN = re.compile(r"\s*\\(?:dot|ddot|hat|bar|tilde|vec|acute|grave|check|breve)\s*\{[^}]{1,16}\}\s*")


def _detok_math(toks: list[str]) -> str:
    s, intext = [], 0
    for t in toks:
        if t == "\\text{":
            s.append(t); intext = 1; continue
        if intext and t == "}":
            s.append("}"); intext = 0; continue
        if intext:
            s.append(" " if t == "␣" else t); continue
        if t == "␣":
            s.append(" "); continue
        if s and re.match(r"\\[A-Za-z]+$", s[-1]) and re.match(r"[A-Za-z]", t):
            s.append(" ")
        s.append(t)
    return "".join(s)


def detok(toks: list[str], line: bool = True) -> str:
    toks = [t[:-1] if t in _CLOSE else t for t in toks]
    if line or "$" in toks or "$$" in toks:
        out, seg, inm = [], [], 0
        for t in toks + ["$"]:
            if t in ("$", "$$"):
                if inm:
                    out.append(_detok_math(seg))
                seg = []
                out.append(t)
                inm ^= 1
            elif inm:
                seg.append(t)
            else:
                if out and re.match(r"\\[A-Za-z]+$", out[-1]) and re.match(r"[A-Za-z]", t):
                    out.append(" ")
                out.append(" " if t == "␣" else t)
        return "".join(out[:-1])
    return _detok_math(toks)


class BPEVocab:
    def __init__(self, path: str | Path):
        cfg = json.loads(Path(path).read_text())
        self.itos = cfg["itos"]
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        self.expand = [[t] for t in cfg["base_itos"]]
        for a, b, nid in cfg["merges"]:
            self.expand.append(self.expand[a] + self.expand[b])

    def decode(self, ids: list[int], line: bool = True) -> str:
        toks = []
        for i in ids:
            if i <= UNK:
                continue
            if i < len(self.expand):
                for t in self.expand[i]:
                    if t != "\\cont":
                        toks.append(t)
        return detok(toks, line)


def prep_h(g: np.ndarray, H: int = 96, max_w: int = 2048) -> np.ndarray:
    h, w = g.shape[:2]
    if h <= 0 or w <= 0:
        return np.full((H, 16), 255, np.uint8)
    nw = max(16, min(max_w, int(round(w * float(H) / h))))
    interp = cv2.INTER_AREA if h > H else cv2.INTER_CUBIC
    return cv2.resize(g, (nw, H), interpolation=interp)


def line_crop(img: np.ndarray, box_or_quad, cfg: dict) -> np.ndarray:
    H_img, W_img = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if len(box_or_quad) == 8:
        pts = np.array(box_or_quad, np.float32).reshape(4, 2)
        w = max(8, int(round(max(np.linalg.norm(pts[1] - pts[0]), np.linalg.norm(pts[2] - pts[3])))))
        h = max(8, int(round(max(np.linalg.norm(pts[3] - pts[0]), np.linalg.norm(pts[2] - pts[1])))))
        cx, cy = pts.mean(0)
        pad_pts = pts + np.sign(pts - np.array([cx, cy])) * np.array([4.0, 4.0])
        dst = np.array([[0, 0], [w + 7, 0], [w + 7, h + 7], [0, h + 7]], np.float32)
        M = cv2.getPerspectiveTransform(pad_pts.astype(np.float32), dst)
        g = cv2.warpPerspective(gray, M, (w + 8, h + 8), borderValue=255)
    else:
        x0, y0, x1, y1 = box_or_quad
        g = gray[max(0, int(y0) - 4):min(H_img, int(y1) + 4), max(0, int(x0) - 4):min(W_img, int(x1) + 4)]
    H = int(cfg.get("H", 96))
    if g is None or g.size == 0:
        g = np.full((H, 16), 255, np.uint8)
    return prep_h(g, H=H, max_w=int(cfg.get("max_w", 2048)))


def _ned(a: str, b: str) -> float:
    if not a and not b:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1] / max(len(a), len(b))


def accept_feats(draft: str, reading: str, fl_conf: float, rec_conf: float,
                 pm: float, hw: bool, page: tuple[int, float, float], h_rel: float) -> list[float]:
    d, r = draft or "", reading or ""
    n = max(1, len(d))
    rp, dp = _PLAIN_RE.sub("", r), _PLAIN_RE.sub("", d)
    return [
        fl_conf, rec_conf, pm, float(hw), math.log1p(len(d)), math.log1p(len(rp)),
        (len(rp) + 1) / (len(dp) + 1), _ned(dp[:300], rp[:300]),
        sum(c.isdigit() for c in d) / n, sum(c.isalpha() for c in d) / n, sum(c.isupper() for c in d) / n,
        sum(c in "=+-*/<>^_()[]{}|" for c in d) / n, d.count(" ") / n, float("=" in d),
        sum(ord(c) > 127 for c in d) / n, r.count("\\") / max(1, len(r)), r.count("$") / max(1, len(r)),
        math.log1p(page[0]), page[1], page[2], h_rel,
    ]


def _fold_ascii(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))


def splice_prose(reading: str, draft: str) -> str:
    """Restore accented/non-ASCII prose outside $...$ spans from the plain-text recognizer draft."""
    if not draft or "$" not in reading or not any(ord(c) > 127 and c.isalpha() for c in draft):
        return reading
    parts = reading.split("$")
    if len(parts) % 2 == 0:
        return reading
    # Merge single-character accent formulas back into prose segments
    segs = []
    for k, p in enumerate(parts):
        if k % 2 == 1 and not _ACCENT_SPAN.fullmatch(p):
            segs.append([False, p])
            continue
        txt = f"${p}$" if k % 2 == 1 else p
        if segs and segs[-1][0]:
            segs[-1][1] += txt
        else:
            segs.append([True, txt])
    if not any(is_p and s.strip() for is_p, s in segs):
        return reading
    # Align folded prose segments against folded draft
    r_folded = "".join(_fold_ascii(s) if is_p else " " for is_p, s in segs)
    d_folded = _fold_ascii(draft)
    sm = difflib.SequenceMatcher(None, r_folded, d_folded, autojunk=False)
    if sm.ratio() < 0.45:
        return reading
    # Map each r_folded index to d_folded index
    r2d = {}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for off in range(i2 - i1):
                r2d[i1 + off] = j1 + off
    # Map d_folded index back to draft index (1:1 for most chars)
    df_to_d = []
    for di, ch in enumerate(draft):
        f = _fold_ascii(ch)
        df_to_d.extend([di] * len(f))
    out, pos = [], 0
    for is_p, s in segs:
        if not is_p:
            out.append(f"${s}$")
            pos += 1
            continue
        fs = _fold_ascii(s)
        mapped = [r2d[k] for k in range(pos, pos + len(fs)) if k in r2d]
        pos += len(fs)
        if len(mapped) >= max(2, int(0.6 * len(fs))):
            d0 = df_to_d[min(mapped[0], len(df_to_d) - 1)]
            d1 = df_to_d[min(mapped[-1], len(df_to_d) - 1)] + 1
            cand = draft[d0:d1]
            if any(ord(c) > 127 and c.isalpha() for c in cand) and not any(ord(c) > 127 and c.isalpha() for c in s):
                lead = s[:len(s) - len(s.lstrip())]
                trail = s[len(s.rstrip()):]
                out.append(lead + cand.strip() + trail)
                continue
        out.append(s)
    return "".join(out)


class Math1DReader:
    """Pure-ONNX/NumPy Math1D v2 KV-cache reader with pregate, accept, prose-splice, and continuation."""

    def __init__(self, enc: OrtSession, dec: OrtSession, vocab_path: str | Path,
                 math_cfg: dict, pregate: dict | None, accept: dict | None, cfg: dict):
        self.enc = enc
        self.dec = dec
        self.voc = BPEVocab(vocab_path)
        self.mcfg = math_cfg
        self.pregate = pregate
        self.accept = accept
        self.cfg = cfg

    def _decode_batch(self, crops: list[np.ndarray], force: bool = False):
        B = len(crops)
        ws = [c.shape[1] for c in crops]
        W = ((max(ws) + 7) // 8) * 8
        H = int(self.mcfg.get("H", 96))
        x = np.zeros((B, 1, H, W), np.float32)
        for i, c in enumerate(crops):
            x[i, 0, :, :c.shape[1]] = 1.0 - c.astype(np.float32) / 255.0
        ck, cv, cmask = self.enc(x, np.array(ws, np.int64))
        L_dec, nh, hd = self.mcfg["dec_layers"], self.mcfg["heads"], self.mcfg["d"] // self.mcfg["heads"]
        sk = np.zeros((L_dec, B, nh, 0, hd), np.float32)
        sv = np.zeros((L_dec, B, nh, 0, hd), np.float32)
        tok = np.full((B,), BOS, np.int64)
        alive = np.arange(B)
        cont_id = self.voc.stoi.get("\\cont", -1)
        max_len = int(self.mcfg.get("max_len", 320))
        out_ids = [[] for _ in range(B)]
        out_lp = [[] for _ in range(B)]

        for step in range(max_len):
            if len(alive) == 0:
                break
            lg, sk, sv = self.dec(tok, np.array([step], np.int64), sk, sv, ck, cv, cmask)
            if step == 0 and force and cont_id >= 0:
                nxt = np.full((len(alive),), cont_id, np.int64)
                pr = np.ones((len(alive),), np.float32)
            else:
                if step == 0 and (not force) and cont_id >= 0:
                    lg[:, cont_id] = -1e9
                mx = lg.max(axis=-1, keepdims=True)
                ex = np.exp(lg - mx)
                pr = ex.max(axis=-1) / ex.sum(axis=-1)
                nxt = lg.argmax(axis=-1).astype(np.int64)
            keep = []
            for j, (orig_i, tid, pval) in enumerate(zip(alive.tolist(), nxt.tolist(), pr.tolist())):
                if tid == EOS:
                    continue
                out_ids[orig_i].append(tid)
                out_lp[orig_i].append(pval)
                keep.append(j)
            if len(keep) < len(alive):
                if not keep:
                    break
                ki = np.array(keep, np.int64)
                alive = alive[ki]; tok = nxt[ki]
                sk = sk[:, ki]; sv = sv[:, ki]
                ck = ck[:, ki]; cv = cv[:, ki]; cmask = cmask[ki]
            else:
                tok = nxt
        return [(self.voc.decode(ids, True), float(sum(lps) / len(lps)) if lps else 0.0)
                for ids, lps in zip(out_ids, out_lp)]

    def read_crops(self, crops: list[np.ndarray], force: bool = False, bs: int = 64):
        if not crops:
            return []
        ws = [c.shape[1] for c in crops]
        order = sorted(range(len(ws)), key=lambda i: ws[i])
        buckets, cur = [], []
        for i in order:
            if cur and (len(cur) >= bs or ws[i] > ws[cur[0]] * 2.5):
                buckets.append(cur); cur = []
            cur.append(i)
        if cur:
            buckets.append(cur)
        out = [("", 0.0)] * len(crops)
        for idxs in buckets:
            for i, r in zip(idxs, self._decode_batch([crops[k] for k in idxs], force=force)):
                out[i] = r
        return out

    def apply(self, img: np.ndarray, lines: list[dict]) -> int:
        sel = [k for k, l in enumerate(lines) if l.get("r5") == 4 and not l["hw"]]
        if not sel:
            return 0
        lhs = sorted(l["bbox"][3] - l["bbox"][1] for l in lines if not l["hw"])
        lh = lhs[len(lhs) // 2] if lhs else None
        pms = [l.get("pm", 0.0) for l in lines]
        page_stats = (sum(p >= 0.5 for p in pms), max(pms) if pms else 0.0, sum(p >= 0.5 for p in pms) / max(1, len(pms)))

        if self.pregate is not None:
            pg = self.pregate
            thr = float(self.cfg.get("pregate_thr", 0.15))
            kept = []
            for i in sel:
                l = lines[i]
                ff = accept_feats(l["text"], "", 0.0, float(l.get("rconf", 0.0)), l.get("pm", 0.0), l["hw"], page_stats,
                                  (l["bbox"][3] - l["bbox"][1]) / max(1.0, lh or 1.0))
                fp = [ff[j] for j in pg["idx"]]
                zp = sum(w * (x - m) / s for w, x, m, s in zip(pg["w"], fp, pg["mu"], pg["sd"])) + pg["b"]
                if 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, zp)))) >= thr:
                    kept.append(i)
            sel = kept
        if not sel:
            return 0

        crops = [line_crop(img, [v for pt in lines[i]["quad"] for v in pt] if lines[i].get("quad") else lines[i]["bbox"], self.mcfg)
                 for i in sel]
        n_ml = 0
        acc_thr = float(self.cfg.get("accept_thr", 0.5))
        do_splice = bool(self.cfg.get("prose_splice", True))
        for i, (t, fl_c) in zip(sel, self.read_crops(crops, force=False)):
            if not t.strip():
                continue
            l = lines[i]
            f_ = accept_feats(l["text"], t, float(fl_c), float(l.get("rconf", 0.0)), l.get("pm", 0.0), l["hw"],
                              page_stats, (l["bbox"][3] - l["bbox"][1]) / max(1.0, lh or 1.0))
            acc_z = 10.0
            if self.accept is not None:
                ac = self.accept
                acc_z = sum(w * (x - m) / s for w, x, m, s in zip(ac["w"], f_, ac["mu"], ac["sd"])) + ac["b"]
                if 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, acc_z)))) < acc_thr:
                    continue
            orig = l["text"]
            l["fl_draft"] = orig
            l["fl_acc_z"] = float(acc_z)
            if do_splice and "$" in t and orig:
                t = splice_prose(t, orig)
            l["text"] = t
            l["src"] = "fl"
            n_ml += 1
        return n_ml
