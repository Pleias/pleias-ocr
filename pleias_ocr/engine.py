"""PleiasOCR v2: pure-FP32 ONNX/NumPy modular OCR engine (zero PyTorch, zero LMs)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from .runtime import LazyOrtSession, OrtSession
from .det import detect_page, line_flip_vote, normalize_dark_microfilm, orient_page, unrotate
from .route import UnifiedRouterV2, tighten_strip_box
from .rec import GROUPS, SCRIPT_ALIASES, LazyEngramDecoder, LazyLineNet, TextRecognizer
from .math1d import Math1DReader
from .layout import RelV2Layout, to_markdown

REPO_ALIASES = {
    "core": "PleIAs/Pleias-OCR",
    "base": "PleIAs/Pleias-OCR",
    "pleias-ocr": "PleIAs/Pleias-OCR",
    "extended": "PleIAs/Pleias-OCR-Extended",
    "pleias-ocr-extended": "PleIAs/Pleias-OCR-Extended",
}

_HW_MANIFEST_MAP = (
    ("base", "rec_hw_latin", "hw_latin"),
    ("cjk", "rec_hw_cjk", "hw_cjk"),
    ("rtl", "rec_hw_rtl", "hw_rtl"),
    ("world", "rec_hw_world", "hw_world"),
)


def _count_text_rows(boxes: list[list[float]], width: int) -> int:
    """Count distinct substantial stacked vertical text rows in a short strip crop.
    Groups horizontally-split word fragments of the same line into 1 row and ignores tiny
    descender/ascender specks from adjacent lines."""
    if not boxes:
        return 0
    max_h = max(b[3] - b[1] for b in boxes)
    min_h = max(8.0, 0.45 * max_h)
    kept = sorted(
        [b for b in boxes if (b[3] - b[1]) >= min_h],
        key=lambda b: 0.5 * (b[1] + b[3]),
    )
    if not kept:
        return 0
    rows: list[list[float]] = []  # [y0, y1, total_w]
    for b in kept:
        by0, by1, bw = b[1], b[3], max(0.0, b[2] - b[0])
        bh = max(1.0, by1 - by0)
        placed = False
        for r in rows:
            ov = min(r[1], by1) - max(r[0], by0)
            rh = max(1.0, r[1] - r[0])
            if ov >= 0.20 * min(bh, rh):
                r[0] = min(r[0], by0)
                r[1] = max(r[1], by1)
                r[2] += bw
                placed = True
                break
        if not placed:
            rows.append([by0, by1, bw])
    max_rw = max(r[2] for r in rows)
    return sum(1 for r in rows if r[2] >= max(0.15 * width, 0.18 * max_rw, 2.5 * (r[1] - r[0])))


class PleiasOCR:
    """Self-contained pure-ONNX/NumPy OCR pipeline driven by a single manifest.json bundle."""

    def __init__(self, bundle_dir: str | Path, threads: int = 4, device: str = "cpu",
                 no_arena: bool = False, **overrides):
        bundle_dir = Path(bundle_dir)
        if not (bundle_dir / "manifest.json").exists() and (bundle_dir / "onnx" / "manifest.json").exists():
            bundle_dir = bundle_dir / "onnx"
        self.bundle = bundle_dir
        self.manifest = json.loads((self.bundle / "manifest.json").read_text())
        self.cfg = dict(self.manifest["defaults"])
        self.cfg.update(overrides)
        self.threads = int(threads)
        self.device = device

        m = self.manifest["models"]
        c = self.manifest["configs"]
        ort_kw = dict(threads=self.threads, device=self.device, no_arena=no_arena)

        self.det = OrtSession(self.bundle / m["det"], **ort_kw)
        self.orient_page = OrtSession(self.bundle / m["orient2_page"], **ort_kw)
        self.orient_line = OrtSession(self.bundle / m["orient2_line"], **ort_kw)
        self.router = UnifiedRouterV2(
            OrtSession(self.bundle / m["route_v2_enc"], **ort_kw),
            OrtSession(self.bundle / m["route_v2_page"], **ort_kw),
            window=int(self.cfg.get("route_window", 1)),
            max_w=int(self.cfg.get("route_max_w", 512)),
            dark_line=bool(self.cfg.get("dark_line", False)),
        )
        vocabs = json.loads((self.bundle / c["vocabs"]).read_text())
        rec_models = {
            g: OrtSession(self.bundle / m[f"rec_{g}"], **ort_kw)
            for g in GROUPS if f"rec_{g}" in m
        }

        # Wire all handwriting specialists present in the bundle lazily (`base` in core; + `cjk`/`rtl`/`world` in Extended)
        hw_models: dict[str, LazyOrtSession] = {}
        hw_vocabs: dict[str, list[str]] = {}
        for g, mkey, vkey in _HW_MANIFEST_MAP:
            if mkey in m and vkey in vocabs and (self.bundle / m[mkey]).exists():
                hw_models[g] = LazyOrtSession(self.bundle / m[mkey], **ort_kw)
                hw_vocabs[g] = vocabs[vkey]

        hw_engram = None
        if "hw_engram" in c and bool(self.cfg.get("use_hw_engram", True)):
            ep = self.bundle / c["hw_engram"]
            if ep.exists():
                hw_engram = LazyEngramDecoder(ep, lru_max=int(self.cfg.get("hw_engram_lru", 6)))
        self.linenet = LazyLineNet(LazyOrtSession(self.bundle / m["linenet"], **ort_kw)) if "linenet" in m else None

        self.recognizer = TextRecognizer(
            models=rec_models,
            vocabs=vocabs,
            hw_models=hw_models,
            hw_vocabs=hw_vocabs,
            cfg=self.cfg,
            hw_engram=hw_engram,
        )
        self.math_reader = Math1DReader(
            OrtSession(self.bundle / m["math_enc"], **ort_kw),
            OrtSession(self.bundle / m["math_dec"], **ort_kw),
            self.bundle / c["math_vocab"],
            json.loads((self.bundle / c["math_config"]).read_text()),
            json.loads((self.bundle / c["pregate"]).read_text()),
            json.loads((self.bundle / c["accept"]).read_text()),
            self.cfg,
        )
        self.layout = RelV2Layout(
            OrtSession(self.bundle / m["rel2"], **ort_kw),
            str(self.bundle / m["rel2_gemb"]),
            cfg=self.cfg,
        )

    @classmethod
    def from_pretrained(cls, repo_or_path: str | Path = "PleIAs/Pleias-OCR", *,
                        threads: int = 4, device: str = "cpu", no_arena: bool = False,
                        revision: str | None = None, **overrides) -> "PleiasOCR":
        """Load Pleias-OCR or Pleias-OCR-Extended from a local directory or Hugging Face Hub."""
        p = Path(repo_or_path)
        if p.exists():
            return cls(p, threads=threads, device=device, no_arena=no_arena, **overrides)
        repo_id = REPO_ALIASES.get(str(repo_or_path).lower(), str(repo_or_path))
        from huggingface_hub import snapshot_download
        snap = Path(snapshot_download(repo_id, allow_patterns=["config.json", "onnx/*", "onnx/**/*"], revision=revision))
        return cls(snap / "onnx", threads=threads, device=device, no_arena=no_arena, **overrides)

    def predict_image(self, img: np.ndarray, page_id: str = "page", include_furniture: bool = False,
                      script: str = "auto", handwriting: str | bool = "auto",
                      single_line: str | bool = "auto") -> dict:
        """Run end-to-end OCR on a grayscale (or BGR) uint8 image. Returns structured JSON + markdown.

        Args:
            img: Input grayscale (H, W) or BGR (H, W, 3) uint8 image.
            page_id: Identifier stored in the output dict.
            include_furniture: Keep running headers, footers, and page numbers in Markdown.
            script: Script routing override: `"auto"` (default), `"base"`/`"latin"`, `"cjk"`, `"rtl"`, or `"world"`.
            handwriting: Handwriting routing override: `"auto"` (default), `True` (force HW), or `False` (printed only).
            single_line: Strip mode: `"auto"` (default: run detector on short strips, fall back to full strip only if 0 lines
                or partial 1-line crop), `True` (bypass detector, read whole image as 1 line), or `False` (full page mode).
        """
        t0 = time.time()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        cfg = self.cfg
        if bool(cfg.get("norm_dark_microfilm", True)):
            gray = normalize_dark_microfilm(gray)
        Hh, Ww = gray.shape[:2]

        script_norm = SCRIPT_ALIASES.get(str(script).lower(), "auto")
        rot_k, or2, det_cache = 0, None, None
        is_strip = False

        if single_line is True:
            is_strip = True
            boxes, qmap, regs = [tighten_strip_box(gray, [0.0, 0.0, float(Ww), float(Hh)])], {}, []
        else:
            strip_cand = (
                single_line == "auto"
                and bool(cfg.get("single_line_guard", True))
                and (Hh <= 420)
                and ((Ww / max(1, Hh) >= 1.8) or Hh <= 220)
            )
            if strip_cand:
                # Never skip DetFast blindly on short multi-line crops (e.g. 2-6 line banners/cards):
                # run DetFast and count distinct vertical text rows. Only if >= 2 rows are stacked do we
                # treat it as a multi-line image; 0 or 1 row (even if horizontally split into words) stays single-line.
                boxes, qmap, regs = detect_page(self.det, gray, cfg, det_cache=None)
                if _count_text_rows(boxes, Ww) <= 1:
                    is_strip = True
                    boxes, qmap, regs = [tighten_strip_box(gray, [0.0, 0.0, float(Ww), float(Hh)])], {}, []
            else:
                # 2. Orientation (90/270 page model + horizontal-line sanity guard, landscape-aware 180 line vote)
                pk, pp = orient_page(self.orient_page, gray, 512)
                gray_orig = gray
                if pk in (1, 3) and pp >= float(cfg.get("orient2_thr", 0.9)):
                    rot_k = pk
                    gray = np.ascontiguousarray(np.rot90(gray, pk))
                nl, pm, sh, det_cache = line_flip_vote(
                    self.orient_line, self.det, gray, tuple(cfg["det_canvas"]),
                    det_landscape=bool(cfg.get("det_landscape", True)),
                    adaptive=bool(cfg.get("adaptive", True)),
                    adaptive_max=int(cfg.get("adaptive_max", 2048)),
                )
                if rot_k in (1, 3) and nl < int(cfg.get("orient2_min_lines", 5)):
                    nl0, pm0, sh0, dc0 = line_flip_vote(
                        self.orient_line, self.det, gray_orig, tuple(cfg["det_canvas"]),
                        det_landscape=bool(cfg.get("det_landscape", True)),
                        adaptive=bool(cfg.get("adaptive", True)),
                        adaptive_max=int(cfg.get("adaptive_max", 2048)),
                    )
                    if nl0 > nl:
                        rot_k, gray = 0, gray_orig
                        nl, pm, sh, det_cache = nl0, pm0, sh0, dc0
                vote_t = float(cfg.get("orient2_vote", 0.8))
                flip = (pm >= vote_t and sh >= vote_t) if nl >= int(cfg.get("orient2_min_lines", 5)) else (pk == 2 and pp >= 0.98)
                if flip:
                    rot_k = (rot_k + 2) % 4
                    gray = np.ascontiguousarray(np.rot90(gray, 2))
                    det_cache = None
                or2 = {"page_k": pk, "page_p": round(pp, 3), "lines": nl, "p180_mean": round(pm, 3), "p180_share": round(sh, 3), "flip": bool(flip)}
                Hh, Ww = gray.shape[:2]
                boxes, qmap, regs = detect_page(self.det, gray, cfg, det_cache=det_cache)

        # 3. Unified page-level routing (route_v2) + traced non_text filtering
        route_boxes = [tighten_strip_box(gray, boxes[0])] if (is_strip and len(boxes) == 1) else boxes
        p_script4, p_math, p_hand, doc_hm, nt_mask = self.router.route(gray, route_boxes)
        n_route_nt = 0
        if (not is_strip) and script_norm == "auto" and nt_mask.any():
            n_route_nt = int(nt_mask.sum())
            keep_i = [i for i in range(len(boxes)) if not nt_mask[i]]
            boxes = [boxes[i] for i in keep_i]
            p_script4 = p_script4[keep_i]
            p_math = p_math[keep_i]
            p_hand = p_hand[keep_i]

        # Optional lazy LineNet segmentation on full handwritten pages
        hw_page, hw_poly = False, {}
        want_linenet = (
            (not is_strip)
            and self.linenet is not None
            and handwriting is not False
            and (handwriting is True or (float(doc_hm[0]) >= float(cfg.get("hwdet_t", 0.5)) and float(doc_hm[1]) < 0.5))
        )
        if want_linenet:
            ln_boxes, ln_poly = self.linenet.detect_and_crop(gray, 1600)
            if ln_boxes:
                boxes, hw_page, hw_poly = ln_boxes, True, ln_poly
                p_script4, p_math, p_hand, _, _ = self.router.route(gray, boxes)

        # 4. Pure greedy recognition (RecFast + lazy RecHW specialists, zero LMs)
        reads, embs, n_crop_dropped = self.recognizer.read_page(
            gray, boxes, qmap, p_script4, p_hand,
            hw_page=hw_page, hw_poly=hw_poly, strip_mode=is_strip,
            script=script_norm, handwriting=handwriting,
        )
        quad_of = lambda b: qmap.get(tuple(np.round(b, 1))) or [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]
        lines = [
            {"bbox": boxes[i], "quad": quad_of(boxes[i]), "text": t.strip(), "hw": hw, "rconf": rcf,
             "pm": float(p_math[i]) if i < len(p_math) else 0.0,
             "r5": (4 if (i < len(p_math) and p_math[i] >= 0.5) else (int(p_script4[i].argmax()) if i < len(p_script4) else 0)),
             **({"rec_emb": embs[i]} if embs.get(i) is not None else {}),
             **({"ho": i} if hw_page else {})}
            for i, (t, hw, rcf) in sorted(reads.items()) if t.strip()
        ]

        # 5. Line-math (Math1D v2 KV-cache ONNX + pregate/accept/prose-splice)
        n_ml = self.math_reader.apply(gray, lines) if (lines and handwriting is not True) else 0

        # 6. Layout / reading order / tables
        if is_strip:
            doc = {"page": {"width": 1000, "height": 1000, "audit": {"rel2_noise_dropped": 0, "truncated_maxl": 0}}, "elements": [
                {"id": "e0", "type": "paragraph", "bbox": [0, 0, 1000, 1000],
                 "text": lines[0]["text"],
                 "lines": [{"bbox": [0, 0, 1000, 1000], "quad": [[0, 0], [1000, 0], [1000, 1000], [0, 1000]], "text": lines[0]["text"]}],
                 "ink": "handwritten" if lines[0]["hw"] else "printed"}
            ] if lines else []}
        else:
            doc, dm = self.layout.assemble_page(gray, lines, regs, math_reader=self.math_reader, hw_page=hw_page)
            n_ml += dm

        n_junk = sum(
            1 for l in lines
            if len(l["text"]) <= 3
            and sum(ch.isalnum() for ch in l["text"]) <= len(l["text"]) // 2
            and float(l.get("rconf", 1.0)) < 0.75
        )
        aud_upd = {
            "route_non_text_dropped": n_route_nt,
            "crop_dropped": n_crop_dropped,
            "junk_lines_detected": n_junk,
        }
        if self.recognizer.last_hw_posterior:
            aud_upd["hw_engram_posterior"] = {
                k: round(float(v), 4)
                for k, v in sorted(self.recognizer.last_hw_posterior.items(), key=lambda kv: -kv[1])[:3]
            }
        doc["page"].setdefault("audit", {}).update(aud_upd)
        if or2 is not None:
            doc["page"]["orient2"] = or2
        if rot_k:
            unrotate(doc["elements"], rot_k)
            doc["page"]["rotation"] = 90 * rot_k
        doc["page"]["math_lines"] = n_ml

        return {
            "model": self.manifest.get("name", "pleias-ocr"),
            "page": page_id,
            "sent_size": [Ww, Hh],
            "latency_s": round(time.time() - t0, 3),
            "parsed": True,
            "json": doc,
            "markdown": to_markdown(doc, include_furniture=include_furniture),
        }

    def predict_file(self, path: str | Path, include_furniture: bool = False,
                     script: str = "auto", handwriting: str | bool = "auto",
                     single_line: str | bool = "auto") -> dict:
        p = Path(path)
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {p}")
        return self.predict_image(
            img, page_id=p.stem, include_furniture=include_furniture,
            script=script, handwriting=handwriting, single_line=single_line,
        )
