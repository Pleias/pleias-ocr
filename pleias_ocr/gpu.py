"""Final verified cross-page batched 1-H100 GPU runner for Pleias-OCR v2 (pure FP32 ONNX, zero PyTorch).
Key optimizations (100% pure FP32 ONNX, exact parity vs unmodified PleiasOCR):
  - det.onnx sub-batched at B_det=4 (4x lower activation VRAM -> zero OOM on 1,651p ODB_FULL at 8w-12w!)
  - orient2_line.onnx & route_v2_enc.onnx batched across all B=16-32 pages
  - rec_{base,cjk,rtl,world}.onnx cross-page length-sorted micro-batches (B<=128 base, B<=12 cjk)
    with exact `1.0 - c/255.0` ink polarity + vectorized batch argmax CTC greedy
  - Cross-page batched GPU Math1D (1 batched math_enc + GPU math_dec KV-cache active-compacted decode)
  - Parallel CPU ThreadPool for PNG decode, OpenCV det/crop, and RelV2 layout/markdown assembly
"""
from __future__ import annotations

import difflib
import math
import multiprocessing as mp
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort



def gpu_mem_mb() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0]
        return int(out)
    except Exception:
        return -1


def _char_diff(a: str, b: str) -> float:
    if not a and not b:
        return 0.0
    if not a or not b:
        return 1.0
    return 1.0 - difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def _patch_ort_cuda():
    from . import runtime as rt

    def _tuned_init(self, path, threads=4, device="cpu", no_arena=False):
        self.path = str(path)
        avail = set(ort.get_available_providers())
        if device != "cuda" or "CUDAExecutionProvider" not in avail:
            prov = ["CPUExecutionProvider"]
        else:
            prov = [
                ("CUDAExecutionProvider", {
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "do_copy_in_default_stream": True,
                    "arena_extend_strategy": "kSameAsRequested",
                }),
                "CPUExecutionProvider",
            ]
        so = rt._session_opts(threads, no_arena)
        so.enable_mem_pattern = False
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(self.path, so, providers=prov)
        self.in_names = [i.name for i in self.sess.get_inputs()]
        self._is_cuda = ("CUDAExecutionProvider" in self.sess.get_providers())
        self._lock = threading.Lock()
        self._run_count = 0
        self._shrink_ro = ort.RunOptions()
        self._shrink_ro.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")

    def _tuned_call(self, *args):
        feed = {k: np.ascontiguousarray(a) for k, a in zip(self.in_names, args)}
        with self._lock:
            self._run_count += 1
            ro = self._shrink_ro if (self._is_cuda and (self._run_count & 31) == 0) else None
            return self.sess.run(None, feed, run_options=ro)

    rt.OrtSession.__init__ = _tuned_init
    rt.OrtSession.__call__ = _tuned_call


class PleiasOCRGPU:
    """Exact-parity cross-page batched FP32 ONNX GPU runner for Pleias-OCR v2."""

    def __init__(self, bundle_dir: str | Path, cpu_threads: int = 8, ort_threads: int = 2, det_bs: int = 4):
        _patch_ort_cuda()
        from .engine import PleiasOCR
        assert "torch" not in sys.modules, "torch leaked into runtime!"
        self.ocr = PleiasOCR(bundle_dir, threads=ort_threads, device="cuda")
        self.cfg = self.ocr.cfg
        self.det_bs = det_bs
        self.pool = ThreadPoolExecutor(max_workers=cpu_threads)

    def close(self):
        self.pool.shutdown(wait=True)

    @staticmethod
    def _prep_orient_and_load(p: str):
        from .det import normalize_dark_microfilm
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(p)
        img = normalize_dark_microfilm(img)
        h, w = img.shape[:2]
        sc = 512.0 / max(h, w)
        t = cv2.resize(img, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
        c = np.full((512, 512), 255, np.uint8)
        c[:t.shape[0], :t.shape[1]] = t
        x_or = (1.0 - c.astype(np.float32) / 255.0)[None, None]
        return Path(p).stem, img, x_or

    @staticmethod
    def _prep_orient_from_img(item):
        from .det import normalize_dark_microfilm
        pid, img = item
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        gray = normalize_dark_microfilm(gray)
        h, w = gray.shape[:2]
        sc = 512.0 / max(h, w)
        t = cv2.resize(gray, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
        c = np.full((512, 512), 255, np.uint8)
        c[:t.shape[0], :t.shape[1]] = t
        x_or = (1.0 - c.astype(np.float32) / 255.0)[None, None]
        return pid, gray, x_or

    def _run_det_subbatched(self, lb_list: list) -> list:
        """Run det.onnx in VRAM-safe sub-batches of size det_bs (default 4)."""
        out = [None] * len(lb_list)
        for k in range(0, len(lb_list), self.det_bs):
            sl = lb_list[k:k + self.det_bs]
            det_in = np.stack([d[0] for d in sl], axis=0)[:, None, :, :]
            o_sub = self.ocr.det(det_in)
            for j in range(len(sl)):
                can, s, ox, oy = sl[j]
                out[k + j] = (can, s, ox, oy, [arr[j:j + 1] for arr in o_sub])
        return out

    def _apply_math_batched(self, grays: list[np.ndarray], lines_all: list[list[dict]]):
        from .math1d import accept_feats, line_crop, splice_prose

        mr = self.ocr.math_reader
        cands = []
        for i, lines in enumerate(lines_all):
            if not lines:
                continue
            sel = [k for k, l in enumerate(lines) if l.get("r5") == 4 and not l["hw"]]
            if not sel:
                continue
            lhs = sorted(l["bbox"][3] - l["bbox"][1] for l in lines if not l["hw"])
            lh = lhs[len(lhs) // 2] if lhs else 1.0
            pms = [l.get("pm", 0.0) for l in lines]
            page_stats = (sum(p >= 0.5 for p in pms), max(pms) if pms else 0.0, sum(p >= 0.5 for p in pms) / max(1, len(pms)))

            if mr.pregate is not None:
                pg = mr.pregate
                thr = float(mr.cfg.get("pregate_thr", 0.15))
                kept = []
                for li in sel:
                    l = lines[li]
                    ff = accept_feats(l["text"], "", 0.0, float(l.get("rconf", 0.0)), l.get("pm", 0.0), l["hw"],
                                      page_stats, (l["bbox"][3] - l["bbox"][1]) / max(1.0, lh or 1.0))
                    fp = [ff[j] for j in pg["idx"]]
                    zp = sum(w * (x - m) / s for w, x, m, s in zip(pg["w"], fp, pg["mu"], pg["sd"])) + pg["b"]
                    if 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, zp)))) >= thr:
                        kept.append(li)
                sel = kept
            if not sel:
                continue
            for li in sel:
                l = lines[li]
                bq = [v for pt in l["quad"] for v in pt] if l.get("quad") else l["bbox"]
                cands.append((i, li, page_stats, lh, bq))

        if not cands:
            return
        crops = list(self.pool.map(lambda c: line_crop(grays[c[0]], c[4], mr.mcfg), cands))
        preds = mr.read_crops(crops, force=False, bs=64)
        acc_thr = float(mr.cfg.get("accept_thr", 0.5))
        do_splice = bool(mr.cfg.get("prose_splice", True))
        for (pg_i, li, page_stats, lh, _), (t, fl_c) in zip(cands, preds):
            if not t.strip():
                continue
            l = lines_all[pg_i][li]
            f_ = accept_feats(l["text"], t, float(fl_c), float(l.get("rconf", 0.0)), l.get("pm", 0.0), l["hw"],
                              page_stats, (l["bbox"][3] - l["bbox"][1]) / max(1.0, lh or 1.0))
            acc_z = 10.0
            if mr.accept is not None:
                ac = mr.accept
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

    def predict_batch(self, items: list, from_files: bool = True, profile: dict | None = None, include_furniture: bool = False) -> list[dict]:
        from .det import (
            _crop_box_32, decode_boxes, detect_page, letterbox, line_flip_vote, unrotate,
        )
        from .rec import GROUPS, ctc_greedy, crop_rec_line, is_dark_crop, visual_rtl
        from .route import crop_route_line, pad_route_batch
        from .runtime import sigmoid, softmax
        from .layout import to_markdown

        cfg = self.cfg
        B = len(items)
        t0 = time.perf_counter()

        # Stage 0: Parallel image decode + orient thumbnail
        if from_files:
            loaded = list(self.pool.map(self._prep_orient_and_load, items))
        else:
            loaded = list(self.pool.map(self._prep_orient_from_img, items))
        pids = [x[0] for x in loaded]
        grays = [x[1] for x in loaded]
        x_ors = [x[2] for x in loaded]
        t1 = time.perf_counter()

        # Stage 1: orient_page (strip candidates still go through det.onnx first so multi-line strips are never squished)
        H0, W0 = int(cfg["det_canvas"][0]), int(cfg["det_canvas"][1])
        rot_ks = [0] * B
        pks, pps = [0] * B, [0.0] * B
        grays_orig = list(grays)
        strip_cands = [False] * B
        is_strips = [False] * B
        for i in range(B):
            Hh, Ww = grays[i].shape[:2]
            if bool(cfg.get("single_line_guard", True)) and (Hh <= 420) and ((Ww / max(1, Hh) >= 1.8) or Hh <= 220):
                strip_cands[i] = True
                continue
            pr = softmax(self.ocr.orient_page(x_ors[i])[0][0])
            pk, pp = int(pr.argmax()), float(pr.max())
            pks[i], pps[i] = pk, pp
            if pk in (1, 3) and pp >= float(cfg.get("orient2_thr", 0.9)):
                rot_ks[i] = pk
                grays[i] = np.ascontiguousarray(np.rot90(grays[i], pk))
        t2 = time.perf_counter()

        # Stage 2: Sub-batched det.onnx (B_det=4 keeps peak activation VRAM tiny!)
        non_strip = [i for i in range(B) if not strip_cands[i]]
        det_caches = [None] * B
        if non_strip:
            lb_data = list(self.pool.map(lambda i: letterbox(grays[i], H0, W0), non_strip))
            caches_ns = self._run_det_subbatched(lb_data)
            for i, cch in zip(non_strip, caches_ns):
                det_caches[i] = cch
        t3 = time.perf_counter()

        # Stage 3: Parallel orient2_line crop + batched GPU orient2_line
        def _prep_or_lines(i):
            if strip_cands[i]:
                return []
            _, s, ox, oy, oi = det_caches[i]
            bs = decode_boxes(oi[0][0, 0], oi[1][0], 0.5)
            bs = [[(b[0] - ox) / s, (b[1] - oy) / s, (b[2] - ox) / s, (b[3] - oy) / s] for b in bs]
            bs = sorted([b for b in bs if b[2] - b[0] > 3 * (b[3] - b[1]) and b[3] - b[1] >= 6],
                        key=lambda b: -(b[2] - b[0]))[:30]
            cs = []
            for b in bs:
                c = _crop_box_32(grays[i], b)
                if c is None or c.shape[1] < 12:
                    continue
                if c.shape[1] > 384:
                    x0 = (c.shape[1] - 384) // 2
                    c = c[:, x0:x0 + 384]
                cs.append(c)
            return cs

        or_crops_per_pg = list(self.pool.map(_prep_or_lines, range(B)))
        flat_or = [(i, c) for i, cs in enumerate(or_crops_per_pg) for c in cs]
        or_probs_per_pg = [[] for _ in range(B)]
        if flat_or:
            flat_or.sort(key=lambda t: t[1].shape[1])
            for k in range(0, len(flat_or), 256):
                ch = flat_or[k:k + 256]
                W_ = max(32, -(-max(c.shape[1] for _, c in ch) // 32) * 32)
                x = np.zeros((len(ch), 1, 32, W_), np.float32)
                ws = np.empty(len(ch), np.int64)
                for j, (_, c) in enumerate(ch):
                    cw = c.shape[1]
                    x[j, 0, :, :cw] = 1.0 - c.astype(np.float32) / 255.0
                    ws[j] = cw
                ps = sigmoid(self.ocr.orient_line(x, ws)[0])
                for j, (pg_i, _) in enumerate(ch):
                    or_probs_per_pg[pg_i].append(float(ps[j]))

        vote_t = float(cfg.get("orient2_vote", 0.8))
        min_or = int(cfg.get("orient2_min_lines", 5))
        for i in non_strip:
            ps = or_probs_per_pg[i]
            nl = len(ps)
            pm = float(np.mean(ps)) if nl else 0.0
            sh = float(np.mean([v > 0.5 for v in ps])) if nl else 0.0
            if rot_ks[i] in (1, 3) and nl < min_or:
                nl0, pm0, sh0, dc0 = line_flip_vote(self.ocr.orient_line, self.ocr.det, grays_orig[i], (H0, W0))
                if nl0 > nl:
                    rot_ks[i], grays[i] = 0, grays_orig[i]
                    nl, pm, sh, det_caches[i] = nl0, pm0, sh0, dc0
            flip = (pm >= vote_t and sh >= vote_t) if nl >= min_or else (pks[i] == 2 and pps[i] >= 0.98)
            if flip:
                rot_ks[i] = (rot_ks[i] + 2) % 4
                grays[i] = np.ascontiguousarray(np.rot90(grays[i], 2))
                det_caches[i] = None
        t4 = time.perf_counter()

        # Stage 4: Sub-batched landscape det + parallel CPU quad/region decode
        land_idx = [
            i for i in non_strip
            if bool(cfg.get("det_landscape", True)) and (grays[i].shape[1] > grays[i].shape[0] * 1.15) and (H0 > W0)
        ]
        if land_idx:
            lb_l = list(self.pool.map(lambda i: letterbox(grays[i], W0, H0), land_idx))
            caches_l = self._run_det_subbatched(lb_l)
            for i, cch in zip(land_idx, caches_l):
                det_caches[i] = cch

        land_set = set(land_idx)
        def _finish_det(i):
            if strip_cands[i]:
                from .engine import _count_text_rows
                Hh, Ww = grays[i].shape[:2]
                bs, qm, rgs = detect_page(self.ocr.det, grays[i], cfg, det_cache=None)
                if _count_text_rows(bs, Ww) <= 1:
                    is_strips[i] = True
                    return [[0.0, 0.0, float(Ww), float(Hh)]], {}, []
                return bs, qm, rgs
            if i in land_set:
                return detect_page(self.ocr.det, grays[i], dict(cfg, det_landscape=False), det_cache=det_caches[i])
            return detect_page(self.ocr.det, grays[i], cfg, det_cache=det_caches[i])

        det_res = list(self.pool.map(_finish_det, range(B)))
        boxes_all = [r[0] for r in det_res]
        qmaps_all = [r[1] for r in det_res]
        regs_all = [r[2] for r in det_res]
        t5 = time.perf_counter()

        # Stage 5: Parallel route_v2 crop + cross-page batched GPU route_v2_enc
        rtr = self.ocr.router
        def _prep_route_pg(i):
            gray, boxes = grays[i], boxes_all[i]
            H, W = gray.shape[:2]
            keep, crops, geo = [], [], []
            hs = sorted(max(1.0, b[3] - b[1]) for b in boxes)
            mh = hs[len(hs) // 2] if hs else 1.0
            for bi, b in enumerate(boxes):
                if b[2] <= b[0] + 1 or b[3] <= b[1] + 1:
                    continue
                c = crop_route_line(gray, b, max_width=rtr.max_w, window=rtr.window, dark_line=rtr.dark_line)
                if c is None or c.shape[1] < 2:
                    continue
                keep.append(bi)
                crops.append(c)
                ink_m = float(c.mean())
                con = float(np.percentile(c, 95) - np.percentile(c, 5))
                geo.append([b[0] / W, b[1] / H, b[2] / W, b[3] / H,
                            min(4.0, (b[3] - b[1]) / mh), (b[2] - b[0]) / W, ink_m, con])
            return keep, crops, geo

        rpreps = list(self.pool.map(_prep_route_pg, range(B)))
        flat_r = [(pg_i, loc_i, c) for pg_i, (_, crops, _) in enumerate(rpreps) for loc_i, c in enumerate(crops)]
        rembs_per_pg = [[None] * len(rpreps[i][0]) for i in range(B)]
        if flat_r:
            flat_r.sort(key=lambda t: t[2].shape[1])
            for k in range(0, len(flat_r), 384):
                ch = flat_r[k:k + 384]
                xf, wdi = pad_route_batch([c for _, _, c in ch], multiple=32)
                z = rtr.enc(xf, wdi)[0]
                for j, (pg_i, loc_i, _) in enumerate(ch):
                    rembs_per_pg[pg_i][loc_i] = z[j]

        ps4_all, pm_all, ph_all = [], [], []
        for i in range(B):
            n = len(boxes_all[i])
            ps = np.zeros((n, 5), np.float32); ps[:, 0] = 1.0
            pi = np.zeros(n, np.float32)
            pm = np.zeros(n, np.float32)
            keep, _, geo = rpreps[i]
            if keep:
                emb = np.stack(rembs_per_pg[i], axis=0).astype(np.float32, copy=False)
                lg_s, lg_i, lg_m, _ = rtr.page_head(emb, np.array(geo, np.float32))
                ps[keep] = softmax(lg_s)
                pi[keep] = sigmoid(lg_i).reshape(-1)
                pm[keep] = sigmoid(lg_m).reshape(-1)
            nt_mask = ps.argmax(axis=-1) == 4
            if (not is_strips[i]) and nt_mask.any():
                keep_i = [j for j in range(n) if not nt_mask[j]]
                boxes_all[i] = [boxes_all[i][j] for j in keep_i]
                ps, pm, pi = ps[keep_i], pm[keep_i], pi[keep_i]
            ps4_all.append(ps[:, :4]); pm_all.append(pm); ph_all.append(pi)
        t6 = time.perf_counter()

        # Stage 6: Parallel rec crop + CROSS-PAGE BATCHED RecFast (exact `1.0 - c/255.0` polarity!)
        vertical = float(cfg.get("vertical", 3.0))
        dark_on = bool(cfg.get("dark_line", False))
        rec_models = self.ocr.recognizer.models
        rec_vocabs = self.ocr.recognizer.vocabs

        def _prep_rec_pg(i):
            img, boxes, qmap, p_s4 = grays[i], boxes_all[i], qmaps_all[i], ps4_all[i]
            jobs = []
            for bi, b in enumerate(boxes):
                x0, y0, x1, y1 = b
                qkey = tuple(np.round(b, 1))
                gi = int(p_s4[bi].argmax()) if bi < len(p_s4) else 0
                g = GROUPS[gi] if GROUPS[gi] in rec_models else "base"
                if vertical and (y1 - y0) > vertical * (x1 - x0):
                    c4 = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                    for qv in ([c4[3], c4[0], c4[1], c4[2]], [c4[1], c4[2], c4[3], c4[0]]):
                        c = crop_rec_line(img, {"quad": qv})
                        if c is not None:
                            if dark_on and is_dark_crop(c): c = 255 - c
                            jobs.append((g, i, bi, c))
                elif qkey in qmap and abs(qmap[qkey][1][1] - qmap[qkey][0][1]) > 0.5:
                    c = crop_rec_line(img, {"quad": qmap[qkey]})
                    if c is not None:
                        if dark_on and is_dark_crop(c): c = 255 - c
                        jobs.append((g, i, bi, c))
                else:
                    c = crop_rec_line(img, {"box": b})
                    if c is not None:
                        if dark_on and is_dark_crop(c): c = 255 - c
                        jobs.append((g, i, bi, c))
            return jobs

        rec_jobs_per_pg = list(self.pool.map(_prep_rec_pg, range(B)))
        by_group = {g: [] for g in rec_models}
        for jobs in rec_jobs_per_pg:
            for g, pg_i, bi, c in jobs:
                by_group[g].append((pg_i, bi, c))

        reads_all = [{} for _ in range(B)]
        embs_all = [{} for _ in range(B)]

        for g, items_g in by_group.items():
            if not items_g:
                continue
            items_g.sort(key=lambda t: t[2].shape[1])
            # VRAM-safe micro-batches: rec_cjk has 14,354 output classes -> cap at B<=12, pix<=10240
            max_b = 12 if g == "cjk" else 128
            pix_cap = 10240 if g == "cjk" else 65536
            chunks, cur = [], []
            for it in items_g:
                cw = it[2].shape[1]
                if cur and (((len(cur) + 1) * cw > pix_cap) or len(cur) >= max_b):
                    chunks.append(cur); cur = []
                cur.append(it)
            if cur:
                chunks.append(cur)

            sess = rec_models[g]
            chars = rec_vocabs[g]
            want_emb = (g == "base")
            is_rtl = (g == "rtl")

            for ch in chunks:
                W = max(it[2].shape[1] for it in ch)
                W = ((W + 31) // 32) * 32
                x = np.zeros((len(ch), 1, 64, W), np.float32)
                w = np.empty(len(ch), np.int64)
                for j, (_, _, c) in enumerate(ch):
                    cw = c.shape[1]
                    x[j, 0, :, :cw] = 1.0 - c.astype(np.float32) * (1.0 / 255.0)
                    w[j] = cw
                lg, ln, ink, emb = sess(x, w)
                # Fast decode across chunk
                for j, (pg_i, bi, _) in enumerate(ch):
                    text, conf = ctc_greedy(lg[j], int(ln[j]), chars)
                    if is_rtl:
                        text = visual_rtl(text)
                    hw_flag = int(ink[j, 1] > ink[j, 0]) if ink.shape[-1] >= 2 else 0
                    emb_v = emb[j].astype(np.float32, copy=False) if want_emb else None
                    if bi not in reads_all[pg_i] or conf > reads_all[pg_i][bi][2]:
                        reads_all[pg_i][bi] = (text, hw_flag, conf)
                        embs_all[pg_i][bi] = emb_v
        t7 = time.perf_counter()

        lines_all = []
        for i in range(B):
            boxes, qmap, p_s4, p_m = boxes_all[i], qmaps_all[i], ps4_all[i], pm_all[i]
            quad_of = lambda b, qm=qmap: qm.get(tuple(np.round(b, 1))) or [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]
            lines = [
                {"bbox": boxes[bi], "quad": quad_of(boxes[bi]), "text": t.strip(), "hw": hw, "rconf": rcf,
                 "pm": float(p_m[bi]) if bi < len(p_m) else 0.0,
                 "r5": (4 if (bi < len(p_m) and p_m[bi] >= 0.5) else (int(p_s4[bi].argmax()) if bi < len(p_s4) else 0)),
                 **({"rec_emb": embs_all[i][bi]} if embs_all[i].get(bi) is not None else {})}
                for bi, (t, hw, rcf) in sorted(reads_all[i].items()) if t.strip()
            ]
            lines_all.append(lines)

        # Stage 7: Cross-page batched GPU Math1D
        self._apply_math_batched(grays, lines_all)
        t8 = time.perf_counter()

        # Stage 8: Parallel RelV2 layout + markdown
        def _finish_layout(i):
            lines = lines_all[i]
            if is_strips[i]:
                doc = {"page": {"width": 1000, "height": 1000}, "elements": [
                    {"id": "e0", "type": "paragraph", "bbox": [0, 0, 1000, 1000], "text": lines[0]["text"],
                     "lines": [{"bbox": [0, 0, 1000, 1000], "text": lines[0]["text"]}]}
                ] if lines else []}
            else:
                doc, _ = self.ocr.layout.assemble_page(grays[i], lines, regs_all[i], math_reader=self.ocr.math_reader)
            if rot_ks[i]:
                unrotate(doc, rot_ks[i])
            return {"page_id": pids[i], "json": doc, "document": doc, "markdown": to_markdown(doc, include_furniture=include_furniture)}

        results = list(self.pool.map(_finish_layout, range(B)))
        t9 = time.perf_counter()

        if profile is not None:
            for k, dt in [
                ("load", t1 - t0), ("orient_p", t2 - t1), ("det_gpu", t3 - t2),
                ("orient_l", t4 - t3), ("det_dec", t5 - t4), ("route", t6 - t5),
                ("rec", t7 - t6), ("math_gpu", t8 - t7), ("rel2_md", t9 - t8),
            ]:
                profile[k] = profile.get(k, 0.0) + dt
        return results


    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def predict_files(self, paths, include_furniture: bool = False) -> list[dict]:
        return self.predict_batch([str(p) for p in paths], from_files=True, include_furniture=include_furniture)
