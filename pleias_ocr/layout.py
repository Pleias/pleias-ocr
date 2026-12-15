"""Pure-ONNX/NumPy relational layout, reading order, table reconstruction (v2 + secfix), and Markdown."""
from __future__ import annotations

import math
import re
import zlib
from collections import Counter

import cv2
import numpy as np

from .runtime import OrtSession, sigmoid
from .rec import crop_rec_line
from .math1d import Math1DReader, line_crop as math_line_crop
from ._vendor import tablefmt as TF2
from ._vendor import markdown as MD

CLASSES = [
    "paragraph", "header", "heading", "title", "footer", "page_number", "field_label", "field_value",
    "table_cell", "table_header", "handwritten_note", "label", "other", "checkbox_label", "checkbox_box",
    "field_pair", "marginalia", "footnote", "caption", "catch_word", "signature_mark", "drop_capital",
    "advert", "noise", "equation",
]
CI = {c: i for i, c in enumerate(CLASSES)}
NB = 4096
MAXL = 2048
TYPE_MAP = {
    "title": "title", "heading": "heading", "header": "header", "footer": "footer",
    "page_number": "page_number", "handwritten_note": "handwritten_note", "label": "label",
    "other": "other", "footnote": "footnote", "caption": "caption", "marginalia": "marginalia",
    "equation": "equation",
}
_FURN_IDS = {CI[k] for k in ("header", "footer", "page_number")}
_SEP = "\x1f"


def union_boxes(bs: list[list[float]]) -> list[float]:
    return [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]


def inside(a: list[float], b: list[float], frac: float = 0.6) -> bool:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    return (iw * ih) / area >= frac


def rule_maps(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b = cv2.adaptiveThreshold(img, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    h, w = b.shape
    hr = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // 40), 1)))
    vr = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, h // 40))))
    return hr, vr


def rule_feats(lines: list[dict], maps: tuple[np.ndarray, np.ndarray] | None) -> list[list[float]]:
    if maps is None:
        return [[0.0] * 8 for _ in lines]
    hr, vr = maps
    Hm, Wm = hr.shape
    out = []
    for l in lines:
        x0, y0, x1, y1 = [int(v) for v in l["bbox"]]
        x0, x1 = max(0, min(Wm - 1, x0)), max(1, min(Wm, x1))
        y0, y1 = max(0, min(Hm - 1, y0)), max(1, min(Hm, y1))
        h = max(2, y1 - y0)
        f = []
        for k in (0.8, 2.0):
            d = int(k * h)
            for a, z in ((max(0, y0 - d), y0), (y1, min(Hm, y1 + d))):
                f.append(float(hr[a:z, x0:x1].max(0).mean()) if z > a and x1 > x0 else 0.0)
            for a, z in ((max(0, x0 - d), x0), (x1, min(Wm, x1 + d))):
                f.append(float(vr[y0:y1, a:z].max(1).mean()) if z > a and y1 > y0 else 0.0)
        out.append(f)
    return out


def base_feats(lines: list[dict], W: int, H: int) -> tuple[list[list[float]], list[list[int]]]:
    hs = [l["bbox"][3] - l["bbox"][1] for l in lines]
    mh = float(np.median(hs)) if hs else 1.0
    F_, G = [], []
    for l in lines:
        x0, y0, x1, y1 = l["bbox"]
        t = l["text"].replace(_SEP, " ").strip()
        n = max(1, len(t))
        F_.append([
            x0 / W, y0 / H, x1 / W, y1 / H, (x0 + x1) / 2 / W, (y0 + y1) / 2 / H,
            math.log(max(1.0, y1 - y0) / mh), math.log(max(1.0, x1 - x0) / max(1.0, y1 - y0)) / 4.0,
            (x1 - x0) / W, (y1 - y0) / H * 10.0, math.log(n) / 5.0,
            sum(c.isdigit() for c in t) / n, float(bool(re.match(r"^[-•·*–—▪◦●□☐]", t))),
            float(t.endswith("-")), float(t[-1:] in ".!?"), float(t[:1].isupper()),
            float(t.endswith(":")), sum(c.isupper() for c in t) / n,
        ])
        s = f"^{t.lower()}$"
        G.append([zlib.crc32(s[i:i + 3].encode()) % NB for i in range(max(1, len(s) - 2))][:64])
    return F_, G


def vis_feats(img: np.ndarray, lines: list[dict]) -> list[list[float]]:
    out = []
    for l in lines:
        c = crop_rec_line(img, {"box": l["bbox"]}, H=64, max_w=512)
        if c is None or c.size < 16:
            out.append([0.0] * 8)
            continue
        lo, med, hi = np.percentile(c, (2, 50, 98))
        dark = bool(hi - med > 2 * (med - lo) + 8)
        cn = (255 - c) if dark else c
        lo2, _, hi2 = np.percentile(cn, (2, 50, 98))
        contrast = float((hi2 - lo2) / 255.0)
        ink = 1.0 - cn.astype(np.float32) / 255.0
        ink_mean = float(ink.mean())
        ink_p90 = float(np.percentile(ink, 90))
        mask = ink > 0.25
        stroke_w = float(ink[mask].mean()) if mask.any() else 0.0
        row_ink = ink.mean(axis=1)
        tot_r = float(row_ink.sum())
        if tot_r > 1e-4:
            cdf = np.cumsum(row_ink) / tot_r
            v_ext = (float(np.searchsorted(cdf, 0.95)) - float(np.searchsorted(cdf, 0.05))) / 64.0
        else:
            v_ext = 0.0
        h3 = max(1, cn.shape[0] // 3)
        tb_diff = float(ink[:h3].mean() - ink[2 * h3:].mean())
        h_fill = float((ink.max(axis=0) > 0.20).mean())
        out.append([float(dark), ink_mean, contrast, ink_p90, stroke_w, v_ext, tb_diff, h_fill])
    return out


def chain(succ: np.ndarray, start: np.ndarray, n: int) -> list[int]:
    used = np.zeros(n, dtype=bool)
    order = []
    while len(order) < n:
        cur = int(np.where(used, -1e9, start).argmax())
        while not used[cur]:
            used[cur] = True
            order.append(cur)
            row = np.where(used, -1e9, succ[cur, :n])
            if len(order) == n or succ[cur, n] > row.max():
                break
            cur = int(row.argmax())
    return order


def chain_comp(succ: np.ndarray, start: np.ndarray, boxes: list[list[float]], n: int) -> list[int]:
    used = np.zeros(n, dtype=bool)
    flows = []
    while int(used.sum()) < n:
        st_m = np.where(used, -1e9, start)
        cur = int(st_m.argmax())
        fl = []
        while not used[cur]:
            used[cur] = True
            fl.append(cur)
            row = np.where(used, -1e9, succ[cur, :n])
            if int(used.sum()) == n or succ[cur, n] > row.max():
                break
            cur = int(row.argmax())
        flows.append(fl)
    ws = sorted(b[2] - b[0] for b in boxes)
    colw = max(ws[int(len(ws) * 0.8)], 1.0)
    key = lambda fl: (int((min(boxes[i][0] for i in fl[:3]) + colw * 0.25) // colw), boxes[fl[0]][1])
    return [i for fl in sorted(flows, key=key) for i in fl]


def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=-1, keepdims=True)
    y = x - m
    return y - np.log(np.exp(y).sum(axis=-1, keepdims=True))


def log_hinge_jml(succ: np.ndarray, start: np.ndarray, before: np.ndarray, n: int) -> list[int]:
    """Log-compressed hinge log-odds violation joint ML (zero-hyperparam reading-order decoder)."""
    if n <= 1:
        return list(range(n))
    bf = before[:n, :n].astype(np.float64)
    np.fill_diagonal(bf, 0.0)
    viol = np.maximum(0.0, -bf)
    np.fill_diagonal(viol, 0.0)
    rem = viol.sum(axis=1)
    l_start = _log_softmax(start[:n].astype(np.float64))
    l_succ = _log_softmax(succ[:n, :n + 1].astype(np.float64))
    used = np.zeros(n, dtype=bool)
    order: list[int] = []
    cur = int(np.argmax(l_start - np.log1p(np.maximum(0.0, rem))))
    for _ in range(n):
        order.append(cur)
        used[cur] = True
        if len(order) == n:
            break
        rem -= viol[:, cur]
        pen = -np.log1p(np.maximum(0.0, rem))
        step_ll = np.maximum(l_succ[cur, :n], l_succ[cur, n] + l_start)
        cur = int(np.argmax(np.where(used, -1e18, step_ll + pen)))
    return order


def chain_before(succ: np.ndarray, start: np.ndarray, before: np.ndarray, n: int) -> list[int]:
    """Learned reading order: extract successor chains and merge them by maximum pairwise agreement under `before`."""
    used = np.zeros(n, dtype=bool)
    flows = []
    while int(used.sum()) < n:
        cur = int(np.where(used, -1e9, start).argmax())
        fl = []
        while not used[cur]:
            used[cur] = True
            fl.append(cur)
            row = np.where(used, -1e9, succ[cur, :n])
            if int(used.sum()) == n or succ[cur, n] > row.max():
                break
            cur = int(row.argmax())
        flows.append(fl)
    if len(flows) <= 1:
        return [i for fl in flows for i in fl]
    pb = sigmoid(before[:n, :n]).astype(np.float64)
    np.fill_diagonal(pb, 0.0)
    # Start from the longest chain, then insert each remaining chain at its exact
    # maximum-agreement position under the learned pairwise `before` matrix.
    # Avoids short orphan flows (e.g. a single table header cell) outranking the
    # mean Borda score of a full-page chain and dragging their whole group to top.
    flows.sort(key=len, reverse=True)
    order = list(flows[0])
    for fl in flows[1:]:
        fl_arr = np.asarray(fl, dtype=np.intp)
        ord_arr = np.asarray(order, dtype=np.intp)
        diff = pb[np.ix_(ord_arr, fl_arr)].sum(axis=1) - pb[np.ix_(fl_arr, ord_arr)].sum(axis=0)
        k = int(np.argmax(np.concatenate(([0.0], np.cumsum(diff)))))
        order[k:k] = fl
    return order


def groups(same: np.ndarray, n: int, thr: float = 0.0) -> list[int]:
    p = list(range(n))
    def find(i: int) -> int:
        while p[i] != i:
            p[i] = p[p[i]]
            i = p[i]
        return i
    s = 0.5 * (same[:n, :n] + same[:n, :n].T)
    for i, j in np.argwhere(np.triu(s > thr, 1)):
        p[find(int(i))] = find(int(j))
    return [find(i) for i in range(n)]


def strict_groups(prob: list[list[float]], idx: list[int], key) -> dict[int, int]:
    gs: list[list[int]] = []
    for i in sorted(idx, key=key):
        best, bg = 0.5, None
        for g_ in gs:
            m = sum(prob[i][j] for j in g_) / len(g_)
            if m > best:
                best, bg = m, g_
        if bg is not None:
            bg.append(i)
        else:
            gs.append([i])
    return {i: k for k, g_ in enumerate(gs) for i in g_}




class RelV2Layout:
    """Pure-ONNX/NumPy RelV2 layout + reading order + table v2 (secfix) assembler."""

    def __init__(self, rel_sess: OrtSession, gemb_path: str, cfg: dict):
        self.sess = rel_sess
        self.gemb = np.load(gemb_path).astype(np.float32, copy=False)
        self.cfg = cfg

    def assemble_page(self, img: np.ndarray, lines: list[dict], regs: list[dict],
                      math_reader: Math1DReader | None = None, hw_page: bool = False) -> tuple[dict, int]:
        Hh, Ww = img.shape[:2]
        g1000 = lambda b: [int(round(b[0] * 1000 / Ww)), int(round(b[1] * 1000 / Hh)),
                           int(round(b[2] * 1000 / Ww)), int(round(b[3] * 1000 / Hh))]
        cfg = self.cfg
        n_ml_delta = 0
        doc = {"page": {"width": 1000, "height": 1000}, "elements": []}

        n_trunc_maxl = 0
        n_rel2_noise = 0
        if lines:
            S_ = sorted(range(len(lines)), key=lambda i: (round((lines[i]["bbox"][1] + lines[i]["bbox"][3]) / 2 / 8), lines[i]["bbox"][0]))
            n_trunc_maxl = max(0, len(S_) - MAXL)
            lines = [lines[i] for i in S_][:MAXL]
            n = len(lines)
            fl = [{**l, "text": l["gtext"]} if "gtext" in l else l for l in lines]
            f_base, g_bags = base_feats(fl, Ww, Hh)
            rmaps = rule_maps(img)
            hr_map = rmaps[0]
            f_rule = rule_feats(fl, rmaps)
            f_vis = vis_feats(img, fl)
            f_arr = np.array([a + b + c for a, b, c in zip(f_base, f_rule, f_vis)], np.float32)[None]
            ge = np.zeros((1, n, self.gemb.shape[1]), np.float32)
            for i, bag in enumerate(g_bags):
                if bag:
                    ge[0, i] = self.gemb[bag].mean(axis=0)
            emb_dim = int(cfg.get("rel_emb_dim", 128))
            e_arr = np.zeros((1, n, emb_dim), np.float32)
            h_arr = np.zeros((1, n), np.float32)
            for i, l in enumerate(lines):
                ev = l.get("rec_emb")
                if ev is not None and len(ev) == emb_dim:
                    e_arr[0, i] = ev
                    h_arr[0, i] = 1.0

            outs = self.sess(f_arr, ge, e_arr, h_arr)
            sl0, st0, sa0, ce0, cl0, ro0, co0 = [o[0] for o in outs[:7]]
            bf0 = outs[7][0] if len(outs) >= 10 else None
            cs0 = outs[8][0].argmax(axis=-1).tolist() if len(outs) >= 10 else None
            rs0 = outs[9][0].argmax(axis=-1).tolist() if len(outs) >= 10 else None

            cls_l = cl0.argmax(axis=-1).tolist()
            if hw_page and all("ho" in l for l in lines):
                order = sorted(range(n), key=lambda i: lines[i]["ho"])
            elif bf0 is not None and cfg.get("rel_before", True):
                if cfg.get("rel_decoder", "log_hjml") == "log_hjml":
                    order = log_hinge_jml(sl0, st0, bf0, n)
                else:
                    order = chain_before(sl0, st0, bf0, n)
            else:
                order = chain_comp(sl0, st0, [l["bbox"] for l in lines], n) if cfg.get("rel_comp", True) else chain(sl0, st0, n)
            grp = groups(sa0, n, 0.0)
            rowp = sigmoid(ro0).tolist()
            colp = sigmoid(co0).tolist()
            cep = sigmoid(ce0)
            rop, cop = sigmoid(ro0), sigmoid(co0)
            cg_mat = np.minimum(0.5 * (cep + cep.T), np.minimum(0.5 * (rop + rop.T), 0.5 * (cop + cop.T))).tolist()
            cg_map = strict_groups(cg_mat, list(range(n)), lambda i: (lines[i]["bbox"][1], lines[i]["bbox"][0]))
            cellg = [cg_map[i] for i in range(n)]


            # Math continuation pass (max 3 hops)
            if cfg.get("fl_cont", True) and math_reader is not None:
                rank = {i: k for k, i in enumerate(order)}
                seqs: dict = {}
                for i in sorted(range(n), key=lambda i: rank.get(i, n)):
                    if CLASSES[cls_l[i]] not in ("table_cell", "table_header"):
                        seqs.setdefault(grp[i], []).append(i)
                par = lambda i: (int(bool(lines[i].get("fl_cont"))) + len(re.findall(r"\$\$|\$", lines[i]["text"]))) % 2
                for _ in range(3):
                    todo = [c for sq in seqs.values() for pv, c in zip(sq, sq[1:])
                            if lines[c].get("src") == "fl" and lines[pv].get("src") == "fl"
                            and par(pv) == 1 and not lines[c].get("fl_cont")]
                    if not todo:
                        break
                    crops = [math_line_crop(img, [v for pt in lines[i]["quad"] for v in pt] if lines[i].get("quad") else lines[i]["bbox"], math_reader.mcfg)
                             for i in todo]
                    for i, (t, _) in zip(todo, math_reader.read_crops(crops, force=True)):
                        lines[i]["text"] = t
                        lines[i]["fl_cont"] = True

            # Assemble elements
            by: dict = {}
            for i in order:
                if CLASSES[cls_l[i]] == "noise":
                    n_rel2_noise += 1
                    continue
                by.setdefault(grp[i], []).append(i)
            els = []
            for k, idx in enumerate(by.values()):
                cl_name = Counter(CLASSES[cls_l[i]] for i in idx).most_common(1)[0][0]
                txt = lambda ii: "\n".join(lines[i]["text"] for i in ii)
                ink = "handwritten" if all(lines[i]["hw"] for i in idx) else "mixed" if any(lines[i]["hw"] for i in idx) else "printed"
                e = {"id": f"e{k}", "bbox": g1000(union_boxes([lines[i]["bbox"] for i in idx])), "ink": ink}
                if cl_name in ("field_label", "field_value"):
                    lab = [i for i in idx if CLASSES[cls_l[i]] == "field_label"]
                    val = [i for i in idx if CLASSES[cls_l[i]] != "field_label"]
                    e.update(type="field", label=txt(lab), value=txt(val), text=f"{txt(lab)}: {txt(val)}" if lab else txt(val))
                    if val:
                        e["value_bbox"] = g1000(union_boxes([lines[i]["bbox"] for i in val]))
                elif cl_name in ("table_cell", "table_header"):
                    t_rowg = strict_groups(rowp, idx, lambda i: (lines[i]["bbox"][1], lines[i]["bbox"][0]))
                    t_colg = strict_groups(colp, idx, lambda i: (lines[i]["bbox"][0], lines[i]["bbox"][1]))
                    lv = {i: {"bbox": lines[i]["bbox"], "text": "" if lines[i].get("box") else lines[i]["text"]} for i in idx}
                    cg = {i: cellg[i] for i in idx}
                    rowg_mut = t_rowg
                    t2 = TF2.build(
                        lv, idx, rowg_mut, t_colg, cg, lambda i: CLASSES[cls_l[i]] == "table_header", hr_map=hr_map,
                        cspan_pred=({i: cs0[i] for i in idx} if (cs0 is not None and cfg.get("rel_spans", True)) else None),
                        rspan_pred=({i: rs0[i] for i in idx} if (rs0 is not None and cfg.get("rel_spans", True)) else None),
                    )
                    lid = {i: k_ for k_, i in enumerate([i for i in idx if not lines[i].get("box")])}
                    out_cells = [
                        {"row": c["row"], "col": c["col"], "row_span": c["row_span"], "col_span": c["col_span"],
                         "text": c["text"], "lines": [lid[i] for i in c["lines"] if i in lid],
                         "bbox": g1000(c["bbox_px"]) if c["bbox_px"] else None,
                         "is_header": c["is_header"], "empty": c["empty"]}
                        for c in t2["cells"]
                    ]
                    e.update(type="table", text=txt([i for i in idx if not lines[i].get("box")]),
                             cells=out_cells, n_rows=t2["n_rows"], n_cols=t2["n_cols"],
                             header_rows=t2["header_rows"], has_header_row=t2["header_rows"] > 0, grid_ok=t2["grid_ok"])
                else:
                    e.update(type=TYPE_MAP.get(cl_name, "paragraph"), text=txt(idx),
                             lines=[{"bbox": g1000(lines[i]["bbox"]),
                                     "quad": [[int(round(px * 1000 / Ww)), int(round(py * 1000 / Hh))] for px, py in lines[i]["quad"]],
                                     "text": lines[i]["text"], "src": lines[i].get("src", "rec"), **({"cont": True} if lines[i].get("fl_cont") else {})} for i in idx])
                els.append(e)
            doc["elements"] = els

        # Insert non-text region objects (image, signature, stamp, barcode, qr_code)
        extra = [
            {"id": f"r{k}", "type": r["cls"], "bbox": g1000(r["bbox"]), "text": "",
             "ink": "handwritten" if r["cls"] == "signature" else "printed"}
            for k, r in enumerate(x for x in regs if x["cls"] in ("image", "signature", "barcode", "qr_code"))
        ]
        els = list(doc["elements"])
        for ex in sorted(extra, key=lambda e: (e["bbox"][1], e["bbox"][0])):
            pos = next((i for i, x in enumerate(els) if x["bbox"][1] > ex["bbox"][1] + 5), len(els))
            els.insert(pos, ex)
        # Scrub _SEP
        for e in els:
            for k in ("text", "label", "value"):
                if k in e and isinstance(e[k], str) and _SEP in e[k]:
                    e[k] = e[k].replace(_SEP, " ")
        doc["elements"] = els
        doc["page"]["audit"] = {"rel2_noise_dropped": n_rel2_noise, "truncated_maxl": n_trunc_maxl}
        return doc, n_ml_delta


def to_markdown(doc: dict, include_furniture: bool = False) -> str:
    return MD.to_md(doc, include_furniture=include_furniture)
