"""Table output format v2 (synth/TABLE_OUTPUT_FORMAT.md §2 / §4, ocr-d7 18/11/2026): a full R x C grid from the rel2 groups.

Pure python (no torch): imported by predict_modular_v59.py (--table-format v2) and by the oracle check (tfmt/oracle.py).
Input: table lines (page px bbox, text, header flag), their row group, column group and cell group.
1. Rows = row groups ordered by top y, columns = column groups ordered by left x (bands).
2. A cell (cell group) occupies the hull of its lines' bands. Overlaps (two cells on one position) are resolved by keeping
   the first-placed cell (fewest positions first) on its free positions; a cell left with none is merged into the occupant.
3. Extension over free neighbouring bands: the cell covers >= 60 % of the band, or the cell sticks out of its own band
   (spanner) and the extension brings the span centre closer to the cell centre (centred spanning header / rowspan label).
   In the header block a free position under a header cell extends that cell down (top-aligned rowspan heads).
4. Uncovered positions become empty cells; rows / columns with no anchored cell are collapsed; header_rows = leading rows
   whose cells are mostly table_header; grid_ok = exact single cover.
"""
import os
from statistics import median

EXT = 0.6
BAND_ROWS = False
                     # (OmniDocBench GT: 153 such rows written colspan-full vs 100 written label + empty cells)
FUSE = False
STUB_DOWN = False


def _split(idx, key, other, lines, cellg, axis):
    """Split a row (axis 1) / column (axis 0) group holding two different cells that share an other-axis group and are
    disjoint along this axis (stacked header cells pulled into one row group by a rowspan head): sub-bands from the
    stacked cells' intervals, every cell of the group to the sub-band holding its start."""
    lo_i, hi_i = (1, 3) if axis == 1 else (0, 2)
    new = dict(enumerate(key)) if isinstance(key, list) else dict(key)
    for g in set(key[i] for i in idx):
        mem = [i for i in idx if key[i] == g]
        cb = {}
        for i in mem:
            b = lines[i]["bbox"]; c = cb.setdefault(cellg[i], [b[lo_i], b[hi_i], set(), []])
            c[0], c[1] = min(c[0], b[lo_i]), max(c[1], b[hi_i]); c[2].add(other[i]); c[3].append(i)
        ks = list(cb)
        st = set()
        for a in range(len(ks)):
            for b in range(a + 1, len(ks)):
                A, Bc = cb[ks[a]], cb[ks[b]]
                if A[2] & Bc[2] and min(A[1], Bc[1]) - max(A[0], Bc[0]) < .3 * min(A[1] - A[0], Bc[1] - Bc[0]):   # disjoint (30 % slack)
                    st |= {ks[a], ks[b]}
        if not st:
            continue
        sub = []
        for lo, hi in sorted((cb[k][0], cb[k][1]) for k in st):
            if sub and sub[-1][1] - lo >= .3 * min(hi - lo, sub[-1][1] - sub[-1][0]):
                sub[-1][1] = max(sub[-1][1], hi)
            else:
                sub.append([lo, hi])
        if len(sub) < 2:
            continue
        for k, (lo, hi, _, ii) in cb.items():
            p = lo + min(hi - lo, sub[0][1] - sub[0][0]) * .25
            j = min(range(len(sub)), key=lambda j: 0 if sub[j][0] <= p <= sub[j][1] else min(abs(p - sub[j][0]), abs(p - sub[j][1])))
            for i in ii:
                new[i] = (g, j)
    return new


def _pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, max(0, int(round(q * (len(v) - 1)))))]


def _text(lines, mem):
    """Lines of one cell → visual lines (vertical overlap > 50 %) joined by space, visual lines by \\n."""
    ls = sorted(mem, key=lambda i: ((lines[i]["bbox"][1] + lines[i]["bbox"][3]) / 2, lines[i]["bbox"][0]))
    vis = []
    for i in ls:
        b = lines[i]["bbox"]
        if vis:
            v = vis[-1]; y0, y1 = max(b[1], v[1]), min(b[3], v[2])
            if y1 - y0 > .5 * max(1, min(b[3] - b[1], v[2] - v[1])):
                v[0].append(i); v[1], v[2] = min(v[1], b[1]), max(v[2], b[3]); continue
        vis.append([[i], b[1], b[3]])
    out = []
    for v, _, _ in vis:
        t = " ".join(str(lines[i].get("text") or "").strip() for i in sorted(v, key=lambda i: lines[i]["bbox"][0]))
        t = " ".join(t.split())
        if t:
            out.append(t)
    return "\n".join(out)


def _dissolve(idx, key, lines, cellg, axis):
    """A row / column group of at most 2 cells whose every cell is centred inside the core extent of
    another group of >= 3 cells (median start / end; a spanning header or a centred rowspan label made its own group) joins that group."""
    lo_i, hi_i = (1, 3) if axis == 1 else (0, 2)
    cells = {}
    for i in idx:
        b = lines[i]["bbox"]; c = cells.setdefault((key[i], cellg[i]), [b[lo_i], b[hi_i], []])
        c[0], c[1] = min(c[0], b[lo_i]), max(c[1], b[hi_i]); c[2].append(i)
    byg = {}
    for (g, _), c in cells.items():
        byg.setdefault(g, []).append(c)
    core = {g: (median([c[0] for c in cs]), median([c[1] for c in cs])) for g, cs in byg.items() if len(cs) >= 3}
    new = dict(enumerate(key)) if isinstance(key, list) else dict(key)
    for g, cs in byg.items():
        if len(cs) > 2:
            continue
        tgt = []
        for c in cs:
            m = (c[0] + c[1]) / 2
            t = [h for h, (a, b) in core.items() if h != g and a <= m <= b]
            if not t:
                break
            tgt.append((c, t[0]))
        else:
            for c, t in tgt:
                for i in c[2]:
                    new[i] = t
    return new


def _fuse(idx, key, other, lines, axis, ov=.4):
    """Merge groups along one axis (axis 0: column groups) that never share an other-axis group and whose hulls overlap by
    >= ov of the narrower one; neighbours in hull order, repeated until stable."""
    lo_i, hi_i = (0, 2) if axis == 0 else (1, 3)
    new = dict(enumerate(key)) if isinstance(key, list) else dict(key)
    while True:
        gs = {}
        for i in idx:
            b = lines[i]["bbox"]; g = gs.setdefault(new[i], [b[lo_i], b[hi_i], set()])
            g[0], g[1] = min(g[0], b[lo_i]), max(g[1], b[hi_i]); g[2].add(other[i])
        ks = sorted(gs, key=lambda g: gs[g][0])
        best = None
        for a in range(len(ks)):
            for b in range(a + 1, len(ks)):
                A, Bg = gs[ks[a]], gs[ks[b]]
                if Bg[0] >= A[1]:
                    break
                o = min(A[1], Bg[1]) - max(A[0], Bg[0])
                if not (A[2] & Bg[2]) and o >= ov * max(1e-6, min(A[1] - A[0], Bg[1] - Bg[0])):
                    best = (ks[a], ks[b]); break
            if best:
                break
        if not best:
            return new
        for i in idx:
            if new[i] == best[1]:
                new[i] = best[0]


def _deskew(lines, idx, rowg):
    """Small rotation (camera capture): median slope of same-row line pairs; boxes moved to the deskewed frame."""
    B = lambda i: lines[i]["bbox"]  # noqa: E731
    lh = median([B(i)[3] - B(i)[1] for i in idx]) or 1.0
    sl = []                                                 # per row group with >= 3 lines: least-squares slope of centres
    by = {}
    for i in idx:
        by.setdefault(rowg[i], []).append(i)
    for mem in by.values():
        if len(mem) < 3:
            continue
        xs = [(B(i)[0] + B(i)[2]) / 2 for i in mem]; ys = [(B(i)[1] + B(i)[3]) / 2 for i in mem]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys); vx = sum((x - mx) ** 2 for x in xs)
        if vx > (2 * lh) ** 2 * len(xs):
            sl.append(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / vx)
    if len(sl) < 3:
        return lines
    s = median(sl)
    if abs(s) < .01 or sum(abs(v - s) < max(.01, .3 * abs(s)) for v in sl) < .6 * len(sl):   # not a consistent rotation
        return lines
    out = {}
    for i in idx:
        x0, y0, x1, y1 = B(i); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        dx, dy = s * cy, -s * cx
        out[i] = dict(lines[i], bbox=[x0 + dx, y0 + dy, x1 + dx, y1 + dy])
    return out


def _max_zero_run(arr, thr=0.35):
    mx = cur = 0
    for v in arr:
        if v <= thr:
            cur += 1
            if cur > mx: mx = cur
        else:
            cur = 0
    return mx

def _has_cmidrule(hr, x0, x1, y0, y1):
    if hr is None or y1 <= y0 or x1 <= x0: return False
    H, W = hr.shape
    ix0, ix1 = max(0, int(x0)), min(W, int(x1))
    iy0, iy1 = max(0, int(y0)), min(H, int(y1))
    if ix1 - ix0 < 4 or iy1 <= iy0: return False
    prof = hr[iy0:iy1, ix0:ix1].max(axis=0)
    return float(prof.mean()) >= 0.85 and _max_zero_run(prof, 0.35) <= 3

def _is_full_rule(hr, XE, NC, y0, y1):
    if hr is None or y1 <= y0 or NC < 2: return False
    H, W = hr.shape
    ix0 = max(0, int(XE[1][0]))
    ix1 = min(W, int(XE[NC - 1][1]))
    iy0, iy1 = max(0, int(y0)), min(H, int(y1))
    if ix1 - ix0 < 20 or iy1 <= iy0: return False
    prof = hr[iy0:iy1, ix0:ix1].max(axis=0)
    return float(prof.mean()) >= 0.92 and _max_zero_run(prof, 0.35) <= 4

def build(lines, idx, rowg, colg, cellg, is_head, hr_map=None, cspan_pred=None, rspan_pred=None):
    """lines: list of {bbox (px), text}; idx: table line indices; rowg / colg / cellg: index → group key;
    is_head: index → bool. Returns {n_rows, n_cols, header_rows, cells, grid_ok, n_overlap, n_ext}."""
    idx = list(idx)
    if not idx:
        return None
    orig = lines
    lines = _deskew(lines, idx, rowg)
    B = lambda i: lines[i]["bbox"]  # noqa: E731
    rowg = _split(idx, rowg, colg, lines, cellg, 1)
    colg = _split(idx, colg, rowg, lines, cellg, 0)
    rowg = _split(idx, rowg, colg, lines, cellg, 1)
    colg = _dissolve(idx, colg, lines, cellg, 0)
    if FUSE:
        colg = _fuse(idx, colg, rowg, lines, 0)
    rowg = _dissolve(idx, rowg, lines, cellg, 1)
    rk = sorted({rowg[i] for i in idx}, key=lambda g: min(B(i)[1] for i in idx if rowg[i] == g))
    ck = sorted({colg[i] for i in idx}, key=lambda g: min(B(i)[0] for i in idx if colg[i] == g))
    ri, ki = {g: k for k, g in enumerate(rk)}, {g: k for k, g in enumerate(ck)}
    NR, NC = len(rk), len(ck)
    lh = median([B(i)[3] - B(i)[1] for i in idx]) or 1.0
    tol = .15 * lh
    grp = {}
    for i in idx:
        grp.setdefault(cellg[i], []).append(i)
    cells = []
    for mem in grp.values():
        rs, cs = [ri[rowg[i]] for i in mem], [ki[colg[i]] for i in mem]
        box = [min(B(i)[0] for i in mem), min(B(i)[1] for i in mem), max(B(i)[2] for i in mem), max(B(i)[3] for i in mem)]
        cells.append({"mem": list(mem), "pos": {(ri[rowg[i]], ki[colg[i]]) for i in mem},
                      "r0": min(rs), "r1": max(rs), "c0": min(cs), "c1": max(cs), "box": box})
    # 2. primary placement, smallest first
    occ, n_ov = {}, 0
    placed = []
    for c in sorted(cells, key=lambda c: ((c["r1"] - c["r0"] + 1) * (c["c1"] - c["c0"] + 1), c["box"][1], c["box"][0])):
        rect = {(r, k) for r in range(c["r0"], c["r1"] + 1) for k in range(c["c0"], c["c1"] + 1)}
        if any(p in occ for p in rect):
            n_ov += 1
            free = [p for p in sorted(c["pos"]) if p not in occ]
            if not free:                                    # all its line positions taken: its lines join the occupant
                o = occ[min(c["pos"])]; o["mem"] += c["mem"]
                o["box"] = [min(o["box"][0], c["box"][0]), min(o["box"][1], c["box"][1]), max(o["box"][2], c["box"][2]), max(o["box"][3], c["box"][3])]
                continue
            r0, r1 = min(p[0] for p in free), max(p[0] for p in free); c0, c1 = min(p[1] for p in free), max(p[1] for p in free)
            rect = {(r, k) for r in range(r0, r1 + 1) for k in range(c0, c1 + 1)}
            if any(p in occ for p in rect):
                r0, c0 = free[0]; r1, c1 = r0, c0; rect = {free[0]}
            c.update(r0=r0, r1=r1, c0=c0, c1=c1)
        for p in rect:
            occ[p] = c
        placed.append(c)
    cells = placed

    # band extents from single-band cells, robust percentiles
    def extents(axis):
        n = NC if axis == 0 else NR
        a0, a1 = ("c0", "c1") if axis == 0 else ("r0", "r1")
        lo_i, hi_i = (0, 2) if axis == 0 else (1, 3)
        cen = {}
        for k in range(n):
            m = [c for c in cells if c[a0] == c[a1] == k] or [c for c in cells if c[a0] == k]
            cen[k] = median([(c["box"][lo_i] + c["box"][hi_i]) / 2 for c in m]) if m else None
        ext = {}
        for k in range(n):
            m = [c for c in cells if c[a0] == c[a1] == k]
            m2 = [c for c in m if not (cen.get(k + 1) is not None and c["box"][hi_i] > cen[k + 1]) and not (cen.get(k - 1) is not None and c["box"][lo_i] < cen[k - 1])]
            m = m2 or m or [c for c in cells if c[a0] == k]
            if not m:
                ext[k] = None; continue
            ext[k] = (_pct([c["box"][lo_i] for c in m], .2 if len(m) >= 5 else 0), _pct([c["box"][hi_i] for c in m], .8 if len(m) >= 5 else 1))
        for k in range(n):                                  # band with no own cell: between its neighbours
            if ext[k] is None:
                l = next((ext[j][1] for j in range(k - 1, -1, -1) if ext[j]), None); r = next((ext[j][0] for j in range(k + 1, n) if ext[j]), None)
                l = l if l is not None else (r - lh if r is not None else 0); r = r if r is not None else l + lh
                ext[k] = (l, max(r, l + 1))
        return ext
    XE, YE = extents(0), extents(1)

    def slots(E):                                           # cell slots: band text extents widened to the gutter midpoints
        n = len(E)
        return {k: ((E[k - 1][1] + E[k][0]) / 2 if k > 0 else E[k][0], (E[k][1] + E[k + 1][0]) / 2 if k + 1 < n else E[k][1]) for k in range(n)}
    XS, YS = slots(XE), slots(YE)

    def free(strip, me):
        return all(occ.get(p) is None or occ.get(p) is me for p in strip)

    # header rows: leading rows where most anchored cells are header
    def hd(c):
        return sum(bool(is_head(i)) for i in c["mem"]) * 2 >= len(c["mem"])
    h = 0
    for r in range(NR):
        a = [c for c in cells if c["r0"] == r]
        if a and sum(hd(c) for c in a) * 2 > len(a):
            h = r + 1
        else:
            break
    h = max([h] + [c["r1"] + 1 for c in cells if c["r0"] < h])
    n_ext = 0
    if cspan_pred is not None and NC >= 2:                  # learned full-width band rows (cspan == 2)
        for r in range(NR):
            a = [c for c in cells if c["r0"] == r]
            if len(a) == 1 and a[0]["r1"] == r and all(occ.get((r, k)) in (None, a[0]) for k in range(NC)):
                c = a[0]
                if any(cspan_pred.get(i, 0) == 2 for i in c["mem"]):
                    c["c0"], c["c1"] = 0, NC - 1; n_ext += 1
                    for k in range(NC):
                        occ[(r, k)] = c
    if BAND_ROWS and NC >= 2:                               # body band rows
        for r in range(h, NR):
            a = [c for c in cells if c["r0"] == r]
            if len(a) == 1 and a[0]["r1"] == r and all(occ.get((r, k)) in (None, a[0]) for k in range(NC)):
                c = a[0]
                lo, hi = XE[c["c0"]][0], XE[c["c1"]][1]
                if c["c0"] == 0 or c["box"][2] > hi + tol or c["box"][0] < lo - tol:
                    c["c0"], c["c1"] = 0, NC - 1; n_ext += 1
                    for k in range(NC):
                        occ[(r, k)] = c
    for c in sorted(cells, key=lambda c: -(c["box"][2] - c["box"][0]) * (c["box"][3] - c["box"][1])):
        for axis in (0, 1):
            E, S = (XE, XS) if axis == 0 else (YE, YS)
            a0, a1 = ("c0", "c1") if axis == 0 else ("r0", "r1")
            lo_i, hi_i = (0, 2) if axis == 0 else (1, 3)
            n = NC if axis == 0 else NR
            cc = (c["box"][lo_i] + c["box"][hi_i]) / 2
            spanner = c["box"][hi_i] > E[c[a1]][1] + tol or c["box"][lo_i] < E[c[a0]][0] - tol
            for d in (1, -1):
                while True:
                    j = c[a1] + 1 if d == 1 else c[a0] - 1
                    if not 0 <= j < n:
                        break
                    strip = ([(r, j) for r in range(c["r0"], c["r1"] + 1)] if axis == 0 else [(j, k) for k in range(c["c0"], c["c1"] + 1)])
                    if axis == 1 and (c["r0"] < h) != (j < h):     # header cells stay in the header block, body cells in the body
                        break
                    if not free(strip, c):
                        break
                    lo, hi = E[j]
                    cover = max(0, min(hi, c["box"][hi_i]) - max(lo, c["box"][lo_i])) / max(1e-6, hi - lo)
                    cur = abs(cc - (S[c[a0]][0] + S[c[a1]][1]) / 2)
                    new = abs(cc - ((S[c[a0]][0] + S[j][1]) / 2 if d == 1 else (S[j][0] + S[c[a1]][1]) / 2))
                    learned_cs = (axis == 0 and cspan_pred is not None and any(cspan_pred.get(i, 0) >= 1 for i in c["mem"]))
                    if not (cover >= EXT or (spanner and new < cur - 1e-6) or (learned_cs and new < cur - 1e-6)):
                        break
                    c[a1 if d == 1 else a0] = j; n_ext += 1
                    for p in strip:
                        occ[p] = c
            while spanner:                                  # both sides at once: the cell sticks out of its span on both sides
                jl, jr = c[a0] - 1, c[a1] + 1
                if jl < 0 or jr >= n or not (c["box"][lo_i] < E[c[a0]][0] - tol and c["box"][hi_i] > E[c[a1]][1] + tol):
                    break
                if axis == 1 and ((c["r0"] < h) != (jl < h) or (c["r0"] < h) != (jr < h)):
                    break
                st = ([(r, j) for j in (jl, jr) for r in range(c["r0"], c["r1"] + 1)] if axis == 0 else [(j, k) for j in (jl, jr) for k in range(c["c0"], c["c1"] + 1)])
                if not free(st, c):
                    break
                c[a0], c[a1] = jl, jr; n_ext += 2
                for p in st:
                    occ[p] = c
    # Phase 2A fix: In multi-row header blocks (h >= 2), extend super-headers (r < h - 1) horizontally FIRST:
    # (a) across any contiguous cmidrule underneath row r connecting col c to neighbor col j, AND
    # (b) when extending into a free adjacent slot (r, j) brings the span midpoint strictly closer to the cell x-center (even if narrow!)
    if h >= 2:
        for r in range(h - 1):
            y_lo_rule = YE[r][1] - 0.15 * lh
            y_hi_rule = YE[r + 1][0] + 0.15 * lh
            row_cells = sorted([c for c in cells if c["r0"] <= r <= c["r1"] and c["r1"] < h - 1], key=lambda c: c["c0"])
            # Pass A: cmidrule-guided horizontal extension (only when rule is NOT a full-width midrule!)
            full_r = _is_full_rule(hr_map, XE, NC, y_lo_rule, y_hi_rule) if (hr_map is not None and y_hi_rule > y_lo_rule) else False
            if hr_map is not None and y_hi_rule > y_lo_rule and not full_r:
                for c in row_cells:
                    is_fl = abs(c["box"][0] - XE[c["c0"]][0]) <= 0.6 * lh
                    dirs = (1,) if is_fl else (1, -1)
                    for d in dirs:
                        while True:
                            j = c["c1"] + 1 if d == 1 else c["c0"] - 1
                            if not 0 <= j < NC:
                                break
                            if j == 0 and c["c0"] > 0:
                                break
                            strip = [(rr, j) for rr in range(c["r0"], c["r1"] + 1)]
                            if not free(strip, c):
                                break
                            if d == 1:
                                rx0, rx1 = (XE[c["c1"]][0] + XE[c["c1"]][1]) / 2, (XE[j][0] + XE[j][1]) / 2
                            else:
                                rx0, rx1 = (XE[j][0] + XE[j][1]) / 2, (XE[c["c0"]][0] + XE[c["c0"]][1]) / 2
                            if _has_cmidrule(hr_map, rx0, rx1, y_lo_rule, y_hi_rule):
                                c["c1" if d == 1 else "c0"] = j; n_ext += 1
                                for p in strip:
                                    occ[p] = c
                            else:
                                break
            # Pass B1: flush-left super-headers (>=2 non-stub super-headers all flush-left with starting columns)
            non_stub = [c for c in row_cells if c["c0"] > 0]
            if len(non_stub) >= 2 and all(abs(c["box"][0] - XE[c["c0"]][0]) <= 0.8 * lh for c in non_stub):
                for c in non_stub:
                    while True:
                        j = c["c1"] + 1
                        if j >= NC:
                            break
                        strip = [(rr, j) for rr in range(c["r0"], c["r1"] + 1)]
                        if not free(strip, c) or occ.get((r + 1, j)) is None:
                            break
                        c["c1"] = j; n_ext += 1
                        for p in strip:
                            occ[p] = c
            # Pass B2: centered super-header extension (never steal leftward past flush-left edge or closer left neighbor)
            for ci_, c in enumerate(row_cells):
                cc = (c["box"][0] + c["box"][2]) / 2
                is_fl = abs(c["box"][0] - XE[c["c0"]][0]) <= 0.6 * lh
                dirs = (1,) if is_fl else (1, -1)
                for d in dirs:
                    while True:
                        j = c["c1"] + 1 if d == 1 else c["c0"] - 1
                        if not 0 <= j < NC:
                            break
                        if j == 0 and c["c0"] > 0:
                            break
                        strip = [(rr, j) for rr in range(c["r0"], c["r1"] + 1)]
                        if not free(strip, c) or occ.get((r + 1, j)) is None:
                            break
                        if d == -1 and ci_ > 0:
                            prev = row_cells[ci_ - 1]
                            j_mid = (XS[j][0] + XS[j][1]) / 2
                            prev_cc = (prev["box"][0] + prev["box"][2]) / 2
                            if abs(j_mid - prev_cc) < abs(j_mid - cc):
                                break
                        cur_err = abs(cc - (XS[c["c0"]][0] + XS[c["c1"]][1]) / 2)
                        new_mid = (XS[c["c0"]][0] + XS[j][1]) / 2 if d == 1 else (XS[j][0] + XS[c["c1"]][1]) / 2
                        new_err = abs(cc - new_mid)
                        if new_err < cur_err - 0.05 * lh:
                            c["c1" if d == 1 else "c0"] = j; n_ext += 1
                            for p in strip:
                                occ[p] = c
                        else:
                            break
                # Also try symmetric +1 left & +1 right when centered over an odd number of columns (e.g. 3 cols)
                while True:
                    jl, jr = c["c0"] - 1, c["c1"] + 1
                    if jl < 1 or jr >= NC:
                        break
                    stl = [(rr, jl) for rr in range(c["r0"], c["r1"] + 1)]
                    str_ = [(rr, jr) for rr in range(c["r0"], c["r1"] + 1)]
                    if not (free(stl, c) and free(str_, c) and occ.get((r + 1, jl)) is not None and occ.get((r + 1, jr)) is not None):
                        break
                    # Only expand symmetrically if cell is already centered near current span AND neither neighbor has another super-header closer
                    if hr_map is not None and y_hi_rule > y_lo_rule:
                        if _has_cmidrule(hr_map, XE[jl][0], XE[jr][1], y_lo_rule, y_hi_rule):
                            c["c0"], c["c1"] = jl, jr; n_ext += 2
                            for p in stl + str_: occ[p] = c
                            continue
                    break
    for r in range(1, h):                                   # header block: a free slot under a header cell extends it down
        for k in range(NC):
            if occ.get((r, k)) is None and occ.get((r - 1, k)) is not None:
                c = occ[(r - 1, k)]
                strip = [(r, x) for x in range(c["c0"], c["c1"] + 1)]
                if c["r1"] == r - 1 and all(occ.get(p) is None for p in strip):
                    c["r1"] = r; n_ext += 1
                    for p in strip:
                        occ[p] = c
    # Geometry-gated HEAD_UP: ONLY pull a row r+1 header cell UP into row r if it is actually vertically positioned
    # above row r+1's baseline (e.g. vertically centered across rows r..r+1) or is col 0 with no super-header overlap!
    # Never pull ordinary row-1 sub-headers (Autoimmune, Both, Center 3..6, NICM, HCM) up into row 0!
    for r in range(h - 2, -1, -1):
        y_mid_r = (YE[r][1] + YE[r + 1][0]) / 2
        for k in range(NC):
            c = occ.get((r + 1, k))
            if occ.get((r, k)) is None and c is not None and c["r0"] == r + 1:
                # Genuine rowspan head starts above the midpoint between row r and row r+1 (or is col-0 stub with empty (r,0))
                if c["box"][1] >= y_mid_r - 0.15 * lh:
                    continue
                strip = [(r, x) for x in range(c["c0"], c["c1"] + 1)]
                if all(occ.get(p) is None for p in strip):
                    c["r0"] = r; n_ext += 1
                    for p in strip:
                        occ[p] = c
    if rspan_pred is not None:                              # learned multi-row spans (rspan == 1, any column)
        for c in sorted(cells, key=lambda c: c["r0"]):
            if not any(rspan_pred.get(i, 0) == 1 for i in c["mem"]):
                continue
            while c["r1"] + 1 < NR:
                r = c["r1"] + 1
                if (c["r0"] < h) != (r < h):
                    break
                strip = [(r, k) for k in range(c["c0"], c["c1"] + 1)]
                other_occ = any(occ.get((r, k)) is not None for k in range(NC) if not (c["c0"] <= k <= c["c1"]))
                if not all(occ.get(p) is None for p in strip) or not other_occ:
                    break
                c["r1"] = r; n_ext += 1
                for p in strip:
                    occ[p] = c
    if STUB_DOWN:                                           # column-0 labels over free column-0 slots of data rows
        for c in sorted(cells, key=lambda c: c["r0"]):
            if c["c0"] != 0 or c["r0"] < h:
                continue
            while c["r1"] + 1 < NR:
                r = c["r1"] + 1
                strip = [(r, k) for k in range(c["c0"], c["c1"] + 1)]
                if not all(occ.get(p) is None for p in strip) or not any(occ.get((r, k)) is not None for k in range(c["c1"] + 1, NC)):
                    break
                c["r1"] = r; n_ext += 1
                for p in strip:
                    occ[p] = c
    # collapse rows / columns where no cell is anchored
    keep_r = [r for r in range(NR) if any(c["r0"] == r for c in cells) or not any(occ.get((r, k)) for k in range(NC))]
    keep_c = [k for k in range(NC) if any(c["c0"] == k for c in cells) or not any(occ.get((r, k)) for r in range(NR))]
    rmap, kmap = {r: i for i, r in enumerate(keep_r)}, {k: i for i, k in enumerate(keep_c)}
    h2 = sum(1 for r in keep_r if r < h)
    out, cover = [], {}
    for c in cells:
        r0, c0 = rmap[c["r0"]], kmap[c["c0"]]
        r1 = max(rmap[r] for r in keep_r if c["r0"] <= r <= c["r1"]); c1 = max(kmap[k] for k in keep_c if c["c0"] <= k <= c["c1"])
        out.append({"row": r0, "col": c0, "row_span": r1 - r0 + 1, "col_span": c1 - c0 + 1, "text": _text(lines, c["mem"]),
                    "lines": sorted(c["mem"]), "bbox_px": [min(orig[i]["bbox"][0] for i in c["mem"]), min(orig[i]["bbox"][1] for i in c["mem"]),
                    max(orig[i]["bbox"][2] for i in c["mem"]), max(orig[i]["bbox"][3] for i in c["mem"])], "is_header": r0 < h2 or hd(c), "empty": False})
    R2, C2 = len(keep_r), len(keep_c)
    for c in out:
        for r in range(c["row"], c["row"] + c["row_span"]):
            for k in range(c["col"], c["col"] + c["col_span"]):
                cover[(r, k)] = cover.get((r, k), 0) + 1
    for r in range(R2):
        for k in range(C2):
            if (r, k) not in cover:
                out.append({"row": r, "col": k, "row_span": 1, "col_span": 1, "text": "", "lines": [], "bbox_px": None,
                            "is_header": r < h2, "empty": True})
                cover[(r, k)] = 1
    out.sort(key=lambda c: (c["row"], c["col"]))
    ok = all(v == 1 for v in cover.values()) and len(cover) == R2 * C2
    return {"n_rows": R2, "n_cols": C2, "header_rows": h2, "cells": out, "grid_ok": ok, "n_overlap": n_ov, "n_ext": n_ext}


def strict_groups(prob, idx, key, contig=False):
    """Copy of predict_modular_v54.strict_groups (average linkage), for the oracle."""
    gs = []
    for i in sorted(idx, key=key):
        best, bg = 0.5, None
        for g_ in (gs[-1:] if contig else gs):
            m = sum(prob[i][j] for j in g_) / len(g_)
            if m > best:
                best, bg = m, g_
        (bg.append(i) if bg is not None else gs.append([i]))
    return {i: k for k, g_ in enumerate(gs) for i in g_}
