"""v5 (ocr-d7 26/11): v4 + an equation element is wrapped in $$ only when all its lines come from the formula module (src fr); others are written as text (no nested $$). v4 (ocr-d7 26/11): element-level $ balancing for line-math continuation lines (see join_lines). ocr-nano structure predictions → markdown for the science benches.

OmniDocBench: <out>/omni/<image stem>.md. olmOCR-bench: <out>/olmo/<category>/<pdf stem>_pg1_repeat1.md (its candidate
layout). Page furniture (header, footer, page_number) and non-text regions are left out, as both benches expect;
title → "#", heading → "##", tables → HTML from the predicted cells, other text elements → paragraphs with line-end
hyphens joined. Paragraph elements are re-split at first-line indents, short last lines and wide vertical gaps from their line
quads (heritage-ocr omni_parasplit.split, PC 05/11: export rule until the synthetic GT carries paragraph-level elements in
ocr-v3; c2-final OmniDocBench text .229 → .181); --no-parasplit for the previous export.

    python nano2md.py --pred <J>/eval/nano_pred --name ocr-sci-v16r7 --out <J>/eval/nano_md/ocr-sci-v16r7

v2 (ocr-d7 18/11, synth/TABLE_OUTPUT_FORMAT.md §3): copy of nano2md.py (md5 a403c1af). Tables written by predict_modular_v59
--table-format v2 (element has "grid_ok") are written as full-grid HTML: <thead> / <th> for header_rows, <tbody> / <td>
for the rest, rowspan / colspan, empty cells as <td></td>, in-cell line breaks as <br>. Tables without "grid_ok" (v1
predictions) are written exactly as nano2md.py does.
"""
import argparse, collections, html, json, re, statistics
from pathlib import Path

FILL = False
                                                # c3dv tables .150 → .339); on OmniDocBench it costs TEDS .468 → .422 (c3dv, phantom decoder columns)
PARASPLIT = False
SKIP = {"header", "footer", "page_number", "image", "signature", "qr_code", "barcode", "separator", "stamp", "logo"}


def balance_math(t):
    """ocr-d7 19/11 (v3): each predicted line keeps balanced inline-math delimiters. An unmatched $ (odd count, $$ excluded) is
    dropped, so it cannot shift every later formula of the page out of math mode (olmOCR arXiv math +6.1 on c3z2bd0)."""
    if t.replace("$$", "").count("$") % 2:
        i = t.rfind("$")
        while i > 0 and t[i - 1] == "$":   # skip a $$ pair
            i = t.rfind("$", 0, i - 1)
        if i >= 0:
            t = t[:i] + t[i + 1:]
    return t


OPEN_MAX = 200                                  # v4: an open span still unclosed at element end is closed if shorter, else its opener dropped


def close_element(t):
    """v4: odd single-$ count at element end: close the last open span (short) or drop its opener (long)."""
    if t.replace("$$", "").count("$") % 2 == 0:
        return t
    i = t.rfind("$")
    while i > 0 and t[i - 1] == "$":
        i = t.rfind("$", 0, i - 1)
    if i < 0:
        return t
    return t + "$" if len(t) - i <= OPEN_MAX else t[:i] + t[i + 1:]


def join_lines(lines):
    lines = list(lines); out = ""; cont = any(l.get("cont") for l in lines)
    texts = []
    for k, l in enumerate(lines):
        t = str(l.get("text") or "").strip()
        nxt = lines[k + 1].get("cont") if k + 1 < len(lines) else False
        texts.append(t if (l.get("cont") or nxt) else balance_math(t))
    out = join_lines_v3(texts)
    return close_element(out) if cont else out


def join_lines_v3(texts):
    out = ""
    for t in texts:
        if not t:
            continue
        if out.endswith("-") and re.match(r"[a-zà-ÿ]", t):
            out = out[:-1] + t
        else:
            out = f"{out} {t}" if out else t
    return out


def table_html(e):
    cells = e.get("cells") or []
    if not cells:
        return join_lines(e.get("lines") or [])
    rows = {}
    for c in cells:
        rows.setdefault(int(c.get("row", 0)), []).append(c)
    body = []
    occ = set()                                 # grid slots covered by spans of earlier rows
    for r in sorted(rows):
        tds, col = [], 0
        for c in sorted(rows[r], key=lambda c: int(c.get("col", 0))):
            if FILL:                            # keep the decoder's column: empty <td> for slots it left free
                while col < int(c.get("col", 0)):
                    if (r, col) not in occ:
                        tds.append("<td></td>")
                    col += 1
                rs, cs = int(c.get("row_span") or 1), int(c.get("col_span") or 1)
                for i in range(rs):
                    for k in range(cs):
                        occ.add((r + i, col + k))
                col += cs
            tag = "th" if c.get("is_header") else "td"
            sp = "".join(f' {k.replace("_", "")}="{int(c[k])}"' for k in ("row_span", "col_span") if int(c.get(k) or 1) > 1)
            tds.append(f"<{tag}{sp}>{html.escape(str(c.get('text') or ''))}</{tag}>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    return "<table>" + "".join(body) + "</table>"


def table_html_v2(e):
    """Structure JSON v2 table → HTML (every grid position covered once by construction)."""
    cells = e.get("cells") or []
    if not cells:
        return join_lines(e.get("lines") or [])
    h = int(e.get("header_rows") or 0)
    nr = int(e.get("n_rows") or 1 + max(int(c.get("row", 0)) for c in cells))
    rows = {}
    for c in cells:
        rows.setdefault(int(c.get("row", 0)), []).append(c)
    def tr(r):
        tds = []
        for c in sorted(rows.get(r, []), key=lambda c: int(c.get("col", 0))):
            tag = "th" if r < h else "td"
            sp = "".join(f' {k.replace("_", "")}="{int(c[k])}"' for k in ("row_span", "col_span") if int(c.get(k) or 1) > 1)
            txt = "<br>".join(html.escape(x.strip()) for x in str(c.get("text") or "").split("\n") if x.strip())
            tds.append(f"<{tag}{sp}>{txt}</{tag}>")
        return "<tr>" + "".join(tds) + "</tr>"
    head = "".join(tr(r) for r in range(min(h, nr)))
    body = "".join(tr(r) for r in range(h, nr))
    return "<table>" + (f"<thead>{head}</thead>" if head else "") + f"<tbody>{body}</tbody></table>"


def _box(l):
    q = l.get("quad") or []
    xs, ys = [p[0] for p in q], [p[1] for p in q]
    return (min(xs), min(ys), max(xs), max(ys)) if q else None


def split(e):
    """One paragraph element → one per paragraph: break before a first-line indent, after a short last line (ragged right needs
    end punctuation), or at a gap > 1.6 line pitch; never across a column jump inside the element; vertical text left whole."""
    ls = [l for l in e.get("lines") or [] if _box(l) and str(l.get("text") or "").strip()]
    if e.get("type") != "paragraph" or len(ls) < 3:
        return [e]
    b = [_box(l) for l in ls]
    h = statistics.median(y1 - y0 for _, y0, _, y1 in b)
    if any(x1 - x0 < y1 - y0 for x0, y0, x1, y1 in b[:3]):
        return [e]
    L = statistics.median(x0 for x0, *_ in b)
    R = sorted(x1 for *_, x1, _ in b)[int(len(b) * .8)]
    pitch = statistics.median(b[i + 1][1] - b[i][1] for i in range(len(b) - 1)) or h
    out, cur = [], [ls[0]]
    for i in range(1, len(ls)):
        px0, py0, px1, py1 = b[i - 1]; x0, y0, x1, y1 = b[i]
        new_col = y0 < py0 - h
        indent = x0 - L > .8 * h and b[i - 1][0] - L < .5 * h
        end = str(ls[i - 1]["text"]).rstrip()
        short = (R - px1 > .3 * (R - L) or R - px1 > 2.5 * h and end[-1:] in '.:!?;。！？：；"”»)」') and not end.endswith("-")
        gap = y0 - py0 > 1.6 * pitch
        if not new_col and (indent or short or gap):
            out.append(cur); cur = []
        cur.append(ls[i])
    out.append(cur)
    return [dict(e, lines=c) for c in out]


def to_md(j, include_furniture: bool = False):
    parts = []
    els = j.get("elements") or []
    for e in ([x for e in els for x in split(e)] if PARASPLIT else els):
        t = e.get("type")
        if t in SKIP and not (include_furniture and t in ("header", "footer", "page_number")):
            continue
        if t == "table":
            parts.append(table_html_v2(e) if "grid_ok" in e else table_html(e)); continue
        if t == "equation" and any(l.get("src") != "fr" for l in e.get("lines") or []):
            t = "paragraph"                     # v5: only formula-module (src fr) blocks are wrapped in $$; line-math / rec lines are written as text
        if t == "equation":                     # formula module output: one display block, LaTeX between $$ (OmniDocBench GT form)
            tex = re.sub(r"^\s*\$\$|\$\$\s*$", "", join_lines(e.get("lines") or []) or str(e.get("text") or "")).strip()
            if tex:
                parts.append(f"$$\n{tex}\n$$")
            continue
        txt = join_lines(e.get("lines") or []) or balance_math(str(e.get("text") or "").replace("\n", " ").strip())
        if not txt:
            continue
        parts.append(f"# {txt}" if t == "title" else f"## {txt}" if t == "heading" else txt)
    return "\n\n".join(parts) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fill", action="store_true", help="write empty cells where the decoder skipped grid columns")
    ap.add_argument("--no-parasplit", action="store_true", help="one block per predicted paragraph element (export before 05/11)")
    ap.add_argument("--src-name", default="", help="read predictions of this name (default --name), e.g. to re-export under a new name")
    a = ap.parse_args()
    global FILL, PARASPLIT
    FILL, PARASPLIT = a.fill, not a.no_parasplit
    out = Path(a.out); n = collections.Counter()
    for b in ("omni", "olmo", "book", "full", "qsci", "qbook", "cbsci", "cbbook", "qolmo"):   # book / full / qsci / qbook / cb*: OmniDocBench layout; qolmo: olmOCR layout (quick bench)
        for f in sorted(Path(a.pred, b, a.src_name or a.name, "structure").glob("*.json")):
            r = json.load(open(f))
            ok = r.get("parsed", bool(r.get("json")))          # predict_indra writes no "parsed" flag
            md = to_md(r.get("json") or {}) if ok else ""
            n["failed"] += not ok
            if b != "olmo" and b != "qolmo":
                p = out / b / f"{f.stem}.md"
            else:
                cat, stem = f.stem.split("__", 1)
                p = out / b / cat / f"{stem}_pg1_repeat1.md"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(md); n[b] += 1
    print(n)


if __name__ == "__main__":
    main()
