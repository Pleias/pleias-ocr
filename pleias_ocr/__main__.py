"""CLI for Pleias-OCR (`pleias-ocr` / `python -m pleias_ocr`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .engine import PleiasOCR


def _parse_val(v: str):
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def _parse_tri(v: str):
    lv = v.lower()
    if lv == "auto":
        return "auto"
    if lv in ("true", "1", "yes"):
        return True
    if lv in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"Expected auto|true|false, got {v!r}")


def main():
    ap = argparse.ArgumentParser(prog="pleias-ocr", description="Pure-FP32 ONNX/NumPy modular OCR (zero PyTorch)")
    ap.add_argument("--model-dir", default="PleIAs/Pleias-OCR",
                    help="Local onnx/ bundle path or HF repo ('core', 'extended', 'PleIAs/Pleias-OCR', 'PleIAs/Pleias-OCR-Extended')")
    ap.add_argument("--images", required=True, help="Image file or directory of PNG/JPG/WEBP/TIF images")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--name", default="pleias-ocr", help="Run tag (writes <out>/<name>/{structure,md}/)")
    ap.add_argument("--threads", type=int, default=4, help="ONNX intra-op CPU threads")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--no-arena", action="store_true", help="Disable ORT CPU memory arena")
    ap.add_argument("--script", default="auto", choices=["auto", "base", "latin", "cjk", "rtl", "world"],
                    help="Script routing override (default: auto)")
    ap.add_argument("--handwriting", default="auto", type=_parse_tri,
                    help="Handwriting override: auto|true|false (default: auto)")
    ap.add_argument("--single-line", default="auto", type=_parse_tri,
                    help="Single-line strip mode: auto|true|false (default: auto)")
    ap.add_argument("--include-furniture", action="store_true", help="Keep headers/footers/page numbers in Markdown")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VAL", help="Override manifest default")
    a = ap.parse_args()

    overrides = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        overrides[k] = _parse_val(v)

    ocr = PleiasOCR.from_pretrained(a.model_dir, threads=a.threads, device=a.device, no_arena=a.no_arena, **overrides)
    inp = Path(a.images)
    exts = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}
    imgs = [inp] if inp.is_file() else sorted(x for x in inp.iterdir() if x.suffix.lower() in exts)
    od = Path(a.out) / a.name / "structure"
    md_dir = Path(a.out) / a.name / "md"
    od.mkdir(parents=True, exist_ok=True)
    md_dir.mkdir(parents=True, exist_ok=True)

    for p in imgs:
        rec = ocr.predict_file(
            p,
            include_furniture=a.include_furniture,
            script=a.script,
            handwriting=a.handwriting,
            single_line=a.single_line,
        )
        rec["model"] = a.name
        md = rec.pop("markdown", "")
        (od / f"{p.stem}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        (md_dir / f"{p.stem}.md").write_text(md, encoding="utf-8")
        print(f"{p.stem:32s} {len(rec['json']['elements']):4d} el {rec['latency_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
