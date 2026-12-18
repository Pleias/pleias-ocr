#!/usr/bin/env python3
"""Native PyTorch inference for Pleias-OCR v2.0.0 using the FP32 `.safetensors` weights in `torch/`.

Runs the complete 6-stage Pleias-OCR pipeline natively in PyTorch on CUDA, Apple MPS, or CPU
with zero ONNX Runtime dependency, matching the `onnx/` outputs to < 4e-5 numerical parity.

Usage:
    python infer_torch.py samples/ --device cuda --out out_torch/
    python infer_torch.py samples/01_dutch_multicol.jpg --device cpu
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .engine import PleiasOCR, REPO_ALIASES
from .layout import RelV2Layout
from .math1d import Math1DReader
from .rec import LazyEngramDecoder, LazyLineNet, TextRecognizer
from .route import UnifiedRouterV2

REPO_ID = "PleIAs/Pleias-OCR"
IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}


def resolve_torch_dir(model_dir: str | None) -> Path:
    if model_dir:
        return Path(model_dir)
    local = Path(__file__).resolve().parent / "torch"
    if (local / "manifest.json").exists():
        return local
    from huggingface_hub import snapshot_download
    snap = Path(snapshot_download(REPO_ID, allow_patterns=["config.json", "torch/*"]))
    return snap / "torch"


def _load_models_module(torch_dir: Path):
    spec = importlib.util.spec_from_file_location("pleias_torch_models", torch_dir / "models.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class _TorchCallable:
    """Thin adapter exposing a PyTorch nn.Module with the same NumPy I/O contract as OrtSession."""

    def __init__(self, fn, device: torch.device):
        self.fn = fn
        self.device = device

    @torch.inference_mode()
    def __call__(self, *arrays: np.ndarray) -> list[np.ndarray]:
        ts = [torch.from_numpy(np.ascontiguousarray(a)).to(self.device) for a in arrays]
        out = self.fn(*ts)
        if not isinstance(out, (tuple, list)):
            out = (out,)
        return [o.detach().cpu().numpy() for o in out]


class _LazyTorchCallable:
    def __init__(self, loader, name: str = ""):
        self._loader = loader
        self.name = name
        self._inst = None

    def __call__(self, *arrays: np.ndarray) -> list[np.ndarray]:
        if self._inst is None:
            self._inst = self._loader()
        return self._inst(*arrays)


class PleiasOCRTorch(PleiasOCR):
    """Native PyTorch drop-in subclass of PleiasOCR backed by `torch/*.safetensors`."""

    def __init__(self, torch_dir: str | Path, device: str = "auto", **overrides):
        bundle = Path(torch_dir)
        if not (bundle / "manifest.json").exists() and (bundle / "torch" / "manifest.json").exists():
            bundle = bundle / "torch"
        self.bundle = bundle
        self.manifest = json.loads((self.bundle / "manifest.json").read_text())
        self.cfg = dict(self.manifest["defaults"])
        self.cfg.update(overrides)

        if device == "auto":
            if torch.cuda.is_available():
                dev = torch.device("cuda")
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                dev = torch.device("mps")
            else:
                dev = torch.device("cpu")
        else:
            dev = torch.device(device)
        self.torch_device = dev
        self.device = str(dev)
        self.threads = torch.get_num_threads()

        M = _load_models_module(self.bundle)
        mfiles = self.manifest["models"]
        arch = self.manifest["arch"]
        cfiles = self.manifest["configs"]

        def _load_mod(cls, kw, key):
            mod = cls(**kw)
            mod.load_state_dict(load_file(str(self.bundle / mfiles[key]), device="cpu"), strict=True)
            return mod.to(dev).eval()

        det_m = _load_mod(M.DetFast, arch["det"], "det")
        self.det = _TorchCallable(det_m, dev)

        op_m = _load_mod(M.OrientCNN, arch["orient2_page"], "orient2_page")
        ol_m = _load_mod(M.OrientCNN, arch["orient2_line"], "orient2_line")
        self.orient_page = _TorchCallable(op_m, dev)
        self.orient_line = _TorchCallable(ol_m, dev)

        rt_m = _load_mod(M.RouteV2, arch["route_v2"], "route_v2")
        self.router = UnifiedRouterV2(
            _TorchCallable(rt_m.enc, dev),
            _TorchCallable(rt_m.page, dev),
            window=int(self.cfg.get("route_window", 1)),
            max_w=int(self.cfg.get("route_max_w", 512)),
            dark_line=bool(self.cfg.get("dark_line", False)),
        )

        vocabs = json.loads((self.bundle / cfiles["vocabs"]).read_text())
        rec_models = {
            g: _TorchCallable(_load_mod(M.RecFast, arch[f"rec_{g}"], f"rec_{g}"), dev)
            for g in ("base", "cjk", "rtl", "world") if f"rec_{g}" in mfiles
        }
        hw_specs = (
            ("base", "rec_hw_latin", "hw_latin"),
            ("cjk", "rec_hw_cjk", "hw_cjk"),
            ("rtl", "rec_hw_rtl", "hw_rtl"),
            ("world", "rec_hw_world", "hw_world"),
        )
        hw_models: dict[str, _LazyTorchCallable] = {}
        hw_vocabs: dict[str, list[str]] = {}
        for grp, mkey, vkey in hw_specs:
            if mkey in mfiles and mkey in arch and (self.bundle / mfiles[mkey]).exists() and vkey in vocabs:
                hw_models[grp] = _LazyTorchCallable(
                    lambda mk=mkey: _TorchCallable(_load_mod(M.HWRecognizer, arch[mk], mk), dev),
                    name=mkey,
                )
                hw_vocabs[grp] = vocabs[vkey]
        self.linenet = LazyLineNet(
            _LazyTorchCallable(lambda: _TorchCallable(_load_mod(M.LineNet, arch["linenet"], "linenet"), dev), name="linenet")
        ) if "linenet" in mfiles and (self.bundle / mfiles["linenet"]).exists() else None
        eng_rel = cfiles.get("hw_engram")
        hw_engram = None
        if eng_rel and bool(self.cfg.get("hw_engram", True)):
            for cand in (self.bundle / eng_rel, self.bundle.parent / "onnx" / eng_rel):
                if cand.exists():
                    hw_engram = LazyEngramDecoder(cand)
                    break
        self.recognizer = TextRecognizer(
            models=rec_models, vocabs=vocabs,
            hw_models=hw_models, hw_vocabs=hw_vocabs,
            cfg=self.cfg, hw_engram=hw_engram,
        )

        mcfg = json.loads((self.bundle / cfiles["math_config"]).read_text())
        math_kw = {k: mcfg[k] for k in ("nvoc", "d", "blocks", "enc_layers", "dec_layers", "heads", "ffn", "max_len", "H") if k in mcfg}
        math_m = _load_mod(M.Math1DV2, math_kw, "math1d_v2")
        self.math_reader = Math1DReader(
            _TorchCallable(math_m.encode_kv, dev),
            _TorchCallable(math_m.decode_step, dev),
            self.bundle / cfiles["math_vocab"],
            mcfg,
            json.loads((self.bundle / cfiles["pregate"]).read_text()),
            json.loads((self.bundle / cfiles["accept"]).read_text()),
            self.cfg,
        )

        rel_m = _load_mod(M.RelV2Geo, arch["rel2"], "rel2")
        layout = RelV2Layout.__new__(RelV2Layout)
        layout.sess = _TorchCallable(rel_m.forward_single, dev)
        layout.gemb = rel_m.g.weight.detach().cpu().numpy().astype(np.float32)
        layout.cfg = self.cfg
        self.layout = layout

    @classmethod
    def from_pretrained(cls, repo_or_path: str | Path = "PleIAs/Pleias-OCR", *,
                        device: str = "auto", revision: str | None = None, **overrides) -> "PleiasOCRTorch":
        p = Path(repo_or_path)
        if p.exists():
            if not (p / "manifest.json").exists() and (p / "torch" / "manifest.json").exists():
                p = p / "torch"
            return cls(p, device=device, **overrides)
        repo_id = REPO_ALIASES.get(str(repo_or_path).lower(), str(repo_or_path))
        from huggingface_hub import snapshot_download
        snap = Path(snapshot_download(repo_id, allow_patterns=["config.json", "torch/*"], revision=revision))
        return cls(snap / "torch", device=device, **overrides)


def collect_images(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    return sorted(p for p in target.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pleias-OCR v2.0.0 native PyTorch inference (CUDA / MPS / CPU)")
    ap.add_argument("input", nargs="?", default=str(Path(__file__).resolve().parent / "samples"),
                    help="Input image file or directory (default: samples/)")
    ap.add_argument("--model-dir", default=None, help="Path to torch/ directory (auto-downloads from HF if omitted)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"], help="Torch device (default: auto)")
    ap.add_argument("--include-furniture", action="store_true", help="Keep running headers, footers, and page numbers in Markdown")
    ap.add_argument("--out", default=None, help="Optional output directory to write <stem>.md and <stem>.json")
    args = ap.parse_args()

    torch_dir = resolve_torch_dir(args.model_dir)
    images = collect_images(Path(args.input))
    if not images:
        sys.exit(f"No images found at {args.input}")

    ocr = PleiasOCRTorch(torch_dir, device=args.device)
    print(f"Loaded Pleias-OCR v2.0.0 PyTorch weights on device={ocr.torch_device}", flush=True)

    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    for img_path in images:
        t0 = time.perf_counter()
        res = ocr.predict_file(img_path, include_furniture=args.include_furniture)
        dt = time.perf_counter() - t0
        md = res["markdown"]
        n_el = len(res["json"].get("elements", []))
        print(f"[{img_path.name}] {dt*1000:.0f} ms | {n_el} elements | {len(md)} chars", flush=True)
        if out_dir:
            (out_dir / f"{img_path.stem}.md").write_text(md, encoding="utf-8")
            (out_dir / f"{img_path.stem}.json").write_text(json.dumps(res["json"], ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            print("-" * 72)
            print(md[:1200] + ("\n... [truncated]" if len(md) > 1200 else ""))
            print("-" * 72)
    dt_all = time.perf_counter() - t_all
    print(f"Done: {len(images)} page(s) in {dt_all:.2f}s ({len(images)/max(dt_all,1e-6):.2f} pg/s)")


if __name__ == "__main__":
    main()
