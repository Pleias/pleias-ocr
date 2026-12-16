#!/usr/bin/env python3
"""Export a fine-tuned Pleias-OCR RecFast or HWRecognizer (.safetensors) back to drop-in FP32 ONNX."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from finetune_rec import ALL_MODELS, resolve_torch_dir
from models import HWRecognizer, RecFast


def main():
    ap = argparse.ArgumentParser(description="Export fine-tuned Pleias-OCR recognizer to FP32 ONNX")
    ap.add_argument("--torch-dir", required=True, help="Local torch/ directory or HF repo ID (e.g. PleIAs/Pleias-OCR-Extended)")
    ap.add_argument("--model", required=True, choices=ALL_MODELS)
    ap.add_argument("--weights", required=True, help="Fine-tuned .safetensors checkpoint")
    ap.add_argument("--out", required=True, help="Output .onnx path")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    torch_dir = resolve_torch_dir(args.torch_dir)
    manifest = json.loads((torch_dir / "manifest.json").read_text())
    arch = manifest["arch"][args.model]
    cls = HWRecognizer if args.model.startswith("rec_hw_") else RecFast
    model = cls(**arch)
    model.load_state_dict(load_file(args.weights, device="cpu"), strict=True)
    model.eval()

    x = torch.randn(2, 1, 64, 256)
    w = torch.tensor([256, 192], dtype=torch.int64)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        (x, w),
        str(out_path),
        input_names=["x", "w"],
        output_names=["lg", "ln", "ink", "emb"],
        dynamic_axes={"x": {0: "B", 3: "W"}, "w": {0: "B"}, "lg": {0: "B", 1: "T"}, "ln": {0: "B"}, "ink": {0: "B"}, "emb": {0: "B"}},
        opset_version=args.opset,
        dynamo=False,
    )
    print(f"Exported FP32 ONNX to {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
