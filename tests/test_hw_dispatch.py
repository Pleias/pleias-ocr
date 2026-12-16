"""Verify lazy dispatch of all Extended handwriting specialists (`base`, `cjk`, `rtl`, `world`) + RTL ordering."""
from __future__ import annotations

import os
from pathlib import Path
import cv2
import numpy as np

from pleias_ocr import PleiasOCR
from pleias_ocr.rec import GROUPS
from pleias_ocr.runtime import OrtSession


def _hf_hub_cache() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache/huggingface/hub"


def _find_extended_snap() -> Path | None:
    if os.environ.get("PLEIAS_OCR_EXTENDED_DIR"):
        p = Path(os.environ["PLEIAS_OCR_EXTENDED_DIR"])
        return p if p.exists() else None
    snaps = sorted((_hf_hub_cache() / "models--PleIAs--Pleias-OCR-Extended/snapshots").glob("*"))
    for s in reversed(snaps):
        onnx = s / "onnx"
        if (onnx / "rec_hw_cjk.onnx").exists() and (onnx / "rec_hw_world.onnx").exists() and (onnx / "rec_hw_rtl.onnx").exists():
            return s
    return None


def test_extended_hw_dispatch_all_groups():
    snap = _find_extended_snap()
    if snap is None:
        return  # Skip when Extended weights are not cached locally
    ext = snap / "onnx"

    ocr = PleiasOCR(ext, threads=4, device="cpu")
    rec = ocr.recognizer
    assert set(rec.hw_models.keys()) == {"base", "cjk", "rtl", "world"}
    # Confirm lazy loading: none of the HW sessions should be instantiated yet
    assert all(sess._sess is None for sess in rec.hw_models.values())

    calls: list[str] = []
    orig_call = OrtSession.__call__

    def trace(self, *args):
        calls.append(Path(self.path).name)
        return orig_call(self, *args)

    OrtSession.__call__ = trace
    try:
        img = np.full((80, 320), 255, np.uint8)
        cv2.putText(img, "test", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 2)
        expected_hw = {
            "base": "rec_hw_latin.onnx",
            "cjk": "rec_hw_cjk.onnx",
            "rtl": "rec_hw_rtl.onnx",
            "world": "rec_hw_world.onnx",
        }
        for strip_mode in (False, True):
            for group in GROUPS:
                script = np.eye(4, dtype=np.float32)[[GROUPS.index(group)]]
                for hw_score in (0.0, 1.0):
                    calls.clear()
                    rec.read_page(
                        img, [[1.0, 1.0, 319.0, 79.0]], {},
                        script, np.array([hw_score], dtype=np.float32),
                        strip_mode=strip_mode,
                        script=group,
                    )
                    pr_name = f"rec_{group}.onnx"
                    hw_name = expected_hw[group]
                    assert pr_name in calls, f"Missing printed call {pr_name} for {group} strip={strip_mode}: {calls}"
                    if hw_score == 0.0:
                        assert hw_name not in calls, f"Unexpected HW call {hw_name} when hw=0: {calls}"
                    else:
                        assert hw_name in calls, f"Missing HW call {hw_name} when hw=1 (strip={strip_mode}): {calls}"
        print("PASS: all 16 Extended HW dispatch cases (4 scripts x hw 0/1 x page/strip)")
    finally:
        OrtSession.__call__ = orig_call


def test_rtl_hw_logical_order():
    snap = _find_extended_snap()
    if snap is None:
        return
    sample = snap / "samples/07_arabic_health_table.jpg"
    if not sample.exists():
        # Fallback to core repo cached sample if present
        core_snaps = sorted((_hf_hub_cache() / "models--PleIAs--Pleias-OCR/snapshots").glob("*"))
        for cs in reversed(core_snaps):
            cand = cs / "samples/07_arabic_health_table.jpg"
            if cand.exists():
                sample = cand
                break
    if not sample.exists():
        return
    ocr = PleiasOCR(snap / "onnx", threads=4, device="cpu")
    img = cv2.imread(str(sample), cv2.IMREAD_GRAYSCALE)
    H, W = img.shape
    crop = img[int(H * 0.075):int(H * 0.092), int(W * 0.40):int(W * 0.58)]
    res = ocr.predict_image(crop, script="rtl", handwriting=True, single_line=True)
    txt = res["markdown"].strip()
    assert "الفصل" in txt and "الميدانية" in txt, f"Expected logical-order Arabic from rec_hw_rtl, got: {txt!r}"
    print(f"PASS: rec_hw_rtl logical order verified: {txt!r}")


def _find_extended_torch_snap() -> Path | None:
    if os.environ.get("PLEIAS_OCR_EXTENDED_DIR"):
        p = Path(os.environ["PLEIAS_OCR_EXTENDED_DIR"])
        return p if (p / "torch/rec_hw_rtl.safetensors").exists() else None
    snaps = sorted((_hf_hub_cache() / "models--PleIAs--Pleias-OCR-Extended/snapshots").glob("*"))
    for s in reversed(snaps):
        t = s / "torch"
        if (t / "rec_hw_cjk.safetensors").exists() and (t / "rec_hw_world.safetensors").exists() and (t / "rec_hw_rtl.safetensors").exists():
            return s
    return None


def test_torch_extended_hw_dispatch_all_groups():
    try:
        import torch  # noqa: F401
        import safetensors  # noqa: F401
    except ImportError:
        return  # Skip when optional torch extras are not installed
    snap = _find_extended_torch_snap()
    if snap is None:
        return
    from pleias_ocr.torch_engine import PleiasOCRTorch, _LazyTorchCallable

    ocr = PleiasOCRTorch(snap / "torch", device="cpu")
    rec = ocr.recognizer
    assert set(rec.hw_models.keys()) == {"base", "cjk", "rtl", "world"}
    assert all(isinstance(v, _LazyTorchCallable) and v._inst is None for v in rec.hw_models.values())

    called: list[str] = []
    orig_call = _LazyTorchCallable.__call__

    def trace(self, *args):
        called.append(self.name)
        return orig_call(self, *args)

    _LazyTorchCallable.__call__ = trace
    try:
        expected_hw = {
            "base": "rec_hw_latin",
            "cjk": "rec_hw_cjk",
            "rtl": "rec_hw_rtl",
            "world": "rec_hw_world",
        }
        img = np.full((80, 320), 255, np.uint8)
        cv2.putText(img, "test", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 2)
        for strip_mode in (False, True):
            for group in GROUPS:
                script = np.eye(4, dtype=np.float32)[[GROUPS.index(group)]]
                for hw_score in (0.0, 1.0):
                    called.clear()
                    rec.read_page(
                        img, [[1.0, 1.0, 319.0, 79.0]], {},
                        script, np.array([hw_score], dtype=np.float32),
                        strip_mode=strip_mode, script=group,
                    )
                    if hw_score == 0.0:
                        assert not called, f"Unexpected Torch HW call when hw=0: {called}"
                    else:
                        assert called == [expected_hw[group]], f"Expected {expected_hw[group]}, got {called}"
        print("PASS: all 16 Extended Torch HW dispatch cases (4 scripts x hw 0/1 x page/strip)")
    finally:
        _LazyTorchCallable.__call__ = orig_call


if __name__ == "__main__":
    test_extended_hw_dispatch_all_groups()
    test_rtl_hw_logical_order()
    test_torch_extended_hw_dispatch_all_groups()
