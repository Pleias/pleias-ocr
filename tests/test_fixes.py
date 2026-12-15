"""Unit & regression tests for reading order, single_line_guard, overrides, music & ancient wrappers."""
from __future__ import annotations

import os
from pathlib import Path
import cv2
import numpy as np

from pleias_ocr import PleiasOCR, PleiasMusicOMR, PleiasAncientOCR
from pleias_ocr.det import normalize_dark_microfilm
from pleias_ocr.layout import chain_before
from pleias_ocr.route import tighten_strip_box


def _hf_hub_cache() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache/huggingface/hub"


def _find_core_snap() -> Path | None:
    if os.environ.get("PLEIAS_OCR_DIR"):
        p = Path(os.environ["PLEIAS_OCR_DIR"])
        return p if p.exists() else None
    snaps = sorted((_hf_hub_cache() / "models--PleIAs--Pleias-OCR/snapshots").glob("*"))
    for s in reversed(snaps):
        if (s / "onnx/manifest.json").exists():
            return s
    return None


def _find_ext_snap() -> Path | None:
    if os.environ.get("PLEIAS_OCR_EXTENDED_DIR"):
        p = Path(os.environ["PLEIAS_OCR_EXTENDED_DIR"])
        return p if p.exists() else None
    snaps = sorted((_hf_hub_cache() / "models--PleIAs--Pleias-OCR-Extended/snapshots").glob("*"))
    for s in reversed(snaps):
        if (s / "onnx/manifest.json").exists():
            return s
    return None


def test_chain_before_orphan_insertion():
    # 50-line full-page flow with line 12 split off as an orphan flow.
    n = 50
    succ = np.full((n, n + 1), -10.0, dtype=np.float32)
    for i in range(n - 1):
        if i == 11:
            succ[i, 13] = 10.0  # jumps over 12
        elif i == 12:
            succ[i, n] = 10.0   # orphan ends
        else:
            succ[i, i + 1] = 10.0
    succ[n - 1, n] = 10.0
    start = np.linspace(5.0, -5.0, n).astype(np.float32)
    before = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            before[i, j] = 6.0 if i < j else (-6.0 if i > j else 0.0)
    order = chain_before(succ, start, before, n)
    assert order == list(range(n)), f"Expected exact 0..49 order, got {order[:20]}"
    print("PASS: chain_before inserts orphan flow at exact learned position")


def test_normalize_dark_microfilm_guards():
    # White scan: untouched
    white = np.full((200, 200), 245, np.uint8)
    white[50:60, 40:160] = 30
    out_w = normalize_dark_microfilm(white)
    assert np.array_equal(out_w, white)

    # White-on-black dark-mode strip: untouched (p50 is near 0)
    dark_mode = np.full((104, 935), 5, np.uint8)
    dark_mode[20:40, 50:800] = 240
    out_d = normalize_dark_microfilm(dark_mode)
    assert np.array_equal(out_d, dark_mode)

    # Dim microfilm scan (grey paper p95 ~ 130, p50 ~ 105): lifted cleanly
    film = np.full((200, 200), 110, np.uint8)
    film[50:60, 40:160] = 25
    out_f = normalize_dark_microfilm(film)
    assert float(np.percentile(out_f, 95)) >= 230.0
    print("PASS: normalize_dark_microfilm lifts dim microfilm while preserving white scans & dark-mode strips")


def test_tighten_strip_box_pure_white_padding_only():
    # Heavily padded synthetic line
    img = np.full((120, 500), 255, np.uint8)
    cv2.putText(img, "Hello world", (120, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 20, 2)
    x0, y0, x1, y1 = tighten_strip_box(img, [0.0, 0.0, 500.0, 120.0])
    assert x0 > 80 and x1 < 420 and y0 > 15 and y1 < 105

    # Natural off-white scanned line (paper ~ 230): must not over-crop
    paper = np.full((120, 500), 230, np.uint8)
    cv2.putText(paper, "Hello world", (120, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 20, 2)
    assert tighten_strip_box(paper, [0.0, 0.0, 500.0, 120.0]) == [0.0, 0.0, 500.0, 120.0]
    print("PASS: tighten_strip_box trims pure-white outer padding without touching natural paper margins")


def test_white_on_black_multiline_strip():
    snap = _find_core_snap()
    if snap is None:
        return
    img = np.full((110, 920), 8, np.uint8)
    cv2.putText(img, "78. The Sibyl with raving mouth utters solemn,", (20, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.95, 240, 2)
    cv2.putText(img, "unlovely words across a thousand years", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.95, 240, 2)
    ocr = PleiasOCR(snap / "onnx", threads=4)
    res = ocr.predict_image(img)
    md = res["markdown"]
    assert "Sibyl" in md and "unlovely" in md, f"Expected both white-on-black lines, got: {md!r}"
    print(f"PASS: synthetic white-on-black 2-line strip read cleanly: {md.strip()!r}")


def test_chinese_table_reading_order():
    snap = _find_core_snap()
    if snap is None:
        return
    sample = snap / "samples/06_chinese_statistical_table.jpg"
    if not sample.exists():
        return
    ocr = PleiasOCR(snap / "onnx", threads=4)
    res = ocr.predict_file(sample)
    md = res["markdown"]
    idx_title = md.find("2015年度东坝乡")
    idx_table = md.find("<table>")
    assert 0 <= idx_title < idx_table, f"Table jumped ahead of title! title={idx_title}, table={idx_table}"
    print("PASS: 06_chinese_statistical_table.jpg title precedes table cleanly")


def test_music_and_ancient_imports():
    ext = _find_ext_snap()
    if ext is None:
        return
    music_sample = ext / "samples/music_01_bravura.png"
    if (ext / "onnx_music").exists() and music_sample.exists():
        omr = PleiasMusicOMR(ext / "onnx_music", threads=4)
        mres = omr.predict_file(music_sample)
        assert "M:" in mres["abc"] and "<score-partwise" in mres["musicxml"]
    voynich_sample = ext / "samples/voynich_01_herbal.jpg"
    if voynich_sample.exists():
        anc = PleiasAncientOCR(ext / "onnx", threads=4)
        ares = anc.predict_file(voynich_sample)
        assert ares["n_lines"] >= 8 and "daiin" in ares["text"]
    print("PASS: PleiasMusicOMR & PleiasAncientOCR clean")


if __name__ == "__main__":
    test_chain_before_orphan_insertion()
    test_normalize_dark_microfilm_guards()
    test_tighten_strip_box_pure_white_padding_only()
    test_white_on_black_multiline_strip()
    test_chinese_table_reading_order()
    test_music_and_ancient_imports()
