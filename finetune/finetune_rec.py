#!/usr/bin/env python3
"""Minimal PyTorch CTC fine-tuning for Pleias-OCR RecFast and HWRecognizer (.safetensors).

Supports JSONL ({image, text}), local Parquet files/directories, or Hugging Face datasets
(e.g. `--train PleIAs/synth-medieval-hebrew`) and handles RTL visual-order CTC conversion automatically
for `rec_rtl` and `rec_hw_rtl`.
"""
from __future__ import annotations

import argparse
import copy
import glob
import io
import json
import math
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset

from models import HWRecognizer, RecFast

ALL_MODELS = [
    "rec_base", "rec_cjk", "rec_rtl", "rec_world", "rec_ancient",
    "rec_hw_latin", "rec_hw_cjk", "rec_hw_rtl", "rec_hw_world",
]
RTL_MODELS = {"rec_rtl", "rec_hw_rtl"}
_LTR_RUN = re.compile(r"[0-9A-Za-z][0-9A-Za-z.,:/+\-%]*")


def visual_rtl(text: str) -> str:
    """Convert between logical RTL order and visual LTR order (involution)."""
    return _LTR_RUN.sub(lambda m: m.group(0)[::-1], text[::-1])


def resolve_torch_dir(torch_dir_or_repo: str) -> Path:
    p = Path(torch_dir_or_repo)
    if (p / "manifest.json").exists():
        return p
    if (p / "torch" / "manifest.json").exists():
        return p / "torch"
    from huggingface_hub import snapshot_download
    snap = Path(snapshot_download(torch_dir_or_repo, allow_patterns=["torch/*"]))
    return snap / "torch"


def _decode_gray(img_obj) -> np.ndarray:
    if isinstance(img_obj, (str, Path)):
        g = cv2.imread(str(img_obj), cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise FileNotFoundError(img_obj)
        return g
    if isinstance(img_obj, dict) and "bytes" in img_obj and img_obj["bytes"] is not None:
        img_obj = img_obj["bytes"]
    elif isinstance(img_obj, dict) and img_obj.get("path"):
        return _decode_gray(img_obj["path"])
    if isinstance(img_obj, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(img_obj, dtype=np.uint8)
        g = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if g is None:
            g = np.asarray(Image.open(io.BytesIO(img_obj)).convert("L"))
        return g
    if isinstance(img_obj, Image.Image):
        return np.asarray(img_obj.convert("L"))
    if isinstance(img_obj, np.ndarray):
        return cv2.cvtColor(img_obj, cv2.COLOR_BGR2GRAY) if img_obj.ndim == 3 else img_obj
    raise TypeError(f"Unsupported image entry type: {type(img_obj)}")


def _prep_gray(g: np.ndarray, is_hw: bool, max_w: int = 2048) -> np.ndarray:
    # Match pleias_ocr/rec.py: replicate-pad raw variable-height HW crops; keep pre-sized H=64 strips as-is.
    if is_hw and g.shape[0] != 64:
        pad = int(round(0.09 * g.shape[0]))
        if pad > 0:
            g = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    if g.shape[0] != 64:
        nw = min(max_w, max(8, int(round(g.shape[1] * 64 / max(1, g.shape[0])))))
        g = cv2.resize(g, (nw, 64), interpolation=cv2.INTER_AREA if g.shape[0] > 64 else cv2.INTER_LINEAR)
    elif g.shape[1] > max_w:
        g = cv2.resize(g, (max_w, 64), interpolation=cv2.INTER_AREA)
    return 1.0 - g.astype(np.float32) / 255.0


def _load_records(spec: str, split: str = "train", max_samples: int = 0) -> list[dict]:
    p = Path(spec)
    # 1. JSONL file
    if p.is_file() and p.suffix == ".jsonl":
        base = p.parent
        rows = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            ip = Path(r["image"])
            if not ip.is_absolute():
                ip = base / ip
            rows.append({"image": str(ip), "text": r["text"]})
            if max_samples and len(rows) >= max_samples:
                break
        return rows

    # 2. Local Parquet file, directory, or glob
    pq_paths: list[str] = []
    if p.is_file() and p.suffix == ".parquet":
        pq_paths = [str(p)]
    elif p.is_dir():
        pq_paths = sorted(glob.glob(str(p / "**" / "*.parquet"), recursive=True))
    elif any(ch in spec for ch in "*?["):
        pq_paths = sorted(glob.glob(spec))

    if pq_paths:
        import pyarrow.parquet as pq
        rows = []
        for fp in pq_paths:
            tbl = pq.read_table(fp)
            img_col = "image" if "image" in tbl.column_names else "img"
            imgs = tbl[img_col].to_pylist()
            txts = tbl["text"].to_pylist()
            for im, tx in zip(imgs, txts):
                if tx:
                    rows.append({"image": im, "text": tx})
                    if max_samples and len(rows) >= max_samples:
                        return rows
        return rows

    # 3. Hugging Face dataset repo ID (e.g. PleIAs/synth-medieval-hebrew)
    from datasets import load_dataset
    ds = load_dataset(spec, split=split)
    if max_samples and max_samples < len(ds):
        ds = ds.select(range(max_samples))
    img_col = "image" if "image" in ds.column_names else "img"
    return [{"image": row[img_col], "text": row["text"]} for row in ds if row.get("text")]


def _light_aug(g: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mild photometric & crop-edge jitter for compact synthetic fine-tuning sets."""
    gh, gw = g.shape[:2]
    if gh >= 24 and gw >= 24 and rng.random() < 0.5:
        t = int(rng.uniform(0.0, 0.06) * gh)
        b = int(rng.uniform(0.0, 0.06) * gh)
        l = int(rng.uniform(0.0, 0.03) * min(gw, 120))
        r = int(rng.uniform(0.0, 0.03) * min(gw, 120))
        if gh - t - b >= 20 and gw - l - r >= 12:
            g = g[t:gh - b if b else gh, l:gw - r if r else gw]
    if rng.random() < 0.6:
        alpha = float(rng.uniform(0.85, 1.15))
        beta = float(rng.uniform(-14.0, 14.0))
        g = np.clip(g.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)
    if rng.random() < 0.25:
        g = cv2.GaussianBlur(g, (3, 3), float(rng.uniform(0.3, 0.8)))
    return g


class LineDataset(Dataset):
    def __init__(self, records: list[dict], stoi: dict[str, int], is_hw: bool, is_rtl: bool, aug_p: float = 0.0):
        self.records = records
        self.stoi = stoi
        self.is_hw = is_hw
        self.is_rtl = is_rtl
        self.aug_p = float(aug_p)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        row = self.records[idx]
        g = _decode_gray(row["image"])
        if self.aug_p > 0.0:
            rng = np.random.default_rng()
            if rng.random() < self.aug_p:
                g = _light_aug(g, rng)
        arr = _prep_gray(g, self.is_hw)
        logical_txt = row["text"].strip()
        ctc_txt = visual_rtl(logical_txt) if self.is_rtl else logical_txt
        # Pleias-OCR CTC token indexing: 0 = blank, 1 = unk, >=2 = vocab[i - 2]
        tgt = [self.stoi.get(ch, 1) for ch in ctc_txt]
        # Ensure target fits within stride-4 CTC sequence length
        max_t = max(1, arr.shape[1] // 4 - 1)
        if len(tgt) > max_t:
            tgt = tgt[:max_t]
        return arr, tgt, logical_txt


def collate_fn(batch):
    W = max(a.shape[1] for a, _, _ in batch)
    W = ((W + 3) // 4) * 4
    x = torch.zeros((len(batch), 1, 64, W), dtype=torch.float32)
    ws = torch.empty((len(batch),), dtype=torch.int64)
    tgts, t_lens, texts = [], [], []
    for i, (arr, tgt, txt) in enumerate(batch):
        cw = arr.shape[1]
        x[i, 0, :, :cw] = torch.from_numpy(arr)
        ws[i] = cw
        tgts.extend(tgt)
        t_lens.append(len(tgt))
        texts.append(txt)
    return x, ws, torch.tensor(tgts, dtype=torch.int64), torch.tensor(t_lens, dtype=torch.int64), texts


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def _ctc_decode(ids: list[int], chars: list[str], is_rtl: bool) -> str:
    out, prev = [], 0
    for i in ids:
        if i != prev and i > 1:
            out.append(chars[i - 2])
        prev = i
    txt = "".join(out).strip()
    return visual_rtl(txt) if is_rtl else txt


def build_model(torch_dir: Path, model_key: str):
    manifest = json.loads((torch_dir / "manifest.json").read_text())
    arch = manifest["arch"][model_key]
    mfile = manifest["models"][model_key]
    vocabs = json.loads((torch_dir / manifest["configs"]["vocabs"]).read_text())
    vkey = model_key.replace("rec_", "")
    chars = vocabs[vkey]
    is_hw = model_key.startswith("rec_hw_")
    cls = HWRecognizer if is_hw else RecFast
    model = cls(**arch)
    model.load_state_dict(load_file(str(torch_dir / mfile), device="cpu"), strict=True)
    return model, chars, is_hw


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, chars: list[str], device: torch.device,
             is_rtl: bool, use_bf16: bool = False) -> tuple[float, list[tuple[str, str]]]:
    model.eval()
    edits, total = 0, 0
    samples: list[tuple[str, str]] = []
    for x, ws, _, _, texts in loader:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            lg, ln, _, _ = model(x.to(device), ws.to(device))
        ids = lg.float().argmax(dim=-1).cpu().tolist()
        for seq, tlen, gt in zip(ids, ln.cpu().tolist(), texts):
            pred = _ctc_decode(seq[:tlen], chars, is_rtl)
            edits += _levenshtein(pred, gt)
            total += max(1, len(gt))
            if len(samples) < 3:
                samples.append((gt, pred))
    return edits / max(1, total), samples


def main():
    ap = argparse.ArgumentParser(description="Fine-tune Pleias-OCR RecFast or HWRecognizer with CTC loss")
    ap.add_argument("--torch-dir", required=True, help="Local torch/ directory or HF repo ID (e.g. PleIAs/Pleias-OCR-Extended)")
    ap.add_argument("--model", default="rec_hw_latin", choices=ALL_MODELS)
    ap.add_argument("--train", required=True, help="Training JSONL, local Parquet file/dir, or HF dataset ID (e.g. PleIAs/synth-medieval-hebrew)")
    ap.add_argument("--val", default=None, help="Optional validation JSONL, Parquet, or HF dataset ID")
    ap.add_argument("--val-split", type=float, default=0.01, help="Held-out fraction of train used for validation when --val is omitted")
    ap.add_argument("--max-train-samples", type=int, default=0, help="Optional cap on training rows (0 = all)")
    ap.add_argument("--out", required=True, help="Output directory for best.safetensors / last.safetensors")
    ap.add_argument("--epochs", type=int, default=5, help="Epochs (ignored when --steps > 0)")
    ap.add_argument("--steps", type=int, default=0, help="Fixed optimizer steps (e.g. 2000 or 4000); overrides --epochs")
    ap.add_argument("--eval-every", type=int, default=500, help="Validation cadence in steps when --steps > 0")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--ema", type=float, default=0.992, help="EMA decay (0 to disable)")
    ap.add_argument("--aug-p", type=float, default=0.20, help="Light photometric/crop augmentation probability on train")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch_dir = resolve_torch_dir(args.torch_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    is_rtl = args.model in RTL_MODELS

    model, chars, is_hw = build_model(torch_dir, args.model)
    model.to(device)
    ema_model = copy.deepcopy(model).eval() if args.ema > 0 else None
    stoi = {ch: i + 2 for i, ch in enumerate(chars)}

    train_recs = _load_records(args.train, split="train", max_samples=args.max_train_samples)
    if args.val:
        val_recs = _load_records(args.val, split="validation" if not Path(args.val).exists() else "train")
    elif args.val_split > 0 and len(train_recs) >= 20:
        n_val = max(1, min(2000, int(len(train_recs) * args.val_split)))
        val_recs, train_recs = train_recs[:n_val], train_recs[n_val:]
    else:
        val_recs = []

    print(f"Model: {args.model} (is_hw={is_hw}, is_rtl={is_rtl}, bf16={use_bf16}) | train={len(train_recs)} | val={len(val_recs)}", flush=True)
    train_dl = DataLoader(LineDataset(train_recs, stoi, is_hw, is_rtl, aug_p=args.aug_p), batch_size=args.batch_size,
                          shuffle=True, collate_fn=collate_fn, num_workers=args.num_workers)
    val_dl = DataLoader(LineDataset(val_recs, stoi, is_hw, is_rtl, aug_p=0.0), batch_size=args.batch_size,
                        shuffle=False, collate_fn=collate_fn, num_workers=args.num_workers) if val_recs else None

    total_steps = args.steps if args.steps > 0 else max(1, len(train_dl) * args.epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(step: int) -> float:
        if args.warmup > 0 and step < args.warmup:
            return float(step + 1) / float(args.warmup)
        prog = (step - args.warmup) / max(1, total_steps - args.warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)

    best_cer = float("inf")
    t0 = time.time()

    def run_val(tag: str, avg_loss: float | None = None):
        nonlocal best_cer
        if val_dl is None:
            return
        eval_m = ema_model if ema_model is not None else model
        cer, samples = evaluate(eval_m, val_dl, chars, device, is_rtl, use_bf16=use_bf16)
        loss_str = f" | loss={avg_loss:.4f}" if avg_loss is not None else ""
        star = ""
        if cer < best_cer:
            best_cer = cer
            save_file({k: v.detach().cpu().contiguous() for k, v in eval_m.state_dict().items()}, str(out_dir / "best.safetensors"))
            star = " *BEST*"
        print(f"{tag} ({time.time() - t0:5.1f}s){loss_str} | val_cer={cer * 100:.2f}%{star}", flush=True)
        for gt, pred in samples[:2]:
            print(f"    GT: {gt}  |  PR: {pred}", flush=True)

    run_val("step 0000")

    step = 0
    loss_sum, loss_n = 0.0, 0
    epoch = 0
    while step < total_steps:
        epoch += 1
        model.train()
        for x, ws, tgts, t_lens, _ in train_dl:
            if step >= total_steps:
                break
            x, ws = x.to(device), ws.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                lg, ln, _, _ = model(x, ws)
            logp = lg.float().log_softmax(dim=-1).transpose(0, 1)  # [T, B, V]
            loss = ctc_loss(logp, tgts.to(device), ln.to(device), t_lens.to(device))
            loss_val = float(loss.detach().item())
            if not math.isfinite(loss_val):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema_model is not None:
                with torch.no_grad():
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.mul_(args.ema).add_(pm, alpha=1.0 - args.ema)
                    for be, bm in zip(ema_model.buffers(), model.buffers()):
                        be.copy_(bm)
            step += 1
            loss_sum += loss_val
            loss_n += 1
            if args.steps > 0 and (step % args.eval_every == 0 or step == total_steps):
                run_val(f"step {step:04d}/{total_steps}", loss_sum / max(1, loss_n))
                loss_sum, loss_n = 0.0, 0
                model.train()
        if args.steps == 0:
            run_val(f"epoch {epoch:02d}/{args.epochs}", loss_sum / max(1, loss_n))
            loss_sum, loss_n = 0.0, 0

    final_m = ema_model if ema_model is not None else model
    save_file({k: v.detach().cpu().contiguous() for k, v in final_m.state_dict().items()}, str(out_dir / "last.safetensors"))
    print(f"Saved checkpoints to {out_dir}")


if __name__ == "__main__":
    main()
