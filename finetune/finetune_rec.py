#!/usr/bin/env python3
"""Minimal PyTorch CTC fine-tuning for Pleias-OCR RecFast and HWRecognizer (.safetensors)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset

from models import HWRecognizer, RecFast


def _prep_line(path: Path, is_hw: bool, max_w: int = 2048) -> np.ndarray:
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    if is_hw:
        pad = int(round(0.09 * g.shape[0]))
        g = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    nw = min(max_w, max(8, int(round(g.shape[1] * 64 / max(1, g.shape[0])))))
    g = cv2.resize(g, (nw, 64), interpolation=cv2.INTER_AREA if g.shape[0] > 64 else cv2.INTER_LINEAR)
    return 1.0 - g.astype(np.float32) / 255.0


class LineDataset(Dataset):
    def __init__(self, jsonl_path: Path, stoi: dict[str, int], is_hw: bool):
        self.base_dir = jsonl_path.parent
        self.items = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.stoi = stoi
        self.is_hw = is_hw

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        row = self.items[idx]
        p = Path(row["image"])
        if not p.is_absolute():
            p = self.base_dir / p
        arr = _prep_line(p, self.is_hw)
        # Pleias-OCR CTC token indexing: 0 = blank, 1 = unk, >=2 = vocab[i - 2]
        tgt = [self.stoi.get(ch, 1) for ch in row["text"]]
        return arr, tgt, row["text"]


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


def _ctc_decode(ids: list[int], chars: list[str]) -> str:
    out, prev = [], 0
    for i in ids:
        if i != prev and i > 1:
            out.append(chars[i - 2])
        prev = i
    return "".join(out).strip()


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
def evaluate(model: nn.Module, loader: DataLoader, chars: list[str], device: torch.device) -> float:
    model.eval()
    edits, total = 0, 0
    for x, ws, _, _, texts in loader:
        lg, ln, _, _ = model(x.to(device), ws.to(device))
        ids = lg.argmax(dim=-1).cpu().tolist()
        for seq, tlen, gt in zip(ids, ln.cpu().tolist(), texts):
            pred = _ctc_decode(seq[:tlen], chars)
            edits += _levenshtein(pred, gt.strip())
            total += max(1, len(gt.strip()))
    return edits / max(1, total)


def main():
    ap = argparse.ArgumentParser(description="Fine-tune Pleias-OCR RecFast or HWRecognizer with CTC loss")
    ap.add_argument("--torch-dir", required=True, help="Path to Pleias-OCR/torch/ directory")
    ap.add_argument("--model", default="rec_hw_latin", choices=["rec_base", "rec_cjk", "rec_rtl", "rec_world", "rec_hw_latin"])
    ap.add_argument("--train", required=True, help="Training JSONL ({image, text})")
    ap.add_argument("--val", default=None, help="Optional validation JSONL")
    ap.add_argument("--out", required=True, help="Output directory for best.safetensors / last.safetensors")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    torch_dir = Path(args.torch_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, chars, is_hw = build_model(torch_dir, args.model)
    model.to(device)
    stoi = {ch: i + 2 for i, ch in enumerate(chars)}

    train_ds = LineDataset(Path(args.train), stoi, is_hw)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=2)
    val_dl = DataLoader(LineDataset(Path(args.val), stoi, is_hw), batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=2) if args.val else None

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, len(train_dl) * args.epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.05)
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)

    best_cer = float("inf")
    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum, steps = 0.0, 0
        for x, ws, tgts, t_lens, _ in train_dl:
            x, ws = x.to(device), ws.to(device)
            lg, ln, _, _ = model(x, ws)
            logp = lg.log_softmax(dim=-1).transpose(0, 1)  # [T, B, V]
            loss = ctc_loss(logp, tgts.to(device), ln.to(device), t_lens.to(device))
            if not math.isfinite(float(loss)):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            loss_sum += float(loss)
            steps += 1
        avg_loss = loss_sum / max(1, steps)
        msg = f"epoch {ep:02d}/{args.epochs} | train_loss={avg_loss:.4f}"
        if val_dl is not None:
            cer = evaluate(model, val_dl, chars, device)
            msg += f" | val_cer={cer*100:.2f}%"
            if cer < best_cer:
                best_cer = cer
                save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(out_dir / "best.safetensors"))
        print(msg, flush=True)

    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(out_dir / "last.safetensors"))
    print(f"Saved checkpoints to {out_dir}")


if __name__ == "__main__":
    main()
