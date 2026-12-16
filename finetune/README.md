# Fine-Tuning Pleias-OCR Recognizers

Minimal PyTorch CTC fine-tuning for **printed (`RecFast`)** and **handwritten (`HWRecognizer`)** line recognizers starting from the base FP32 `.safetensors` weights in [`PleIAs/Pleias-OCR/torch/`](https://huggingface.co/PleIAs/Pleias-OCR/tree/main/torch) or [`PleIAs/Pleias-OCR-Extended/torch/`](https://huggingface.co/PleIAs/Pleias-OCR-Extended/tree/main/torch), plus drop-in FP32 ONNX re-export.

`finetune_rec.py` accepts three training data formats out of the box:
- **Hugging Face datasets** (e.g. `PleIAs/synth-hebrew`)
- **Local Parquet files or shard directories** (`image`/`img` + `text`)
- **JSONL manifests** (`{"image": "lines/0001.png", "text": "..."}`)

For RTL models (`rec_rtl`, `rec_hw_rtl`), logical UTF-8 strings are automatically converted to visual LTR order for CTC training and converted back to logical order during evaluation.

## Example: Synthetic Medieval Hebrew Fine-Tuning (`PleIAs/synth-hebrew`)

[`PleIAs/synth-hebrew`](https://huggingface.co/datasets/PleIAs/synth-hebrew) contains **50,000 synthetic medieval Hebrew manuscript lines** (`~273 MB`, 10 shards) rendered from commercial-clean public-domain Hebrew and Aramaic texts (Westminster Leningrad Codex, Targum Onkelos, Midrash/Rashi — zero BiblIA transcriptions) using character/bigram glyph masks extracted from public-domain medieval Hebrew folios (including non-test BiblIA training folios, strictly excluding the 19-page official BiblIA test split).

Fine-tuning the base `5.6M`-parameter `rec_hw_rtl` specialist from `PleIAs/Pleias-OCR-Extended` cold on this 50k synthetic dataset (`4,000` steps, **~4 minutes on 1 H100**) transfers directly to the held-out **BiblIA** official test split (19 pages / 953 lines across Ashkenazy, Italian, and Sephardi scripts — zero test pages, glyph masks, or transcriptions seen):

| Step | Time (1× H100) | BiblIA Official Test (Raw CER) | BiblIA Official Test (No `[]/` markup) |
|---|---:|---:|---:|
| `0` (base `rec_hw_rtl`, zero-shot) | `0s` | `83.40%` | `83.35%` |
| `1,000` | `2.5 min` | `9.42%` | — |
| `2,000` | `3.0 min` | `8.72%` | — |
| `4,000` (`best.safetensors`) | **`4.0 min`** | **`8.46%`** | **`7.42%`** |

*(Per-family NoMarkup CER at step 4,000: Sephardi `6.35%`, Ashkenazy `8.42%`, Italian `13.41%`; `BIBLIA-BAL` 1,599 lines: `90.25%` → `10.61%` Raw / `9.60%` NoMarkup.)*

### Reproduce in 2 Commands

```bash
pip install "pleias-ocr[torch] @ git+https://github.com/Pleias/pleias-ocr" datasets

# 1. Fine-tune base rec_hw_rtl directly from HF weights + HF synthetic dataset (~4 min on 1 H100)
python finetune/finetune_rec.py \
  --torch-dir PleIAs/Pleias-OCR-Extended \
  --model rec_hw_rtl \
  --train PleIAs/synth-hebrew \
  --out runs/hebrew_medieval \
  --steps 4000 --eval-every 1000 --batch-size 64 --lr 3e-4 --aug-p 0.20

# 2. Export to a drop-in FP32 ONNX replacement
python finetune/export_onnx.py \
  --torch-dir PleIAs/Pleias-OCR-Extended \
  --model rec_hw_rtl \
  --weights runs/hebrew_medieval/best.safetensors \
  --out onnx/rec_hw_rtl.onnx
```

Replace `onnx/rec_hw_rtl.onnx` in your local `Pleias-OCR-Extended/onnx/` bundle and run `PleiasOCR("onnx/")` immediately — zero inference code changes required.

---

## Custom JSONL Fine-Tuning (Latin Handwriting & Print)

Prepare `train.jsonl` and `val.jsonl` with one JSON object per cropped text line:

```json
{"image": "lines/0001.png", "text": "Historical Swedish cursive line"}
{"image": "lines/0002.png", "text": "Another ground-truth line"}
```

```bash
# Fine-tune Latin handwriting specialist (rec_hw_latin, 8.8M)
python finetune/finetune_rec.py \
  --torch-dir PleIAs/Pleias-OCR \
  --model rec_hw_latin \
  --train train.jsonl --val val.jsonl \
  --out runs/latin_hw --epochs 10 --lr 3e-4 --batch-size 32

# Fine-tune printed base recognizer (rec_base, 2.8M)
python finetune/finetune_rec.py \
  --torch-dir PleIAs/Pleias-OCR \
  --model rec_base \
  --train train.jsonl --val val.jsonl \
  --out runs/custom_printed --epochs 5 --lr 2e-4 --batch-size 64

# Re-export to drop-in FP32 ONNX
python finetune/export_onnx.py \
  --torch-dir PleIAs/Pleias-OCR \
  --model rec_hw_latin \
  --weights runs/latin_hw/best.safetensors \
  --out onnx/rec_hw_latin.onnx
```
