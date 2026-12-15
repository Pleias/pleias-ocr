# Fine-Tuning Pleias-OCR Recognizers

Minimal PyTorch CTC fine-tuning for **printed (`RecFast`)** and **handwritten (`HWRecognizer`)** line recognizers starting from the FP32 `.safetensors` weights in [`PleIAs/Pleias-OCR/torch/`](https://huggingface.co/PleIAs/Pleias-OCR/tree/main/torch), plus drop-in FP32 ONNX re-export.

## 1. Dataset Format (`train.jsonl`, `val.jsonl`)

One JSON object per cropped text line:

```json
{"image": "lines/0001.png", "text": "Historical Swedish cursive line"}
{"image": "lines/0002.png", "text": "Another ground-truth line"}
```

## 2. Fine-Tune

```bash
# Fine-tune Latin handwriting specialist (rec_hw_latin)
python finetune/finetune_rec.py \
  --torch-dir path/to/Pleias-OCR/torch \
  --model rec_hw_latin \
  --train train.jsonl --val val.jsonl \
  --out runs/swedish_hw --epochs 10 --lr 3e-4 --batch-size 32

# Fine-tune printed base recognizer (rec_base)
python finetune/finetune_rec.py \
  --torch-dir path/to/Pleias-OCR/torch \
  --model rec_base \
  --train train.jsonl --val val.jsonl \
  --out runs/custom_printed --epochs 5 --lr 2e-4 --batch-size 64
```

## 3. Re-Export to Drop-In ONNX

```bash
python finetune/export_onnx.py \
  --torch-dir path/to/Pleias-OCR/torch \
  --model rec_hw_latin \
  --weights runs/swedish_hw/best.safetensors \
  --out onnx/rec_hw_latin.onnx
```

Replace the corresponding `.onnx` file inside your local `onnx/` bundle and run `PleiasOCR("onnx/")` immediately — zero code changes required.
