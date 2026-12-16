 <p align="center">
<img src="assets/pleias_ocr.png" alt="Pleias-OCR" width="320">
</p>

This repo holds the official inference and fine-tuning support for [PleIAs/Pleias-OCR](https://huggingface.co/PleIAs/Pleias-OCR) (28.3M modular document OCR) and [PleIAs/Pleias-OCR-Extended](https://huggingface.co/PleIAs/Pleias-OCR-Extended) (59.9M with lazy specialists for CJK/RTL/World handwriting, sheet music OMR, and 22 historical scripts + IPA). Both models run on CPU with pure FP32 ONNX Runtime (zero PyTorch required) and can scale on GPU for high-throughput use cases via `PleiasOCRGPU`, and also supports native PyTorch `.safetensors` inference (`PleiasOCRTorch`) and CTC fine-tuning (`finetune/`).

In contrast with VLM models, Pleias-OCR inference relies on routing small specialized models. Consequently, it's possible to significantly enhance performance on specific document collections by disabling entirely some routers or implementing additional heuristics for preprocessing. Modern AI Agents should be able to set up optimal corpus parameters easily using the information available on this repo.

Due to their compressed size, Pleias-OCR models can be finetuned and adapted at a very low GPU cost. We recommend to use SYNTH-OCR as replay data to mitigate catastrophic forgetting. We further provide a finetuning demo adapting `PleIAs/Pleias-OCR-Extended`'s `5.6M`-parameter handwritten recognizer for right-to-left languages to medieval hebrew handwritting. In 4 minutes on one h100, performance on the BiblIA benchmarks goes from 83.4% CER to less than 8%, yielding usable text for indexation purposes.

![Synthetic medieval Hebrew fine-tuning curve](assets/finetune_hebrew_curve.png)

## Installation

```bash
pip install git+https://github.com/Pleias/pleias-ocr
# Optional GPU ONNX Runtime:
pip install "pleias-ocr[gpu] @ git+https://github.com/Pleias/pleias-ocr"
# Optional PyTorch (for PleiasOCRTorch & finetune/):
pip install "pleias-ocr[torch] @ git+https://github.com/Pleias/pleias-ocr"
```

## Quickstart (Python)

```python
from pleias_ocr import PleiasOCR

# Auto-downloads ONNX weights from Hugging Face (or pass a local onnx/ directory)
ocr = PleiasOCR.from_pretrained("PleIAs/Pleias-OCR", threads=4)
# For Extended (adds lazy CJK/RTL/World handwriting specialists):
# ocr = PleiasOCR.from_pretrained("PleIAs/Pleias-OCR-Extended", threads=4)

res = ocr.predict_file("page.png")
print(res["markdown"])
```

### Routing & Crop Overrides

For domain-specific archives (e.g. historical Swedish cursive line crops, pure CJK/Arabic batches, or tight single-line strips), you can bypass automatic routing directly:

```python
# Isolated historical Latin handwriting line crop:
res = ocr.predict_file("line.png", script="latin", handwriting=True, single_line=True)

# Force printed Thai/Indic/SE-Asian script:
res = ocr.predict_file("thai_form.png", script="world", handwriting=False)
```

### Extended Specialist Readers (Sheet Music & Historical Scripts)

```python
from pleias_ocr import PleiasMusicOMR, PleiasAncientOCR

omr = PleiasMusicOMR.from_pretrained("PleIAs/Pleias-OCR-Extended", threads=4)
score = omr.predict_file("score.png")
print(score["abc"])       # ABC 2.1
print(score["musicxml"])  # MusicXML

ancient = PleiasAncientOCR.from_pretrained("PleIAs/Pleias-OCR-Extended", threads=4)
folio = ancient.predict_file("voynich_f10r.jpg")
print(folio["text"])
```

### CLI

```bash
pleias-ocr --model-dir PleIAs/Pleias-OCR --images pages/ --out out/
pleias-ocr --model-dir PleIAs/Pleias-OCR-Extended --images lines/ --script latin --handwriting true --single-line true --out out/
```

## License

Code and weights under **MIT License** (`pleias_ocr/omr_runtime` and `pleias_ocr/musicxml2abc.py` are Apache-2.0).
