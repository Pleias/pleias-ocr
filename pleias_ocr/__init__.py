"""Pleias-OCR: pure-FP32 ONNX/NumPy modular document OCR (zero PyTorch required)."""
from .ancient import PleiasAncientOCR
from .engine import PleiasOCR
from .gpu import PleiasOCRGPU
from .layout import to_markdown
from .music import PleiasMusicOMR

__version__ = "2.1.1"
__all__ = [
    "PleiasOCR",
    "PleiasOCRGPU",
    "PleiasMusicOMR",
    "PleiasAncientOCR",
    "to_markdown",
    "__version__",
]
