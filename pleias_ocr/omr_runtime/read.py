"""Lightweight Reading dataclass for pure-ONNX OMR inference (zero PyTorch)."""
from __future__ import annotations

from dataclasses import dataclass, field
from . import front


@dataclass
class Reading:
    layout: front.Layout
    tok: dict
    attn: dict = field(default_factory=dict)
