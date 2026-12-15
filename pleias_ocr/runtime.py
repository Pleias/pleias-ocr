"""Pure-ONNX/NumPy runtime helpers (zero PyTorch)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import onnxruntime as ort


def _session_opts(threads: int = 4, no_arena: bool = False) -> ort.SessionOptions:
    so = ort.SessionOptions()
    so.inter_op_num_threads = 1
    if threads and threads > 0:
        so.intra_op_num_threads = int(threads)
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    if no_arena:
        so.enable_cpu_mem_arena = False
    return so


class OrtSession:
    """NumPy-in / NumPy-out ONNX Runtime wrapper."""

    def __init__(self, path: str | Path, threads: int = 4, device: str = "cpu", no_arena: bool = False):
        self.path = str(path)
        prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(self.path, _session_opts(threads, no_arena), providers=prov)
        self.in_names = [i.name for i in self.sess.get_inputs()]

    def __call__(self, *args) -> list[np.ndarray]:
        feed = {k: np.ascontiguousarray(a) for k, a in zip(self.in_names, args)}
        return self.sess.run(None, feed)


class LazyOrtSession:
    """Deferred ONNX session: 0 RAM and 0 startup cost until first invocation."""

    def __init__(self, path: str | Path, threads: int = 4, device: str = "cpu", no_arena: bool = False):
        self.path = str(path)
        self.threads = threads
        self.device = device
        self.no_arena = no_arena
        self._sess: OrtSession | None = None

    @property
    def loaded(self) -> bool:
        return self._sess is not None

    def __call__(self, *args) -> list[np.ndarray]:
        if self._sess is None:
            self._sess = OrtSession(self.path, self.threads, self.device, self.no_arena)
        return self._sess(*args)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x.astype(np.float32, copy=False), -40.0, 40.0)))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    lse = m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))
    return x - lse
