"""onnxruntime-backed inference for the BS-RoFormer SW ONNX mask graphs.

Session notes from the verification runs (docs/verification.md):
  - CPUExecutionProvider; `intra_op_num_threads` = physical core count was
    the tested setting (14).
  - `enable_cpu_mem_arena=False` advised on memory-constrained hosts.
  - The graph is static (T=1151); the pipeline never calls it with a
    different shape.
  - Zero-padded chunk tails (last chunk of a short clip) are a normal,
    verified input — do NOT add a noise floor to them (the verified eps
    patch makes the forward finite; a 1e-6 guard is actively harmful, see
    docs/quantization.md "ORT/export gotchas" in the experiment report).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .contract import IN_NAME, OUT_NAME, SAMPLE_RATE, STEM_NAMES
from .pipeline import separate, separate_to_dict

__all__ = ["OnnxMaskModel", "Splitter"]


class OnnxMaskModel:
    """Thin ORT wrapper: (4100, 1151) f32 -> (4100, S, 1151) f32.

    num_stems (S) is read from the session's static output shape.
    """

    def __init__(
        self,
        model_path: str | Path,
        num_threads: int | None = None,
        mem_arena: bool = False,
    ):
        import onnxruntime as ort  # deferred: importable without ORT installed

        self.path = str(model_path)
        opts = ort.SessionOptions()
        if num_threads:
            opts.intra_op_num_threads = int(num_threads)
        opts.enable_cpu_mem_arena = bool(mem_arena)
        self.session = ort.InferenceSession(
            self.path, opts, providers=["CPUExecutionProvider"]
        )
        out = self.session.get_outputs()[0]
        shape = out.shape  # ['4100' or 4100, S, 1151]
        self.num_stems = int(shape[1])
        if out.name != OUT_NAME:
            raise ValueError(f"unexpected output name {out.name!r} (want {OUT_NAME!r})")
        ins = self.session.get_inputs()[0]
        if ins.name != IN_NAME:
            raise ValueError(f"unexpected input name {ins.name!r} (want {IN_NAME!r})")

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        (y,) = self.session.run(None, {IN_NAME: x})
        return y


class Splitter:
    """End-to-end 6-stem (or vocals-only) separator.

    model_path: local ONNX file. If repo_id+filename are given instead, the
    file is downloaded via huggingface_hub into the HF cache.

    stem_names: for the 6-stem model use the default STEM_NAMES; for the
    vocals variants pass ("vocals",).
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        repo_id: str | None = None,
        filename: str | None = None,
        stem_names: tuple[str, ...] = STEM_NAMES,
        num_threads: int | None = None,
        mem_arena: bool = False,
    ):
        if model_path is None and not (repo_id and filename):
            raise ValueError("pass model_path, or repo_id + filename")
        if model_path is None:
            from huggingface_hub import hf_hub_download  # deferred

            model_path = hf_hub_download(repo_id, filename)
        self.model = OnnxMaskModel(model_path, num_threads=num_threads, mem_arena=mem_arena)
        self.stem_names = tuple(stem_names)
        if len(self.stem_names) < self.model.num_stems:
            raise ValueError(
                f"model has {self.model.num_stems} stems but only "
                f"{len(self.stem_names)} names given"
            )

    def separate(self, mix: np.ndarray, sr: int = SAMPLE_RATE) -> dict[str, np.ndarray]:
        """(n, 2) f32 @ 44.1 kHz -> {name: (n, 2) f32}.

        Returns a dict keyed by stem name (full order for the 6-stem model;
        {"vocals": ...} for the vocals variants).
        """
        if sr != SAMPLE_RATE:
            raise ValueError(
                f"expected {SAMPLE_RATE} Hz audio, got {sr} Hz — resample first"
            )
        if mix.ndim == 1:
            mix = np.stack([mix, mix], axis=1)  # mono -> duplicated stereo
        if mix.ndim != 2 or mix.shape[1] != 2:
            raise ValueError(f"expected (n, 2) audio, got {mix.shape}")
        mix = mix.astype(np.float32, copy=False)
        out = separate_to_dict(
            mix, self.model, self.model.num_stems, self.stem_names
        )
        return out
