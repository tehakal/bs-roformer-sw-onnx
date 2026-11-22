"""BS-RoFormer SW ONNX: verified inference pipeline + export tooling.

Inference (this package):
  from bsroformer_sw_onnx import Splitter
  s = Splitter(repo_id="koidn/bs-roformer-sw-onnx")
  stems = s.separate(mix44k_stereo)   # dict name -> (n, 2) f32

Weights: https://huggingface.co/koidn/bs-roformer-sw-onnx
Export:  ./export/ (regenerates every published artifact)
"""

from . import contract
from .infer import OnnxMaskModel, Splitter
from .pipeline import process_chunk, separate, separate_to_dict

__version__ = "0.1.0"

__all__ = [
    "Splitter",
    "OnnxMaskModel",
    "process_chunk",
    "separate",
    "separate_to_dict",
    "contract",
    "__version__",
]
