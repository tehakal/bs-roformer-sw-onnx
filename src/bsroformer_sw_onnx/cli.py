"""Command-line interface: `bsroformer-split`.

Examples:
  bsroformer-split song.wav --model bs_roformer_sw6.onnx --out-dir stems/
  bsroformer-split song.wav --repo koidn/bs-roformer-sw-onnx \
      --file vocals/bs_roformer_sw6_vocals_fp32.onnx --out-dir stems/
  bsroformer-split song.wav --model bs_roformer_sw6.onnx --stems vocals,guitar
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from .contract import SAMPLE_RATE
from .infer import Splitter


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="bsroformer-split",
        description="BS-RoFormer SW source separation (ONNX/onnxruntime CPU).",
    )
    ap.add_argument("input", help="input WAV (44.1 kHz stereo, any subtype)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", help="local path to a .onnx from the HF repo")
    src.add_argument("--repo", help="HF repo id (default koidn/bs-roformer-sw-onnx)")
    ap.add_argument(
        "--file",
        default="bs_roformer_sw6.onnx",
        help="filename inside --repo (default: the 6-stem fp32)",
    )
    ap.add_argument("--out-dir", default="stems", help="output directory")
    ap.add_argument(
        "--stems",
        default=None,
        help="comma-separated stem names to write (default: all)",
    )
    ap.add_argument("--threads", type=int, default=None, help="ORT intra-op threads")
    ap.add_argument(
        "--mem-arena",
        action="store_true",
        help="enable the ORT CPU memory arena (disabled by default)",
    )
    args = ap.parse_args(argv)

    mix, sr = sf.read(args.input, dtype="float32", always_2d=True)
    if sr != SAMPLE_RATE:
        print(
            f"error: {args.input} is {sr} Hz; this model needs {SAMPLE_RATE} Hz "
            f"(resample first)",
            file=sys.stderr,
        )
        return 2
    n = mix.shape[0]

    if args.model:
        splitter = Splitter(
            model_path=args.model,
            num_threads=args.threads,
            mem_arena=args.mem_arena,
        )
    else:
        splitter = Splitter(
            repo_id=args.repo or "koidn/bs-roformer-sw-onnx",
            filename=args.file,
            num_threads=args.threads,
            mem_arena=args.mem_arena,
        )

    t0 = time.time()
    stems = splitter.separate(mix, sr=sr)
    wall = time.time() - t0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = (
        [s.strip() for s in args.stems.split(",") if s.strip()]
        if args.stems
        else list(stems)
    )
    missing = [s for s in wanted if s not in stems]
    if missing:
        print(
            f"error: unknown stem(s) {missing}; this model produces {list(stems)}",
            file=sys.stderr,
        )
        return 2
    for name in wanted:
        p = out_dir / f"{name}.wav"
        sf.write(str(p), stems[name], SAMPLE_RATE, subtype="FLOAT")
        print(f"  {name:6s} {n / SAMPLE_RATE:8.3f} s -> {p}")
    print(
        f"done: {len(wanted)} stem(s) in {wall:.1f} s wall "
        f"({wall / max(n / SAMPLE_RATE, 1e-9):.2f}x realtime)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
