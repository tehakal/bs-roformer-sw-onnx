"""BS-RoFormer SW 6-stem (BS-Rofo-SW-Fixed) — PyTorch reconstruction.

Reference chain (task T3 of the ONNX export experiment):
  - C++ forward: src/BSRoformer.cpp-master/src/model.cpp (BuildBandSplitGraph,
    BuildTransformersGraph, BuildMaskEstimatorGraph) — the verified consumer of
    these exact weights (its CI cross-checks transformer outputs against
    PyTorch golden tensors exported from the original model code).
  - I/O layout: src/BSRoformer.cpp-master/src/inference.cpp
    (PrepareModelInput / PostProcessAndISTFT).
  - Key names: results/T2/ckpt_inventory.txt (1939 keys). Module names below
    mirror the checkpoint keys exactly, so a strict load_state_dict against
    BS-Rofo-SW-Fixed.ckpt needs no renaming.

Graph contract (matches the C++ inference):
  input : (4100, T) f32 — one chunk of complex STFT frames. Per frame,
          4100 rows = 1025 bins x 4, ascending bin order, per bin rows
          [re_L, im_L, re_R, im_R] (freq_indices dummy = arange(2050),
          ch = f % 2, bin = f // 2, values [re, im]).
  output: (4100, 6, T) f32 — complex masks (re/im row pairs) per stem,
          same row order as the input. The pipeline multiplies mask x STFT
          and does ISTFT downstream (T4/T7); that is NOT part of this model.

Semantics (eval mode; the config dropouts are no-ops and stay off):
  band split  per band b (f_b bins): rows 4*f_b -> RMSNorm(eps=1e-12, gamma)
              -> Linear(4*f_b -> dim, bias)  -> stack -> (dim, F, T)
  12 blocks   each: TIME attention (seq = T frames, batch = F bands,
              positions 0..T-1) then FREQ attention (seq = F bands,
              batch = T frames, positions 0..F-1), each sub-layer =
              RMSNorm(gamma) -> QKV W(1536, dim) no bias -> split 8x64 ->
              RoPE(normal, base 10000) on Q,K only -> full attention,
              scale 1/sqrt(64) -> per-head sigmoid gate
              G = sigmoid(W_g(8, dim) h + b_g) on the NORMED input,
              broadcast over head_dim -> to_out Linear(512 -> dim) no bias
              -> residual; then FF = RMSNorm(gamma) -> Linear(dim -> 4*dim,
              bias) -> GELU(exact erf) -> Linear(4*dim -> dim, bias)
              -> residual.
  final     RMSNorm(eps=1e-12, gamma) over dim
  masks     per stem, per band: x[:, b, :] -> Linear(dim -> 4*dim, bias)
              -> tanh -> Linear(4*dim -> 2*4*f_b, bias) -> GLU:
              a * sigmoid(b) over the last-dim halves -> (4*f_b, T)
              -> concat bands -> (4100, T) -> stack stems -> (4100, 6, T)

  skip_connection flag: when true, each block's output is added at the top
  of every later block (model.cpp ~L404). False in this checkpoint.

RoPE note: the C++ calls ggml_rope_ext(..., GGML_ROPE_TYPE_NORMAL, n_dims=64,
base=10000); the checkpoint's rotary_embed.freqs buffers (32,) =
10000**(-arange(0, 64, 2)/64) are loaded as plain buffers and are what this
model consumes (self-checked against that formula in the T3 test; the C++
recomputes the same base-10000 frequencies internally). The rotation is the
"normal" RoPE convention: adjacent pairs (2i, 2i+1) rotated by
pos * 10000**(-i/32).

ONNX export readiness (T5): only standard ops (matmul/softmax/sigmoid/
tanh/gelu/concat/slice/reshape), no in-place ops, no data-dependent control
flow, no Python-side weight lookups. The Python loops over the 62 bands and
6 stems unroll to static graph ops at export time.
"""

import torch
import torch.nn as nn

__all__ = ["BSRoformerSW"]


class RMSNorm(nn.Module):
    """Gamma-only RMSNorm over the last dim, eps=1e-12 (ggml_rms_norm + mul).

    Parameter name `gamma` matches every norm key in the checkpoint
    (band_split.to_features.{b}.0.gamma, *.norm.gamma, *.net.0.gamma,
    final_norm.gamma).
    """

    def __init__(self, dim, eps=1e-12):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        var = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.gamma


class RotaryEmbedding(nn.Module):
    """RoPE frequencies: 1/(base ** arange(0, dim, 2)/dim), shape (dim//2,).

    Loaded from the checkpoint (the C++ forward does not consume these
    buffers; it uses base 10000 internally — identical values).
    """

    def __init__(self, dim, freq_base=10000.0):
        super().__init__()
        self.register_buffer(
            "freqs",
            1.0 / (freq_base ** (torch.arange(0, dim, 2).float() / dim)),
        )


def apply_rope(x, pos, freqs):
    """RoPE "normal": rotate adjacent pairs (2i, 2i+1) of each head vector.

    x: (B, H, S, D) f32, pos: (S,) f32, freqs: (D//2,) f32 with
    freqs[i] = 10000**(-i/32) (D=64).
    y[2i]   = x[2i]   * cos(pos*freqs[i]) - x[2i+1] * sin(pos*freqs[i])
    y[2i+1] = x[2i+1] * cos(pos*freqs[i]) + x[2i]   * sin(pos*freqs[i])
    """
    B, H, S, D = x.shape
    ang = pos[:, None] * freqs[None, :]  # (S, D//2)
    cos = ang.cos()[None, None, :, :]  # (1, 1, S, D//2)
    sin = ang.sin()[None, None, :, :]
    x1, x2 = x.reshape(B, H, S, D // 2, 2).unbind(dim=-1)  # each (B, H, S, D//2)
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.stack((y1, y2), dim=-1).reshape(B, H, S, D)


class GatedRoPEAttention(nn.Module):
    """Gated multi-head attention with RoPE (ckpt: layers.{l}.{t}.layers.0.0).

    norm(gamma) -> to_qkv(no bias) -> RoPE on Q,K -> full scaled attention
    -> per-head sigmoid gate (from the normed input) -> to_out(no bias)
    -> residual add.
    """

    def __init__(self, dim, heads=8, dim_head=64):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        inner = heads * dim_head
        self.scale = dim_head ** -0.5
        self.norm = RMSNorm(dim)
        self.rotary_embed = RotaryEmbedding(dim_head)
        self.to_qkv = nn.Linear(dim, 3 * inner, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(inner, dim, bias=False))

    def forward(self, x, pos):
        # x: (B, S, dim); pos: (S,) f32
        B, S, _ = x.shape
        xn = self.norm(x)
        q, k, v = self.to_qkv(xn).split(self.heads * self.dim_head, dim=-1)
        view = (B, S, self.heads, self.dim_head)
        q = q.view(*view).transpose(1, 2)  # (B, H, S, dim_head)
        k = k.view(*view).transpose(1, 2)
        v = v.view(*view).transpose(1, 2)
        freqs = self.rotary_embed.freqs
        q = apply_rope(q, pos, freqs)
        k = apply_rope(k, pos, freqs)
        attn = torch.softmax((q * self.scale) @ k.transpose(-1, -2), dim=-1)
        o = attn @ v  # (B, H, S, dim_head)
        gates = torch.sigmoid(self.to_gates(xn))  # (B, S, H)
        o = o * gates.unsqueeze(-1).transpose(1, 2)  # (B, H, S, 1)
        o = o.transpose(1, 2).reshape(B, S, -1)
        return x + self.to_out(o)


class FeedForward(nn.Module):
    """GELU FF with internal RMSNorm (ckpt: layers.{l}.{t}.layers.0.1.net).

    net = [0] RMSNorm, [1] Linear(dim -> 4*dim), [2] GELU, [3] Dropout,
    [4] Linear(4*dim -> dim), [5] Dropout — parameter indices 0/1/4 match
    the checkpoint keys. nn.GELU() is the exact erf variant (ggml_gelu_erf).
    Dropout is a no-op in eval (config dropouts must be off).
    """

    def __init__(self, dim, mlp_expansion=4, dropout=0.1):
        super().__init__()
        hidden = dim * mlp_expansion
        self.net = nn.Sequential(
            RMSNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(x)


class TimeFreqBlock(nn.Module):
    """One attention sub-layer + one FF sub-layer (ckpt: layers.{l}.{t}).

    Ckpt layout: layers.{l}.{t}.layers.0 = [attention, FF] where the attention
    carries norm/rotary_embed/to_qkv/to_gates/to_out (layers.{l}.{t}.layers.0.0.*)
    and the FF carries .net (layers.{l}.{t}.layers.0.1.net.*).
    """

    def __init__(self, dim, heads=8, dim_head=64, mlp_expansion=4, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        GatedRoPEAttention(dim, heads, dim_head),
                        FeedForward(dim, mlp_expansion, dropout),
                    ]
                )
            ]
        )

    def forward(self, x, pos):
        x = self.layers[0][0](x, pos)
        return self.layers[0][1](x)


class BandSplit(nn.Module):
    """Per band b: rows 4*f_b -> RMSNorm(gamma) -> Linear(->dim, bias).

    Ckpt: band_split.to_features.{b} = Sequential(RMSNorm, Linear).
    Input (4100, T) with rows in ascending bin order -> (F, T, dim).
    """

    def __init__(self, freqs_per_bands, dim):
        super().__init__()
        self.freqs_per_bands = list(freqs_per_bands)
        self.to_features = nn.ModuleList(
            [
                nn.Sequential(RMSNorm(4 * f), nn.Linear(4 * f, dim))
                for f in self.freqs_per_bands
            ]
        )

    def forward(self, x):
        # x: (4100, T) -> (F, T, dim)
        # Per band: rows 4*f are the feature axis — norm over them, i.e. the
        # last dim after the transpose (ggml_rms_norm over the 4*f axis).
        out = []
        offset = 0
        for f, layer in zip(self.freqs_per_bands, self.to_features):
            xb = x[offset : offset + 4 * f, :].t()  # (T, 4*f)
            out.append(layer(xb))  # (T, dim)
            offset += 4 * f
        return torch.stack(out, dim=0)  # (F, T, dim)


class MaskEstimator(nn.Module):
    """Per-stem mask head. Ckpt: mask_estimators.{s}.

    Per band b (ckpt to_freqs.{b}.0.{0,2}): Linear(dim -> 4*dim, bias)
    -> tanh -> Linear(4*dim -> 2*4*f_b, bias) -> GLU over the last-dim
    halves: a * sigmoid(b) -> (T, 4*f_b) mask rows for that band.
    """

    def __init__(self, freqs_per_bands, dim, mlp_expansion=4):
        super().__init__()
        hidden = dim * mlp_expansion
        self.to_freqs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Sequential(
                        nn.Linear(dim, hidden),
                        nn.Tanh(),
                        nn.Linear(hidden, 8 * f),
                    )
                )
                for f in freqs_per_bands
            ]
        )

    def forward(self, x, b, f):
        # x: (T, dim) for band b (f bins) -> (T, 4*f) complex mask rows
        y = self.to_freqs[b](x)  # (T, 8*f)
        a, b_ = y.split(4 * f, dim=-1)
        return a * torch.sigmoid(b_)


class BSRoformerSW(nn.Module):
    """BS-RoFormer SW 6-stem. forward: (4100, T) f32 -> (4100, 6, T) f32."""

    def __init__(
        self,
        dim=256,
        depth=12,
        heads=8,
        dim_head=64,
        mlp_expansion_factor=4,
        num_stems=6,
        freqs_per_bands=(2,) * 1025,
        mask_estimator_depth=2,
        skip_connection=False,
        attn_dropout=0.1,
        ff_dropout=0.1,
    ):
        super().__init__()
        # This checkpoint's mask head is exactly 2 linears per band
        # (mask_estimator_depth=2 in the yaml; the C++ detects 2 by probing).
        if mask_estimator_depth != 2:
            raise ValueError("only mask_estimator_depth=2 is implemented for this ckpt")
        freqs = list(freqs_per_bands)
        if sum(freqs) != 1025:
            raise ValueError(f"freqs_per_bands must sum to 1025, got {sum(freqs)}")
        self.freqs_per_bands = freqs
        self.depth = depth
        self.num_stems = num_stems
        self.skip_connection = bool(skip_connection)

        self.band_split = BandSplit(freqs, dim)
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        TimeFreqBlock(dim, heads, dim_head, mlp_expansion_factor, attn_dropout),
                        TimeFreqBlock(dim, heads, dim_head, mlp_expansion_factor, ff_dropout),
                    ]
                )
                for _ in range(depth)
            ]
        )
        self.final_norm = RMSNorm(dim)
        self.mask_estimators = nn.ModuleList(
            [MaskEstimator(freqs, dim, mlp_expansion_factor) for _ in range(num_stems)]
        )

    @classmethod
    def from_yaml(cls, path):
        """Build from the BS-Rofo-SW-Fixed.yaml `model:` section."""
        import yaml

        with open(path) as f:
            cfg = yaml.full_load(f)["model"]
        return cls(
            dim=int(cfg["dim"]),
            depth=int(cfg["depth"]),
            heads=int(cfg["heads"]),
            dim_head=int(cfg["dim_head"]),
            mlp_expansion_factor=int(cfg["mlp_expansion_factor"]),
            num_stems=int(cfg["num_stems"]),
            freqs_per_bands=tuple(int(x) for x in cfg["freqs_per_bands"]),
            mask_estimator_depth=int(cfg["mask_estimator_depth"]),
            skip_connection=bool(cfg.get("skip_connection", False)),
            attn_dropout=float(cfg.get("attn_dropout", 0.1)),
            ff_dropout=float(cfg.get("ff_dropout", 0.1)),
        )

    def forward(self, x):
        # x: (4100, T) f32 — rows: per bin [re_L, im_L, re_R, im_R], bins ascending
        T = x.shape[1]
        x = self.band_split(x)  # (F, T, dim)

        skip_outputs = []
        pos_time = torch.arange(T, dtype=torch.float32, device=x.device)
        pos_freq = torch.arange(len(self.freqs_per_bands), dtype=torch.float32, device=x.device)

        for l in range(self.depth):
            if self.skip_connection:
                for s in skip_outputs:
                    x = x + s
            # TIME: batch = F bands, seq = T frames, positions 0..T-1
            x = self.layers[l][0](x, pos_time)
            # FREQ: batch = T frames, seq = F bands, positions 0..F-1
            x = self.layers[l][1](x.transpose(0, 1), pos_freq).transpose(0, 1)
            if self.skip_connection:
                skip_outputs.append(x)

        x = self.final_norm(x)  # (F, T, dim), normed over dim

        stem_outs = []
        for s in range(self.num_stems):
            bands = []
            for b, f in enumerate(self.freqs_per_bands):
                m = self.mask_estimators[s](x[b, :, :], b, f)  # (T, 4*f)
                bands.append(m.transpose(0, 1))  # (4*f, T)
            stem_outs.append(torch.cat(bands, dim=0))  # (4100, T)
        return torch.stack(stem_outs, dim=1)  # (4100, 6, T)
