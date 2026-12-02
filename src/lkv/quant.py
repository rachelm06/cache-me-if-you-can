"""KIVI-style simulated quantization (v4 cell 5): keys per channel (groups of 32 tokens), values per token (groups of
32 channels), asymmetric min-max with an fp16 scale and zero point per group."""
import torch

GROUP = 32
RECIPES = {"fp16": 16, "int4": 4, "int2": 2}        # fixed precisions every token-ranking baseline is tried with


def ratio(bits):
    """Memory per value relative to fp16, including scale and zero point."""
    return 1.0 if bits >= 16 else (bits / 8 + 4 / GROUP) / 2


def fake_quant(x, bits, dim):
    if bits >= 16:
        return x
    xt = x.transpose(dim, -1).float()
    shp, n = xt.shape, xt.shape[-1]
    pad = (-n) % GROUP
    if pad:
        xt = torch.cat([xt, xt[..., -1:].expand(*shp[:-1], pad)], -1)
    g = xt.reshape(*shp[:-1], -1, GROUP)
    mn, mx = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    scale = (mx - mn).clamp(min=1e-8) / (2 ** bits - 1)
    q = ((g - mn) / scale).round().clamp(0, 2 ** bits - 1)
    out = (q * scale + mn).reshape(*shp[:-1], -1)[..., :n]
    return out.to(x.dtype).transpose(dim, -1)
