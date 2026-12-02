"""Hand-designed scorers (v4 cells 4 and 11): SnapKV (attention from the document's last `window` tokens), random,
recent, surprisal, the oracle (attention the correct answers paid; it sees the questions), and RDKV's token probe."""
import torch
import torch.nn.functional as F

from ..allocation import pool
from .base import register_scorer


@register_scorer("snapkv")
def snapkv(fp):
    return pool(fp.snap, fp.rt.cfg["pool"])


@register_scorer("oracle")
def oracle(fp):
    return pool(fp.label, fp.rt.cfg["pool"])


@register_scorer("rd_probe")
def rd_probe(fp):
    return F.max_pool1d(F.pad(fp.snap, (2, 2), mode="reflect"), kernel_size=5, stride=1)


@register_scorer("random", kind="doc")
def random_scores(doc):
    rt, N = doc.rt, doc.N
    if rt.cfg.get("legacy_cuda_rng"):
        # v4: a CUDA generator. Its stream depends on the GPU's SM count, so values differ across GPU types.
        g = torch.Generator(device=rt.DEV).manual_seed(doc.seed)
        return torch.rand(rt.NL, rt.KVH, N, generator=g, device=rt.DEV)
    g = torch.Generator().manual_seed(doc.seed)
    return torch.rand(rt.NL, rt.KVH, N, generator=g).to(rt.DEV)


@register_scorer("recent", kind="doc")
def recent(doc):
    rt, N = doc.rt, doc.N
    return torch.arange(N, device=rt.DEV, dtype=torch.float).expand(rt.NL, rt.KVH, N)


@register_scorer("surprisal", kind="doc")
def surprisal(doc):
    rt, N = doc.rt, doc.N
    return pool(doc.rec["surp"].to(rt.DEV).expand(rt.NL, rt.KVH, N).contiguous(), rt.cfg["pool"])
