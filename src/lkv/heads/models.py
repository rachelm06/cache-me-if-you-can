"""The two heads (v4 cell 6): a ranking head (one importance score per token, per layer and KV head) and the precision
head (utilities for evict / int2 / int4 / int8 per token, per layer and KV head). Both read the hidden states of
layer FEAT."""
import torch.nn as nn


class RankHead(nn.Module):
    def __init__(self, D, hidden, n_out):
        super().__init__()
        h = hidden
        self.net = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, h), nn.GELU(),
                                 nn.Linear(h, h), nn.GELU(), nn.Linear(h, n_out))

    def forward(self, feats):
        return self.net(feats)


class AllocHead(nn.Module):
    def __init__(self, D, hidden, NL, KVH):
        super().__init__()
        self.NL, self.KVH = NL, KVH
        self.net = RankHead(D, hidden, NL * KVH * 4).net

    def forward(self, feats):                       # [N, D] -> utilities [NL, KVH, N, 4]
        return self.net(feats).view(-1, self.NL, self.KVH, 4).permute(1, 2, 0, 3)


def rank_scores(head, feats, NL, KVH):              # [N, D] -> [NL, KVH, N]
    return head(feats).T.reshape(NL, KVH, -1)


def head_loss(scores, label, sink):
    """Per (layer, head): cross-entropy between softmax(scores) over tokens and the normalized labels."""
    S = sink
    y = label[:, :, S:]
    y = y / y.sum(-1, keepdim=True).clamp(min=1e-12)
    return -(y * scores[:, :, S:].log_softmax(-1)).sum(-1).mean()


def coverage(scores, label, sink, frac=0.1):
    """Share of label mass inside the top `frac` tokens by score."""
    S = sink
    sc, y = scores[:, :, S:], label[:, :, S:]
    top = sc.topk(max(1, int(frac * sc.shape[-1])), -1).indices
    return (y.gather(-1, top).sum(-1) / y.sum(-1).clamp(min=1e-12)).mean().item()


def keep_score(u):
    return u[..., 1:].logsumexp(-1) - u[..., 0]
