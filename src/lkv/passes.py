"""Model passes (v4 cell 4): prefill, teacher-forced answers (one at a time or batched), greedy answers, oracle
attention labels, and the full model's graded answers. A cache is a tuple over layers of (keys, values), each
[1, KVH, tokens, head_dim]; it is never modified by asking questions on it."""
from __future__ import annotations

import math
from contextlib import ExitStack

import torch
import torch.nn.functional as F
from transformers import DynamicCache


@torch.no_grad()
def prefill(rt, ids, qnorm=False):
    """Full-precision prefill. Returns cache, head features [N, D] (hidden states at layer FEAT), SnapKV scores
    [NL, KVH, N] (attention from the document's last `window` tokens), surprisal [N] = -log p(token | text before),
    and with qnorm=True the RDKV channel weights [NL, KVH, head_dim] (else None)."""
    from kvpress.utils import get_prerope_query_states
    from transformers.models.qwen2.modeling_qwen2 import rotate_half

    model, DEV, KVH, G, FEAT = rt.model, rt.DEV, rt.KVH, rt.G, rt.FEAT
    W, N = rt.cfg["window"], len(ids)
    x = torch.tensor([ids], device=DEV)
    cache, qn = DynamicCache(), {}

    def capture(module, args, kwargs):              # RDKV: norms of the window's RoPE queries, per KV head and channel
        hidden = kwargs["hidden_states"]
        if hidden.shape[1] == W:
            q = get_prerope_query_states(module, hidden)
            cos, sin = kwargs["position_embeddings"]
            q = (q * cos.unsqueeze(1) + rotate_half(q) * sin.unsqueeze(1))[0].float()
            qn[module.layer_idx] = q.reshape(KVH, G, q.shape[-2], q.shape[-1]).square().sum((1, 2)).sqrt()

    with ExitStack() as stack:
        if qnorm:
            for layer in model.model.layers:
                handle = layer.self_attn.register_forward_pre_hook(capture, with_kwargs=True)
                stack.callback(handle.remove)
        o1 = model.model(x[:, :N - W], past_key_values=cache, use_cache=True, output_hidden_states=True)
        with rt.attention_backend("eager"):
            o2 = model.model(x[:, N - W:], past_key_values=cache, use_cache=True, output_hidden_states=True,
                             output_attentions=True, position_ids=torch.arange(N - W, N, device=DEV)[None])
    feats = torch.cat([o1.hidden_states[FEAT][0], o2.hidden_states[FEAT][0]]).float()
    snap = torch.stack([a[0].float().sum(1).view(KVH, G, N).mean(1) for a in o2.attentions])
    h = torch.cat([o1.hidden_states[-1][0], o2.hidden_states[-1][0]])
    surp = torch.zeros(N, device=DEV)
    for s0 in range(0, N - 1, 1024):
        s1 = min(s0 + 1024, N - 1)
        logp = model.lm_head(h[s0:s1]).float().log_softmax(-1)
        surp[s0 + 1:s1 + 1] = -logp.gather(-1, x[0, s0 + 1:s1 + 1, None])[:, 0]
    legacy = cache.to_legacy_cache()
    channels = None
    if qnorm:
        channels = torch.stack([qn[l] * k[0].float().square().sum(1).sqrt() / math.sqrt(k.shape[-1])
                                for l, (k, _) in enumerate(legacy)])
    return legacy, feats, snap, surp, channels


def answer_logits(rt, cache, N, ctx, ans, attn=False):
    """Teacher-forced pass of question + answer on top of a document cache (never modified).
    attn=True also returns attentions (and runs the eager attention path, which supports gradients)."""
    s = ctx + ans
    pos = torch.arange(N, N + len(s), device=rt.DEV)[None]
    with rt.attention_backend("eager" if attn else "sdpa"):
        out = rt.model(torch.tensor([s], device=rt.DEV), past_key_values=DynamicCache.from_legacy_cache(cache),
                       position_ids=pos, use_cache=True, output_attentions=attn)
    return out.logits[0, len(ctx) - 1:len(s) - 1].float(), out


@torch.no_grad()
def ask(rt, cache, N, ctx, ans):
    """exact = every answer token is the model's top prediction (the compressed model reproduces it)."""
    logits, _ = answer_logits(rt, cache, N, ctx, ans)
    tgt = torch.tensor(ans, device=rt.DEV)
    return dict(exact=bool((logits.argmax(-1) == tgt).all()), nll=F.cross_entropy(logits, tgt).item())


@torch.no_grad()
def ask_batch(rt, cache, N, qs):
    """ask() for all of a document's questions, several per forward pass. Questions are right-padded into one
    batch; causal attention means no real token ever sees the padding, so each result matches ask() (checked in
    the sanity checks). For a masked cache, call inside `with Masked(...)`. Halves the batch on out-of-memory."""
    out, i = [], 0
    while i < len(qs):
        bs = rt.ask_batch_size
        try:
            out += _ask_chunk(rt, cache, N, qs[i:i + bs])
            i += bs
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            rt.ask_batch_size = max(1, bs // 2)
            print(f"out of GPU memory: now {rt.ask_batch_size} questions per forward pass")
    return out


def _ask_chunk(rt, cache, N, chunk):
    tok, DEV = rt.tok, rt.DEV
    seqs = [ctx + ans for ctx, ans in chunk]
    B, L = len(seqs), max(map(len, seqs))
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    x = torch.full((B, L), pad, dtype=torch.long, device=DEV)
    for j, s in enumerate(seqs):
        x[j, :len(s)] = torch.tensor(s, device=DEV)
    past = DynamicCache.from_legacy_cache(tuple((k.expand(B, -1, -1, -1), v.expand(B, -1, -1, -1)) for k, v in cache))
    pos = torch.arange(N, N + L, device=DEV)[None].repeat(B, 1)
    logits = rt.model(x, past_key_values=past, position_ids=pos, use_cache=True).logits
    res = []
    for j, (ctx, ans) in enumerate(chunk):
        lg = logits[j, len(ctx) - 1:len(ctx) + len(ans) - 1].float()
        tgt = torch.tensor(ans, device=DEV)
        res.append(dict(exact=bool((lg.argmax(-1) == tgt).all()), nll=F.cross_entropy(lg, tgt).item()))
    return res


@torch.no_grad()
def greedy_answer(rt, cache, N, ctx, max_new=12):
    tok, DEV = rt.tok, rt.DEV
    c = DynamicCache.from_legacy_cache(cache)
    x, pos, out = torch.tensor([ctx], device=DEV), N, []
    for _ in range(max_new):
        o = rt.model(x, past_key_values=c, use_cache=True,
                     position_ids=torch.arange(pos, pos + x.shape[1], device=DEV)[None])
        pos += x.shape[1]
        t = o.logits[0, -1].argmax().item()
        if t in rt.stop_ids or "\n" in tok.decode([t]):
            break
        out.append(t)
        x = torch.tensor([[t]], device=DEV)
    return out


def attn_to_doc(rt, out, N):
    """Max attention any question/answer token pays to each document token, per layer and KV head."""
    KVH, G = rt.KVH, rt.G
    return torch.stack([a[0, :, :, :N].float().amax(1).view(KVH, G, N).amax(1) for a in out.attentions])


@torch.no_grad()
def full_model_questions(rt, facts, cache, N, grade):
    """The full model answers every question greedily; answers graded correct are kept as teacher-forced targets,
    as token ids (never decoded and re-encoded). `grade(pred_text, fact) -> bool`. Returns kept facts,
    (question ids, answer ids), and all grades as (gold, pred, ok)."""
    kept, qs, grades = [], [], []
    for f in facts:
        ctx = rt.question_ids(f)
        a = greedy_answer(rt, cache, N, ctx)
        ok = bool(a) and grade(rt.tok.decode(a), f)
        grades.append((f["value"], rt.tok.decode(a), ok))
        if ok:
            kept.append(f)
            qs.append((ctx, a))
    return kept, qs, grades


@torch.no_grad()
def bundle(rt, task, split, seed, grade, teacher=False):
    """Everything about one document (used for training and the sanity checks). Keeps only questions the full model
    answers correctly, with the full model's answer as the target. label = attention the answers paid to each token
    (oracle). teacher=True also returns the full model's answer distributions (for training).
    Returns (bundle or None, grades)."""
    body, facts = task.make_doc(split, seed)
    ids = rt.prefix_ids(body)
    N = len(ids)
    cache, feats, snap, surp, _ = prefill(rt, ids)
    kept, qs, grades = full_model_questions(rt, facts, cache, N, grade)
    if not qs:
        return None, grades
    label, teach = 0, []
    for ctx, a in qs:
        lg, out = answer_logits(rt, cache, N, ctx, a, attn=True)
        label = label + attn_to_doc(rt, out, N)
        if teacher:
            teach.append(lg.log_softmax(-1))
    return dict(N=N, cache=cache, feats=feats, snap=snap, surp=surp, facts=kept, qs=qs, label=label,
                teacher=teach), grades
