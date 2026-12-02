"""Published query-agnostic scorers via KVPress (v4 cell 10).

 - Expected Attention, KVzip: captured once per document from KVPress (one shared prefill, as in v4).
 - SnapKV-full: SnapKV with the whole document as its observation window (H2O-style accumulated attention).

To add another ScorerPress-style press: subclass CaptureScores and the press, run it in ITS OWN prefill
(see observed_scores), and register it. Presses that don't score in prefill (AdaKV, ThinK, DuoAttention...) need a
small adapter like KVzipScores.
"""
from __future__ import annotations

from contextlib import ExitStack

import torch
from transformers import DynamicCache

from .base import register_scorer


class CaptureScores:
    """ScorerPress calls compress after attention. Keep the dense cache and store the press's token scores."""
    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        self.scores[module.layer_idx] = self.score(module, hidden_states, keys, values, attentions, kwargs)[0]
        return keys, values


_PRESSES = {}


def _presses(rt):
    """The press objects, created once per process (they hold no per-document state between calls)."""
    if "Expected Attention" not in _PRESSES:
        from kvpress import ExpectedAttentionPress, KVzipPress, ObservedAttentionPress

        class ExpectedAttentionScores(CaptureScores, ExpectedAttentionPress):
            pass

        class KVzipScores(KVzipPress):
            """Capture KVzip's native context-reconstruction scores before KVPress resets them."""
            def compress_post(self, model):
                self.scores = self.score_val[:, 0]

        KVH, G = rt.KVH, rt.G

        class ObservedAttentionScores(CaptureScores, ObservedAttentionPress):
            """SnapKV-full: the mean attention each token receives from every later document token (the whole
            document is the observation window), averaged over each KV head's query heads. Same score as KVPress's
            ObservedAttentionPress (H2O-style), accumulated in fp32 over query chunks."""
            def score(self, module, hidden_states, keys, values, attentions, kwargs):
                a = attentions[0]                                                   # [HQ, N, N]
                n = a.shape[-1]
                s = sum(a[:, i:i + 512].float().sum(1) for i in range(0, n, 512))  # [HQ, N]
                s = s / torch.arange(n, 0, -1, device=s.device, dtype=s.dtype)       # how many queries see each token
                return s.view(KVH, G, n).mean(1)[None]

        S = rt.cfg["sink"]
        _PRESSES["Expected Attention"] = ExpectedAttentionScores(n_sink=S)
        _PRESSES["KVzip"] = KVzipScores(compression_ratio=0.5, n_sink=S)
        _PRESSES["observed"] = ObservedAttentionScores
    return _PRESSES


@torch.no_grad()
def press_scores(rt, ids):
    P = _presses(rt)
    model, DEV, NL, KVH = rt.model, rt.DEV, rt.NL, rt.KVH
    cache = DynamicCache(config=model.config)
    inputs = torch.tensor([ids], device=DEV)
    with ExitStack() as hooks:
        # KVzip exits last so its reconstruction runs after the other scorer's prefill hooks are removed.
        for name in ("KVzip", "Expected Attention"):
            P[name].scores = {}
            hooks.enter_context(P[name](model))
        model.model(input_ids=inputs, past_key_values=cache, use_cache=True)
    scores = {"KVzip": P["KVzip"].scores,
              "Expected Attention": torch.stack([P["Expected Attention"].scores[i] for i in range(NL)])}
    for name, s in scores.items():
        if s.shape != (NL, KVH, len(ids)) or not torch.isfinite(s).all():
            raise ValueError(f"{name} returned invalid KV importance scores.")
    return {k: v.float() for k, v in scores.items()}


@torch.no_grad()
def observed_scores(rt, ids):
    press = _presses(rt)["observed"]()
    press.scores = {}
    model, DEV, NL, KVH = rt.model, rt.DEV, rt.NL, rt.KVH
    with rt.attention_backend("eager"), press(model):
        model.model(input_ids=torch.tensor([ids], device=DEV), past_key_values=DynamicCache(config=model.config),
                    use_cache=True)
    s = torch.stack([press.scores[i] for i in range(NL)]).float()
    if s.shape != (NL, KVH, len(ids)) or not torch.isfinite(s).all():
        raise ValueError("SnapKV-full returned invalid scores.")
    return s


@register_scorer("snapkv_full")
def snapkv_full(fp):
    return observed_scores(fp.rt, fp.ids)


@register_scorer("kvpress_pair", provides=("expected_attention", "kvzip"))
def kvpress_pair(fp):
    pressed = press_scores(fp.rt, fp.ids)
    return {"expected_attention": pressed["Expected Attention"], "kvzip": pressed["KVzip"]}


def kvpress_availability(cfg):
    """Fast KVzip, KVzap and DuoAttention need trained artifacts per model; report whether any exist for this one."""
    from huggingface_hub import HfApi
    from kvpress.presses.duo_attention_press import PATTERNS_DICT
    from kvpress.presses.fastkvzip_press import get_gate_id
    name = cfg["model"].rsplit("/", 1)[-1]
    notes = {"DuoAttention": "retrieval-head pattern published" if cfg["model"] in PATTERNS_DICT
             else "skipped: no published retrieval-head pattern for this model"}
    try:
        api = HfApi()
        notes["Fast KVzip"] = ("gate published" if api.file_exists("Jang-Hyun/Fast-KVzip", get_gate_id(cfg["model"]))
                               else "skipped: no published gate for this model")
        zap = {m.id for m in api.list_models(author="nvidia", search="KVzap-")}
        notes["KVzap"] = ("surrogate published" if any(f"nvidia/KVzap-{t}-{name}" in zap for t in ("mlp", "linear"))
                          else "skipped: no published surrogate for this model")
    except Exception as e:                          # offline: keep going
        notes.update({"Fast KVzip": f"not checked ({type(e).__name__})", "KVzap": f"not checked ({type(e).__name__})"})
    return notes
