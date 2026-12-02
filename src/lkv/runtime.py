"""The model, tokenizer and shapes every other module needs (the v4 notebook's globals, cell 2).

    rt = Runtime(cfg)                      # loads the model on the GPU
    rt = Runtime(cfg, load_model=False)    # tokenizer + config only (CPU tests, document building)

Attributes: cfg, tok, model, NL, HQ, KVH, G, D, FEAT, DEV, stop_ids, PRE/MID/POST (prompt pieces), ask_batch_size.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .prompts import prompt_pieces


class Runtime:
    def __init__(self, cfg: dict, load_model: bool = True, device: str = "cuda"):
        self.cfg = cfg
        mcfg = AutoConfig.from_pretrained(cfg["model"])
        self.mcfg = mcfg
        self.NL, self.HQ, self.KVH = mcfg.num_hidden_layers, mcfg.num_attention_heads, mcfg.num_key_value_heads
        self.G, self.D = self.HQ // self.KVH, mcfg.hidden_size
        self.FEAT = cfg.get("feat_layer") or self.NL // 2
        self.tok = AutoTokenizer.from_pretrained(cfg["model"])
        self.PRE, self.MID, self.POST = prompt_pieces(self.tok)
        self.stop_ids = {self.tok.eos_token_id} | {self.tok.convert_tokens_to_ids(t) for t in cfg.get("stop_tokens", [])}
        self.ask_batch_size = int(cfg.get("ask_batch_size") or 8)
        self.model = None
        self.DEV = torch.device("cpu")
        if load_model:
            # bf16 as in every earlier run: same numerics as when the heads were trained.
            self.model = AutoModelForCausalLM.from_pretrained(
                cfg["model"], dtype=getattr(torch, cfg.get("dtype", "bfloat16")),
                attn_implementation="sdpa").to(device).eval()
            for p in self.model.parameters():
                p.requires_grad_(False)
            self.DEV = self.model.device

    @contextmanager
    def attention_backend(self, name):
        previous = self.model.config._attn_implementation
        self.model.config._attn_implementation = name
        try:
            yield
        finally:
            self.model.config._attn_implementation = previous

    # prompt helpers (v4 cell 3)
    def prefix_ids(self, body: str) -> list[int]:
        return self.tok(self.PRE + body, add_special_tokens=False).input_ids

    def question_ids(self, f: dict) -> list[int]:
        return self.tok(self.MID + f["q"] + self.POST + f["a"], add_special_tokens=False).input_ids

    def describe(self) -> str:
        return (f"{self.cfg['model']}: {self.NL} layers, {self.HQ} query heads, {self.KVH} KV heads; heads read "
                f"layer {self.FEAT}; {self.ask_batch_size} questions per forward pass")
