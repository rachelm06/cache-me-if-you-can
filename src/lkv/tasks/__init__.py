"""Tasks: document + question generators. Each task file registers itself with @register_task(name).

    task = make_task("squad", rt, cfg)       # rt only needs the tokenizer (Runtime(cfg, load_model=False) works)
    body, facts = task.make_doc("test", seed)

A fact is a dict with at least: q (question text), a (answer prefix the model continues), value (gold answer),
type, depth (0-1 position in the document); optionally aliases.
"""
from .base import TASKS, Task, make_task, register_task  # noqa: F401
from . import squad, needles, multihop  # noqa: F401  (register the built-in tasks)
