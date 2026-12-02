from __future__ import annotations

from ..config import task_cfg
from ..grading import grader

TASKS: dict[str, type] = {}


def register_task(name):
    def deco(cls):
        TASKS[name] = cls
        cls.name = name
        return cls
    return deco


class Task:
    """Base class. Subclasses implement make_doc(split, seed) -> (body text, facts)."""
    name = "?"

    def __init__(self, rt, cfg: dict, tcfg: dict):
        self.rt, self.tok, self.cfg, self.tcfg = rt, rt.tok, cfg, tcfg
        self.seed_base = int(tcfg["seed_base"])
        self.grade = grader(tcfg.get("grading", "lenient"))

    @property
    def label(self):
        return self.tcfg.get("label", self.name)

    def make_doc(self, split: str, seed: int):
        raise NotImplementedError

    def candidate_seeds(self):
        """Test-document seeds in the order v4 tried them: n_test_docs, then spares."""
        n = int(self.tcfg["n_test_docs"]) + int(self.tcfg["spare_docs"])
        return [self.seed_base + i for i in range(n)]


def make_task(name: str, rt, cfg: dict) -> Task:
    if name not in TASKS:
        raise KeyError(f"unknown task {name!r}; registered: {sorted(TASKS)}")
    return TASKS[name](rt, cfg, task_cfg(cfg, name))
