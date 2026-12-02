"""Everything a stage needs, built once from the resolved config: runtime, run folder, tasks, heads, roster."""
from __future__ import annotations

import os
import shutil

from ..config import REPO
from ..heads import heads_available, load_heads
from ..io import RunDir, ensure_run_config, runs_root
from ..methods import MethodContext, make_roster
from ..runtime import Runtime
from ..tasks import make_task


class Session:
    def __init__(self, cfg, need_model=True, shared_writer=False, log=print):
        self.cfg, self.log = cfg, log
        self.run = RunDir.for_config(cfg)
        self.replay = bool(cfg.get("replay_from"))
        if self.replay:
            self._setup_replay()
        self.run.make()
        self.config_hash = ensure_run_config(cfg, self.run)
        self.rt = Runtime(cfg, load_model=need_model)
        self.tasks = [make_task(n, self.rt, cfg) for n in cfg["datasets"]]
        self.heads = (None, None)
        if need_model and heads_available(cfg):
            self.heads = load_heads(self.rt)
        heads_ok = self.heads[0] is not None or self.replay
        squad = make_task("squad", self.rt, cfg)
        self.ctx = MethodContext(self.rt, self.run, alloc_head=self.heads[1], squad_task=squad,
                                 allow_write=shared_writer)
        self.roster = make_roster(cfg["roster_units"], self.ctx, heads_ok=heads_ok, log=log)

    def _setup_replay(self):
        """Replay a reference run's first passes: its scores/ (read-only symlink), fixed_split.pt and rd_curves.pt."""
        src = runs_root(self.cfg) / self.cfg["replay_from"]
        if not (src / "scores").is_dir():
            raise FileNotFoundError(f"replay_from: {src}/scores not found")
        self.run.root.mkdir(parents=True, exist_ok=True)
        if not self.run.scores.exists():
            os.symlink(src / "scores", self.run.scores)
        elif not self.run.scores.is_symlink():
            raise RuntimeError(f"{self.run.scores} exists and is not the replay symlink")
        for name in ("fixed_split.pt", "rd_curves.pt"):
            if not (self.run.root / name).exists():
                shutil.copy2(src / name, self.run.root / name)
                os.chmod(self.run.root / name, 0o644)

    def task(self, name):
        return next(t for t in self.tasks if t.name == name)


def repo_path(p):
    return p if os.path.isabs(p) else os.path.join(REPO, p)
