"""Run folders, atomic writes, manifests, and the read-only guard for reference runs.

Run layout (identical to the v4 notebook's OUT folder, plus config/manifests/logs/compare):

    runs/<run_name>/config.yaml  manifests/  logs/  compare/
                    scores/<ds>_<seed>.pt   rows/<ds>/<seed>_full.csv, <seed>_t<tier>.csv
                    alloc/<ds>_<seed>.pt    meta/<ds>_<seed>_{graded,coverage,control}.csv
                    rd_curves.pt  fixed_split.pt  summary_*.csv  all_results.csv.gz  figures/
"""
from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import time
from pathlib import Path

import torch

from .config import REPO, config_hash, dump_config


class ReadOnlyRun(RuntimeError):
    pass


def _check_writable(path: str | os.PathLike):
    p = Path(path).resolve()
    for parent in [p.parent, *p.parents]:
        if (parent / "READONLY").exists():
            raise ReadOnlyRun(f"refusing to write {path}: {parent} is a read-only reference run")
        if parent.name in ("runs", "results"):
            break


def save_atomic(obj, path):
    """Write to a temp file, then rename, so a kill mid-save never leaves a corrupt file. The temp name is unique
    per process, so two workers saving the same file can't interleave."""
    _check_writable(path)
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def csv_atomic(df, path):
    _check_writable(path)
    tmp = f"{path}.tmp.{os.getpid()}"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def runs_root(cfg: dict) -> Path:
    r = Path(cfg.get("runs_dir", "runs"))
    return r if r.is_absolute() else REPO / r


class RunDir:
    """Paths inside one run folder."""

    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self.scores = self.root / "scores"
        self.rows = self.root / "rows"
        self.alloc = self.root / "alloc"
        self.meta = self.root / "meta"
        self.figures = self.root / "figures"
        self.logs = self.root / "logs"
        self.manifests = self.root / "manifests"

    @classmethod
    def for_config(cls, cfg: dict) -> "RunDir":
        return cls(runs_root(cfg) / cfg["run_name"])

    @property
    def readonly(self) -> bool:
        return (self.root / "READONLY").exists()

    def make(self):
        _check_writable(self.root / "x")
        for d in (self.root, self.scores, self.rows, self.alloc, self.meta, self.figures, self.logs, self.manifests):
            d.mkdir(parents=True, exist_ok=True)
        return self

    def score_path(self, ds, seed):
        return self.scores / f"{ds}_{seed}.pt"

    def score_summary_path(self, ds, seed):
        return self.scores / f"{ds}_{seed}.json"

    def shard_path(self, ds, seed, tier):
        return self.rows / ds / f"{seed}_t{tier}.csv"

    def full_path(self, ds, seed):
        return self.rows / ds / f"{seed}_full.csv"

    def alloc_path(self, ds, seed):
        return self.alloc / f"{ds}_{seed}.pt"

    def meta_path(self, ds, seed, kind):
        return self.meta / f"{ds}_{seed}_{kind}.csv"

    @property
    def rd_curves(self):
        return self.root / "rd_curves.pt"

    @property
    def fixed_split(self):
        return self.root / "fixed_split.pt"

    @property
    def config(self):
        return self.root / "config.yaml"


def git_sha() -> str:
    try:
        sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return (sha or "none") + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def ensure_run_config(cfg: dict, run: RunDir):
    """First worker writes config.yaml; later workers must resolve to the same config (same hash)."""
    h = config_hash(cfg)
    stamp = run.root / "config.hash"
    if stamp.exists():
        old = stamp.read_text().strip()
        if old != h:
            raise RuntimeError(f"{run.root} was started with a different config (hash {old}, now {h}). "
                               "Use a new run_name, or delete the run folder to start over.")
        return h
    dump_config(cfg, run.config)
    stamp.write_text(h + "\n")
    return h


def write_manifest(cfg: dict, run: RunDir, stage: str, extra: dict | None = None):
    """One small JSON per stage, task and attempt: who ran what, where, with which code and packages."""
    import transformers
    try:
        import kvpress
        kv = getattr(kvpress, "__version__", None) or _dist_version("kvpress")
    except Exception:
        kv = None
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    task = os.environ.get("SLURM_ARRAY_TASK_ID", "0")
    attempt = os.environ.get("SLURM_RESTART_COUNT", "0")
    info = dict(stage=stage, run=cfg["run_name"], config_hash=config_hash(cfg), git=git_sha(),
                time=time.strftime("%Y-%m-%dT%H:%M:%S"), host=socket.gethostname(), gpu=gpu,
                slurm_job=os.environ.get("SLURM_JOB_ID"), array_task=task, attempt=attempt,
                python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
                kvpress=kv, **(extra or {}))
    run.manifests.mkdir(parents=True, exist_ok=True)
    path = run.manifests / f"{stage}_task{task}_attempt{attempt}_{info['time'].replace(':', '')}.json"
    path.write_text(json.dumps(info, indent=1))
    return info


def _dist_version(name):
    from importlib.metadata import version
    return version(name)
