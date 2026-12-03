"""Configuration: configs/base.yaml + one experiment file + its tasks and roster, plus `key=value` overrides.

The resolved config is a plain nested dict (the v4 notebook's CFG, extended with RUN and per-task settings):

    cfg["model"], cfg["sink"], ...           shared settings (configs/base.yaml)
    cfg["run_name"], cfg["datasets"], ...    the experiment (configs/experiments/<name>.yaml)
    cfg["tasks"][name]                       per-task settings (configs/tasks/<name>.yaml), with task-level overrides
                                             of n_test_docs / spare_docs
    cfg["roster_units"]                      the roster (configs/rosters/<name>.yaml)

It is written to runs/<run_name>/config.yaml; workers refuse to run if their resolved config hashes differently.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "configs"


def find_run(name: str) -> Path:
    """A run folder by name: runs/<name> where the full runs exist, else the committed snapshot results/<name>."""
    for base in (REPO / "runs", REPO / "results"):
        if (base / name).is_dir():
            return base / name
    raise FileNotFoundError(f"no run {name!r} in runs/ or results/")


# Keys that may differ between workers of the same run without changing results (excluded from the hash).
_VOLATILE = {"smoke_docs", "config_path"}


def _read(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _parse_value(text: str):
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def _set_path(d: dict, dotted: str, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def _normalize(cfg: dict) -> dict:
    cfg["budget_tiers"] = {int(k): [float(b) for b in v] for k, v in cfg["budget_tiers"].items()}
    cfg["tiers"] = [int(t) for t in cfg.get("tiers", [1])]
    return cfg


def load_config(experiment: str | os.PathLike | None = None, overrides: list[str] | None = None,
                smoke: bool = False) -> dict:
    """Resolve an experiment. `experiment` is a path or a name under configs/experiments/. `overrides` are
    `key=value` strings (dotted keys reach into nested dicts, e.g. `tasks.musique.n_test_docs=200`)."""
    cfg = _read(CONFIGS / "base.yaml")
    exp = {}
    if experiment is not None:
        p = Path(experiment)
        if not p.exists():
            p = CONFIGS / "experiments" / f"{experiment}.yaml"
        exp = _read(p)
        cfg["config_path"] = str(p)
    exp_set = exp.pop("set", {}) or {}
    cfg.update(exp)
    for k, v in exp_set.items():
        _set_path(cfg, k, v)
    cfg.setdefault("run_name", "scratch")
    cfg.setdefault("datasets", ["squad"])
    cfg.setdefault("roster", "full")

    # tasks: their own files, then experiment-level `tasks:` overrides (already merged above if given)
    task_over = cfg.get("tasks", {}) or {}
    tasks = {}
    for name in cfg["datasets"]:
        t = _read(CONFIGS / "tasks" / f"{name}.yaml")
        t.update(task_over.get(name, {}) or {})
        tasks[name] = t
    cfg["tasks"] = tasks

    roster = cfg["roster"]
    rpath = Path(roster) if str(roster).endswith(".yaml") else CONFIGS / "rosters" / f"{roster}.yaml"
    cfg["roster_units"] = _read(rpath)["units"]

    for o in overrides or []:
        k, _, v = o.partition("=")
        _set_path(cfg, k.strip(), _parse_value(v))
    if smoke:
        cfg["run_name"] = f"{cfg['run_name']}_smoke"
        cfg["smoke"] = True
    cfg.setdefault("smoke", False)
    return _normalize(cfg)


def task_cfg(cfg: dict, name: str) -> dict:
    """Per-task settings with the shared defaults filled in (n_test_docs, spare_docs)."""
    t = dict(cfg["tasks"].get(name) or _read(CONFIGS / "tasks" / f"{name}.yaml"))
    t.setdefault("n_test_docs", cfg["n_test_docs"])
    t.setdefault("spare_docs", cfg["spare_docs"])
    if cfg.get("smoke"):
        t["n_test_docs"] = int(cfg.get("smoke_docs", 1))
        t["spare_docs"] = 3                     # a few candidates in case the first has no usable question
    return t


def all_budgets(cfg: dict) -> list[float]:
    return sorted(b for t in cfg["budget_tiers"].values() for b in t)


def tier_budgets(cfg: dict, tier: int) -> list[float]:
    b = cfg["budget_tiers"][tier]
    return b[:2] if cfg.get("smoke") else b


def run_budgets(cfg: dict) -> list[float]:
    """Every budget this run evaluates (over its tiers)."""
    return sorted({b for t in cfg["tiers"] for b in tier_budgets(cfg, t)})


def config_hash(cfg: dict) -> str:
    clean = {k: v for k, v in cfg.items() if k not in _VOLATILE}
    blob = json.dumps(clean, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def dump_config(cfg: dict, path: str | os.PathLike):
    with open(path, "w") as f:
        yaml.safe_dump(copy.deepcopy(cfg), f, sort_keys=False)


def model_slug(model_id: str) -> str:
    return model_id.rsplit("/", 1)[-1].lower()
