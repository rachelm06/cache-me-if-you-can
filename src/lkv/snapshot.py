"""Results snapshot for git: each run folder without its first-pass score tensors, plus the rendered figures.

    lkv snapshot                          # every run in runs/ except smoke runs
    lkv snapshot --runs multihop v4_colab

results/<run>/ is runs/<run>/ minus scores/ (the .pt first passes, ~1 GB per run; `lkv score` regenerates them).
Everything `lkv analyze` and the notebooks read is kept: rows/, alloc/, meta/, rd_curves.pt, fixed_split.pt,
summary_*.csv, all_results.csv.gz, config, logs, manifests, compare reports. In text files, machine paths become
<repo> and ~. Each run gets a READONLY marker and scores.sha256 (the hashes of the score files left out, so an archived
copy can be checked); results/SNAPSHOT.json records what was copied, from which commit.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from .config import REPO

TEXT = {".out", ".err", ".log", ".json", ".yaml", ".yml", ".txt", ".md", ".csv", ".hash"}


def _rewrites(runs: Path):
    home = Path.home()
    pairs = {str(runs.resolve()): "<repo>/runs", str(REPO / "runs"): "<repo>/runs", str(REPO.resolve()): "<repo>",
             str(REPO): "<repo>", str(home.resolve()): "~", str(home): "~"}
    return sorted(((k.encode(), v.encode()) for k, v in pairs.items()), key=lambda kv: -len(kv[0]))


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_run(src: Path, dst: Path, rewrites, log):
    n = size = rewritten = 0
    for dirpath, dirnames, filenames in os.walk(src):
        rel = Path(dirpath).relative_to(src)
        if rel == Path("."):
            dirnames[:] = [d for d in dirnames if d != "scores"]
        dirnames.sort()
        for name in sorted(filenames):
            if ".tmp" in name:
                continue
            s, d = Path(dirpath) / name, dst / rel / name
            d.parent.mkdir(parents=True, exist_ok=True)
            data = s.read_bytes()
            if s.suffix in TEXT and any(k in data for k, _ in rewrites):
                for k, v in rewrites:
                    data = data.replace(k, v)
                rewritten += 1
            d.write_bytes(data)
            shutil.copystat(s, d)
            n, size = n + 1, size + len(data)
    (dst / "READONLY").touch()
    return dict(files=n, bytes=size, text_files_with_paths_rewritten=rewritten)


def _score_hashes(src: Path, dst: Path):
    scores = src / "scores"
    if not scores.exists():
        return dict(score_files=0)
    if scores.is_symlink():
        return dict(score_files=0, scores_from=scores.resolve().parent.name)
    files = sorted(p for p in scores.iterdir() if p.is_file() and ".tmp" not in p.name)
    (dst / "scores.sha256").write_text("".join(f"{_sha256(p)}  scores/{p.name}\n" for p in files))
    return dict(score_files=len(files), score_bytes=sum(p.stat().st_size for p in files))


def snapshot(runs=None, out=None, figures=True, log=print):
    src_root, out = REPO / "runs", Path(out or REPO / "results")
    names = runs or sorted(p.name for p in src_root.iterdir()
                           if p.is_dir() and not p.name.startswith(".") and not p.name.endswith("_smoke"))
    rewrites = _rewrites(src_root)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "SNAPSHOT.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    git = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                         text=True).stdout.strip()
    for name in names:
        src = src_root / name
        if not src.is_dir():
            raise FileNotFoundError(f"no run folder {src}")
        tmp, dst = out / f".{name}.tmp", out / name
        if tmp.exists():
            shutil.rmtree(tmp)
        info = _copy_run(src, tmp, rewrites, log)
        info |= _score_hashes(src, tmp)
        if dst.exists():
            shutil.rmtree(dst)
        tmp.rename(dst)
        info |= dict(source=f"runs/{name}", snapshot_git=git, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
        meta[name] = info
        left = f", scores replayed from {info['scores_from']}" if "scores_from" in info else \
            f", left out {info['score_files']} score files ({info.get('score_bytes', 0) / 1e9:.2f} GB)"
        log(f"{name}: {info['files']} files, {info['bytes'] / 1e6:.1f} MB{left}")
    if figures and (REPO / "figures").is_dir():
        dst = out / "figures"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(REPO / "figures", dst)
        meta["figures"] = dict(files=sum(1 for p in dst.rglob("*") if p.is_file()), snapshot_git=git,
                               time=time.strftime("%Y-%m-%dT%H:%M:%S"))
        log(f"figures: {meta['figures']['files']} files")
    meta_path.write_text(json.dumps(dict(sorted(meta.items())), indent=1) + "\n")

    # nothing machine-specific should be left, in text or binary files
    user = Path.home().name.encode()
    leftovers = [str(p.relative_to(out)) for p in sorted(out.rglob("*"))
                 if p.is_file() and user in p.read_bytes()]
    if leftovers:
        log(f"WARNING: {len(leftovers)} files still mention the user name: {leftovers[:10]}")
    return meta, leftovers
