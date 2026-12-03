"""Command line: python -m lkv <command> [--config EXPERIMENT] [--set key=value ...] [--smoke] [--shard k/n]

  prefetch     download the model and datasets into the HF cache (login node; jobs then run offline)
  sanity       the v4 sanity checks (GPU)
  prepare      sanity + shared files (rd_curves.pt, fixed_split.pt) + memory check, timing, noise floor (GPU)
  score        first passes (answers + all stored scores) for this shard's candidate documents (GPU)
  eval         evaluate every method at every budget on this shard's documents (GPU)
  status       what the run has and what is missing (CPU)
  analyze      summary_*.csv + all_results.csv.gz + text report from one or more runs (CPU)
  compare      reproduction report: a run vs a reference run (CPU)
  report       the end-of-run CPU stage: status, then analyze (the run's tiers), then compare if reference_run is set
  run-dir      print the run folder of a config (used by the submit scripts)
  pack-stats   how many questions the multi-hop packer puts in each document (CPU, tokenizer only)
  train-heads  train the ranking and precision heads for the configured model (GPU, hours)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import REPO, load_config


def log(*a):
    print(*a, flush=True)


def _shard(s):
    k, n = (int(x) for x in s.split("/"))
    assert 0 <= k < n, s
    return k, n


def _cfg(args):
    return load_config(args.config, args.set, smoke=args.smoke)


def cmd_prefetch(args):
    import os
    from huggingface_hub import snapshot_download
    from datasets import load_dataset
    cfg = _cfg(args)
    log(f"model {cfg['model']}")
    snapshot_download(cfg["model"], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "merges.txt"])
    log("rajpurkar/squad"); [load_dataset("rajpurkar/squad", split=s) for s in ("train", "validation")]
    log("Salesforce/wikitext wikitext-103-raw-v1 (builds the arrow cache)")
    load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    log("hotpotqa/hotpot_qa distractor"); [load_dataset("hotpotqa/hotpot_qa", "distractor", split=s)
                                           for s in ("train", "validation")]
    log("bdsaglam/musique answerable")
    ds = load_dataset("bdsaglam/musique", "answerable")
    log(f"  splits: {list(ds)}")
    log(f"done (HF_HOME={os.environ.get('HF_HOME')})")


def cmd_sanity(args):
    from .pipeline.sanity import run_sanity
    from .runtime import Runtime
    from .tasks import make_task
    cfg = _cfg(args)
    rt = Runtime(cfg)
    log(rt.describe())
    run_sanity(rt, make_task("squad", rt, cfg), log)


def cmd_prepare(args):
    from .pipeline.prepare import run_prepare
    from .pipeline.session import Session
    S = Session(_cfg(args), shared_writer=True, log=log)
    log(S.rt.describe())
    log(f"run {S.run.root}: {len(S.roster)} method variants per budget")
    run_prepare(S, sanity=not args.no_sanity, timing=not args.no_timing, log=log)


def cmd_score(args):
    from .io import write_manifest
    from .pipeline.evaluate import run_score
    from .pipeline.session import Session
    S = Session(_cfg(args), log=log)
    write_manifest(S.cfg, S.run, "score", dict(shard=args.shard))
    run_score(S, _shard(args.shard), log)


def cmd_eval(args):
    from .io import write_manifest
    from .pipeline.evaluate import run_eval
    from .pipeline.session import Session
    S = Session(_cfg(args), log=log)
    write_manifest(S.cfg, S.run, "eval", dict(shard=args.shard))
    log(S.rt.describe())
    run_eval(S, _shard(args.shard), log)


def cmd_status(args):
    from .pipeline.status import run_status
    from .runtime import Runtime
    from .tasks import make_task
    cfg = _cfg(args)
    rt = Runtime(cfg, load_model=False)
    missing = run_status(cfg, [make_task(n, rt, cfg) for n in cfg["datasets"]], log)
    log(f"{missing} missing items")
    if args.strict and missing:
        sys.exit(1)


def cmd_analyze(args):
    from .analysis.export import analyze
    runs = [Path(r) if Path(r).is_absolute() else REPO / r for r in args.runs]
    out = Path(args.out) if args.out else runs[0]
    tiers = [int(t) for t in args.tiers.split(",")] if args.tiers else None
    analyze(runs, out, tiers=tiers, log=log, exclude_memory=args.exclude_memory)


def cmd_compare(args):
    import json
    from .analysis.compare import compare
    ref = Path(args.ref) if Path(args.ref).is_absolute() else REPO / args.ref
    new = Path(args.new) if Path(args.new).is_absolute() else REPO / args.new
    noise = None
    rep = new / "logs" / "prepare_report.json"
    if rep.exists():
        nf = json.loads(rep.read_text()).get("noise_floor") or {}
        if "batch8_b" in nf:
            noise = min(nf["batch8_b"]["agreement"], nf.get("batch16", nf["batch8_b"])["agreement"])
    tiers = [int(t) for t in args.tiers.split(",")]
    v = compare(ref, new, tiers=tiers, log=log, noise_floor=noise)
    if args.strict and not (v["curves_pass"] and v["claims_pass"] and v.get("agreement_pass", True)):
        sys.exit(1)


def cmd_snapshot(args):
    from .snapshot import snapshot
    _, leftovers = snapshot(runs=args.runs, out=args.out, figures=not args.no_figures, log=log)
    if leftovers:
        sys.exit(1)


def cmd_report(args):
    """status (exit 1 at the end if anything is missing), analyze the run's tiers, compare with reference_run."""
    from .analysis.export import analyze
    from .io import RunDir, runs_root
    from .pipeline.status import run_status
    from .runtime import Runtime
    from .tasks import make_task
    cfg = _cfg(args)
    rt = Runtime(cfg, load_model=False)
    missing = run_status(cfg, [make_task(n, rt, cfg) for n in cfg["datasets"]], log)
    log(f"{missing} missing items")
    run = RunDir.for_config(cfg)
    analyze([run.root], run.root, tiers=list(cfg["tiers"]), log=log, exclude_memory=True,
            head_train_range=tuple(cfg.get("head_train_range", (0.04, 0.16))))
    verdict = None
    if cfg.get("reference_run"):
        args2 = argparse.Namespace(ref=str(runs_root(cfg) / cfg["reference_run"]), new=str(run.root),
                                   tiers=",".join(str(t) for t in cfg["tiers"]), strict=False)
        cmd_compare(args2)
    if missing:
        sys.exit(1)


def cmd_run_dir(args):
    from .io import RunDir
    print(RunDir.for_config(_cfg(args)).root)


def cmd_pack_stats(args):
    from .runtime import Runtime
    from .tasks import make_task
    cfg = _cfg(args)
    rt = Runtime(cfg, load_model=False)
    for name in cfg["datasets"]:
        t = make_task(name, rt, cfg)
        if hasattr(t, "packing_stats"):
            st = t.packing_stats(n_docs=args.docs)
            q = st["questions_per_doc"]
            log(f"{name}: pool {st['pool_size']} questions; first {len(q)} documents: {sum(q) / len(q):.1f} questions "
                f"per document (min {min(q)}, max {max(q)}); gold tokens mean {sum(st['gold_tokens']) / len(q):.0f}")
            body, facts = t.make_doc("test", t.seed_base)
            log(f"  document 0: {len(rt.prefix_ids(body))} tokens, {len(facts)} questions, types "
                f"{sorted({f['type'] for f in facts})}; e.g. {facts[0]['q']!r} -> {facts[0]['value']!r}")


def cmd_train_heads(args):
    from .heads.train import train_heads
    from .runtime import Runtime
    cfg = _cfg(args)
    train_heads(Runtime(cfg), log=log, out_dir=args.out)


def main(argv=None):
    p = argparse.ArgumentParser(prog="lkv", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, cfg=True):
        sp = sub.add_parser(name)
        if cfg:
            sp.add_argument("--config", "-c", help="experiment name (configs/experiments/) or YAML path")
            sp.add_argument("--set", action="append", default=[], help="override, e.g. --set n_test_docs=10")
            sp.add_argument("--smoke", action="store_true", help="tiny run into <run_name>_smoke")
        sp.set_defaults(fn=fn)
        return sp

    add("prefetch", cmd_prefetch)
    add("sanity", cmd_sanity)
    sp = add("prepare", cmd_prepare)
    sp.add_argument("--no-sanity", action="store_true")
    sp.add_argument("--no-timing", action="store_true")
    for name, fn in (("score", cmd_score), ("eval", cmd_eval)):
        sp = add(name, fn)
        sp.add_argument("--shard", default="0/1", help="k/n: this task's share of the documents")
    sp = add("status", cmd_status)
    sp.add_argument("--strict", action="store_true", help="exit 1 if anything is missing")
    sp = add("analyze", cmd_analyze, cfg=False)
    sp.add_argument("--runs", nargs="+", required=True)
    sp.add_argument("--out", help="where summary files go (default: the first run)")
    sp.add_argument("--tiers", help="comma-separated tiers to include (default: all found)")
    sp.add_argument("--exclude-memory", action="store_true",
                    help="also write summaries without questions answered with the document evicted")
    sp = add("compare", cmd_compare, cfg=False)
    sp.add_argument("--ref", required=True)
    sp.add_argument("--new", required=True)
    sp.add_argument("--tiers", default="1")
    sp.add_argument("--strict", action="store_true")
    add("report", cmd_report)
    sp = add("snapshot", cmd_snapshot, cfg=False)
    sp.add_argument("--runs", nargs="+", help="run names under runs/ (default: every run except *_smoke)")
    sp.add_argument("--out", help="destination (default: results/)")
    sp.add_argument("--no-figures", action="store_true", help="do not copy figures/")
    add("run-dir", cmd_run_dir)
    sp = add("pack-stats", cmd_pack_stats)
    sp.add_argument("--docs", type=int, default=20)
    sp = add("train-heads", cmd_train_heads)
    sp.add_argument("--out", help="output folder (default: <heads_dir>/<model slug>_retrained)")
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
