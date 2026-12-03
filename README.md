# learned_kv

Query-agnostic KV-cache compression with a learned per-token precision allocator. This is a modular port of the v4 Colab notebook (`legacy/learned_kv_precision_v4_consolidated.ipynb`): same numerics and the same output format. Each module's docstring names the notebook cell it came from.

## Setup

```bash
UV_PROJECT_ENVIRONMENT=/orcd/pool/007/alsalali/venvs/learned_kv-gpu uv sync --locked   # torch cu128 + dev tools
PY=/orcd/pool/007/alsalali/venvs/learned_kv-gpu/bin/python
$PY -m lkv prefetch            # once, on a login node: model + squad, wikitext-103, hotpot_qa, musique
$PY -m pytest tests            # CPU: golden analysis (runs/ or results/) + golden documents + multi-hop packing + units
```

The pins `transformers==4.57.6` and `kvpress==0.5.5` are deliberate: the legacy cache API and the attention pre-hook kwargs both change in transformers 5. `Helvetica.ttf` goes in `assets/fonts/`; it is licensed, so it is not in git.

## Layout

| | |
|---|---|
| `configs/base.yaml` | the v4 `CFG` (model, budgets per tier, window/sink/pool, batch size, RNG) |
| `configs/tasks/*.yaml` | one file per task: seeds, grading mode, document counts |
| `configs/rosters/*.yaml` | method variants as (scorers × allocation × precision recipes); `full` = v4's 48 |
| `configs/experiments/*.yaml` | a run: `run_name`, datasets, tiers, roster, overrides (`set:`) |
| `src/lkv/` | `quant`, `passes`, `masking`, `allocation`, `grading`, `prompts`, `runtime`, `tasks/`, `heads/`, `scorers/`, `methods/`, `pipeline/`, `analysis/`, `plotting/`, `cli.py` |
| `checkpoints/<model>/` | the trained heads (`rank_head.pt`, `alloc_head.pt`, `learning_curve.json`) |
| `runs/` | symlink to `/orcd/pool/007/alsalali/learned_kv/runs`; `v4_colab/` and `v3_squad/` are read-only references |
| `results/` | committed snapshot of the runs without their score tensors (`lkv snapshot`; see `results/README.md`); notebooks fall back to it when `runs/` is absent |
| `notebooks/` | figures (paper style from `lkv.plotting.paper_style`) |
| `slurm/` | `gpu.sbatch` / `cpu.sbatch` → `job_body.sh` (requeue on preemption and time limit), submit scripts |

A run folder has the same layout as v4: `scores/<ds>_<seed>.pt`, `rows/<ds>/<seed>_t<tier>.csv` and `<seed>_full.csv`, `alloc/`, `meta/`, `rd_curves.pt`, `fixed_split.pt`, `summary_*.csv`, `all_results.csv.gz`. New runs also have `config.yaml`, `manifests/`, `logs/` and `meta/*_control.csv`; the last holds the kept questions answered with the whole document evicted.

## Commands

```bash
$PY -m lkv <command> -c <experiment> [--set key=value ...] [--smoke] [--shard k/n]
```

`sanity` · `prepare` · `score` · `eval` · `status [--strict]` · `report` · `analyze --runs R... --tiers 1` · `compare --ref runs/v4_colab --new runs/R` · `snapshot [--runs R...]` · `pack-stats` · `train-heads`

## Cluster jobs (mit_preemptable)

```bash
slurm/sanity.sh                         # v4 sanity checks, ~10 min
slurm/submit_multihop.sh --smoke        # then without --smoke: Job A, HotpotQA + MuSiQue (priority)
slurm/submit_repro.sh                   # Job B: v4 replay + fresh rerun, tier 1, --nice, waits for Job A's eval
```

The site plugin rewrites any untyped GPU request on mit_preemptable to `l40s`, so the scripts always name a type. Use `--gpu TYPE` for this; the default is `a100`, and smoke runs and sanity use `rtx_a6000`. Keep one type per run. `--after-ok IDS` starts a chain only if those jobs succeed, for example the smoke run's eval.

Each run is a chain: `prepare` (GPU: sanity, shared calibration files, memory check, timing, noise floor), then `score` (array: first passes), then `eval` (array: every method at every budget, resumable per document), then `report` (CPU: status, analysis, comparison with `reference_run`). Logs go to `runs/<run>/logs/`.

## Extending

- **Scorer**: `@register_scorer("name", kind=..., version=1)` in `src/lkv/scorers/`, then add a line to a roster. Existing `scores/*.pt` files get the new tensor merged in; nothing else is recomputed.
- **Allocation rule**: `@register_alloc("name")` in `src/lkv/methods/`. Its builder `(doc, budget) -> dict(cache, bias, mem, kept)`. `prepare` rejects anything over budget.
- **Task**: subclass `Task` with `make_doc(split, seed) -> (body, facts)`, register it with `@register_task("name")`, and add `configs/tasks/name.yaml`.
- **Model**: set `model:` and `stop_tokens:`. Methods that need heads drop out until `lkv train-heads` writes `checkpoints/<model-slug>/`.
- **Figure group**: add an entry to `src/lkv/analysis/groups.py`.
