# Results snapshot

Each folder here is a copy of `runs/<run>/` with `scores/` (the first-pass `.pt` tensors, 1.4–3.8 GB per run) left out. Everything the analysis and the notebooks read is kept, so a clone of the repo can reproduce every summary and figure without a GPU or the full runs. `lkv snapshot` rebuilds this folder; `SNAPSHOT.json` records the file counts, the sizes and the commit it was taken at.

| Folder | What it is |
|---|---|
| `v4_colab/` | The v4 Colab notebook run on a T4: SQuAD, needles and hard needles at tiers 1–2. This is the reference that the reproduction runs compare against. |
| `v3_squad/` | The v3 notebook's saved state and out-of-distribution needle results, kept in v3's own format. `lkv analyze` does not read it. |
| `multihop/` | Job A: the SQuAD-trained heads and every v4 baseline on HotpotQA and MuSiQue, at tier 1 (5/10/15%), on an A100. |
| `v4_repro_replay/` | Job B1: v4's stored first passes, with compression and evaluation rerun by this repo at tier 1. |
| `v4_repro_fresh/` | Job B2: everything recomputed by this repo, including the first passes, at tier 1. |
| `figures/` | The figures rendered by `notebooks/`. |

## What a run folder holds

- `rows/<ds>/<seed>_full.csv` and `<seed>_t<tier>.csv`: one row per question, method and budget. All analysis reads these.
- `summary_*.csv`: curves, ablations, AUC and allocation variability.
- `all_results.csv.gz`: every row the summaries used, in one file.
- `excluding_memory/`: the same summaries without the questions the model answers with the document evicted.
- `meta/`: per document, the full model's grades, needle coverage and the no-document control.
- `alloc/`: the per-document allocations.
- `rd_curves.pt` and `fixed_split.pt`: the calibration files.
- Provenance: `config.yaml`, `manifests/` (git commit, GPU, library versions per stage) and `logs/`.
- `compare/` (reproduction runs only): the report against `v4_colab`. `v4_repro_replay/compare_a6000_vs_a100/` compares two GPU types on identical inputs.
- `scores.sha256`: hashes of the score files that were left out, so an archived copy can be checked. B1 has none, because it reuses v4's scores.
- `READONLY`: a marker file; the pipeline refuses to write into the folder.

In text files, machine paths were rewritten to `<repo>` and `~`; nothing else was changed.

## Using it

- **Notebooks** read `runs/<run>` when it exists and fall back to `results/<run>` (`lkv.config.find_run`).
- **Analysis:** the following reproduces the committed summary files byte for byte:

  ```bash
  python -m lkv analyze --runs results/multihop --tiers 1 --exclude-memory --out /tmp/multihop
  ```

  This was checked for all four runs.
- **`lkv compare`** needs both runs' score files, so it refuses to run on a snapshot. Each reproduction run's `compare/` folder holds the report made from the full run.
- **Score files:** to get them back, rerun `lkv score` on the run's config. Score files regenerated on another GPU match closely but not bit for bit; see `v4_repro_fresh/compare/report.md`.
