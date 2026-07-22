# Results layout

Each experiment run lives in its own subdirectory. Scripts default to `results/grid/`.

```
results/
  grid/            # main Kimberly scenario grid (headline Exp 1)
    *.json         # per-scenario summary (+ thresholds, gaps)
    *_<policy>.csv # per-year eval metrics
    models/        # saved PPO zips
    plots/         # grid figures + soil-water charts
    logs/          # run_*.log
  grid_long/       # longer PPO training grid (same scenarios)
  dense/           # dense-reward ablations (*_dense*)
  seeds/           # multi-seed PPO sweeps
  archive/         # retired runs (e.g. Champion pre-Kimberly)
```

## Common commands

```bash
# re-run / extend the main grid
uv run python scripts/experiment.py --grid --out results/grid/

# plots from the main grid
uv run python scripts/plot_grid_results.py --results results/grid

# longer-training comparison
uv run python scripts/plot_grid_results.py --results results/grid_long
```
