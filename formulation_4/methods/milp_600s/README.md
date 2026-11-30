# Baseline MILP of formulation 4 — 600 s copy (Gurobi)

A separate copy of `../baseline_MILP/` with the per-instance time limit raised from 300 s to **600 s**. It exists
so the longer run never touches the 300 s baseline or its results:

- the original `../baseline_MILP/` stays at 300 s (run id `milp_300s`, results in `../baseline_MILP/results/`);
- this folder runs at 600 s (run id **`milp_600s`**, auto-derived from the time limit) and writes to its **own**
  `results/` (`baseline_MILP_600s/results/`).

Only `code/solve_milp_f4.py` differs from the original, and only in one line: `--time-limit` default `300.0` → `600.0`
(the run id is `milp_{time limit}s`, so it becomes `milp_600s` on its own).

**No data copy.** The model, the dataset and the parameters are shared, not duplicated: the solver computes
`F4_DIR` two levels up from itself (the formulation-4 folder) and reads `../../common/` and `../../data/` from there,
exactly like the experiment folders. `../../common/f4_params.json` and the `../../data/` dataset are the same files
the 300 s baseline and every experiment use (the project's "no data copies" rule).

## Run (server, from `code/`)

```
python solve_milp_f4.py --workers 8 --threads 4               # 56 Solomon files x n = 10..100 = 560 instances, 600 s each
python solve_milp_f4.py --workers 8 --threads 4 --resume      # continue after an interruption
python solve_milp_f4.py --only EV-R101 --sizes 10 --details   # one small instance with the plan printed
python solve_milp_f4.py --file-size 100 200 ...               # also the 60 Gehring-Homberger files
```
Defaults: time limit 600 s, MIP gap 0.01 %, Gurobi seed 0, run id `milp_600s`, output `results/` (this folder).
8 workers x 4 Gurobi threads = 32 cores, the same split as the 300 s run.

## Output (`results/`)

Same schema as `../baseline_MILP/` (`../../common/results_io_f4.py`): `runs.csv` (method MILP `milp_600s` and method
greedy per instance), `plan.csv`, `meta.json`, `logs.zip`, `analysis/milp_600s/`. Empty until the server run.

Note: the experiment folders (`../E*_*_MILP/`) and the comparison scripts still reference the 300 s baseline
(`milp_300s`). This 600 s run is a standalone baseline; it is not wired into those comparisons.
