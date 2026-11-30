# Baseline MILP: 300 s vs 600 s time limit

**Date:** 28 Nov 2026 · Formulation 4, Gurobi baseline, all 560 Solomon instances (n = 10…100).

Same model (`solve_milp_f4.py`, equations (1)–(23)), same dataset, same seed and MIP gap (1e‑4).
The **only** difference is the per‑instance time limit: 300 s vs 600 s.

| | Run id | Source |
|---|---|---|
| 300 s | `milp_300s` | `../baseline_MILP/results/runs.csv` (run 24 Nov 2026) |
| 600 s | `milp_600s` | `baseline_MILP_600s/results/runs.csv` (run 28 Nov 2026) |

Compared by keying the `method = MILP` rows of each `runs.csv` on `(instance, n)` — 560 matched pairs, no unmatched.

---

## 1. Solve status

| Status | 300 s | 600 s | Δ |
|---|---:|---:|---:|
| Optimal (proven) | 277 | **292** | **+15** |
| Time limit, with a plan | 197 | 183 | −14 |
| Time limit, no plan | 35 | 34 | −1 |
| Infeasible (data) | 51 | 51 | 0 |
| **Valid plan produced** | **474** | **475** | **+1** |

Status transitions (300 s → 600 s):
- **time_limit → optimal: 15** — the extra budget *closed the gap* on 15 previously-unfinished instances.
- **time_limit_no_plan → time_limit: 1** — `EV-RC108 n=60` found a feasible plan at 600 s (still not proven optimal).
- The **51 infeasible instances are the identical set** in both runs — data infeasibility, unaffected by time.

## 2. Objective Z (on the 474 instances valid in both runs; lower is better)

- **97 improved, 377 unchanged, 0 worse** — more time never hurt a single instance.
- Total Z: 20,855,462 → 20,828,624 — a **0.129 % reduction** (26,838 units).
- On the 97 improved: median **+0.15 %**, mean **+0.37 %**, max **+3.17 %** (`EV-RC107 n=60`).
- **Consistency check passed:** the 277 instances already optimal at 300 s have *identical* Z at 600 s
  (0 mismatches beyond the 1e‑4 gap tolerance). The two runs agree where both prove optimality.

Largest objective gains (all still at the time limit at 600 s, i.e. better incumbent but not proven):

| Instance | n | Z (300 s) | Z (600 s) | Gain |
|---|---:|---:|---:|---:|
| EV-RC107 | 60 | 64,303 | 62,267 | +3.17 % |
| EV-R204 | 90 | 87,185 | 84,829 | +2.70 % |
| EV-R109 | 80 | 71,855 | 70,012 | +2.56 % |
| EV-R208 | 80 | 72,064 | 70,555 | +2.09 % |
| EV-RC204 | 90 | 94,022 | 92,278 | +1.85 % |
| EV-C204 | 90 | 98,521 | 97,174 | +1.37 % |

## 3. The hard instances stayed hard

| On time-limit instances | 300 s (197) | 600 s (183) |
|---|---:|---:|
| Mean optimality gap | 5.69 % | 5.73 % |
| Median gap | 3.32 % | 3.39 % |
| Max gap | 22.6 % | 22.1 % |

The remaining gap barely moved. The 15 instances that finished were the *easier* stragglers; what is left
(183 instances — large n, loose time windows) is structurally hard. 600 s produced **better incumbents on 92
of them** (up to +3.2 %) but did not prove them. Classic diminishing returns.

## 4. Compute cost

| | 300 s | 600 s |
|---|---:|---:|
| Summed solver time | 21.7 h | 40.5 h (~1.9×) |
| Wall-clock @ 8 workers × 4 threads | ~2.7 h | ~5.1 h |
| Median instance | 68 s | 73 s |
| Mean instance | 140 s | 261 s |
| Max instance | 305 s | 614 s |

The median instance is essentially unchanged — almost all the extra time is spent on the ~183 hard instances.

---

## Bottom line

600 s is a **strict but modest** improvement for ~2× the compute: **+15 proven optima, +1 valid plan,
0.13 % lower total Z, nothing worse.** It is worth it if you want the strongest possible MILP reference
(e.g. to benchmark the RL against), but the leftover gap is structural — going to 1200 s would likely give
similarly small returns. For the headline results the 300 s baseline is already very close; the 600 s run
mainly tightens the optimality proof on the mid-difficulty instances.
