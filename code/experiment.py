"""
ALGORITHM: Experiment Runner
PURPOSE:   Run all bin packing algorithms across multiple input sizes and
           distributions, collect metrics, and save results to CSV.

METRICS COLLECTED PER TRIAL:
  - bins used
  - runtime (ms) — algorithm only, excludes data generation/preprocessing
  - peak memory (KB) — Python heap via tracemalloc
  - wasted space — total unused capacity across all bins
  - pct gap from reference — B&B optimal for n<=64; best-known (best
    heuristic result) for n>64. Comparisons at n>64 are explicitly labeled
    as gaps from best-known, NOT from the true optimum.

HYPOTHESIS (see harmony_search.py for full rationale):
  HS is not expected to beat FFD/BFD on solution quality for small-medium n.
  It may match greedy methods on large n with sufficient iterations.
  Runtime cost of HS will exceed all greedy methods at every input size.

EXPERIMENT MODES (command-line argument):
  python experiment.py mve    — 4 sizes, both distributions, 30 trials
  python experiment.py full   — 6 sizes, both distributions, 30 trials
  python experiment.py sweep  — OAT HS parameter study, n=128, 10 trials
  python experiment.py all    — runs mve, full, and sweep in sequence
"""

import csv
import os
import statistics
import tracemalloc

import data_generator
import first_fit
import first_fit_decreasing
import best_fit
import best_fit_decreasing
import branch_and_bound
import harmony_search

# ── Configuration ─────────────────────────────────────────────────────────

EXPERIMENT_CONFIG = {
    "input_sizes":   [32, 64, 128, 256, 512, 1024],  # powers of 2
    "mve_sizes":     [32, 64, 128, 256],              # 4 sizes for MVE
    "distributions": ["uniform", "clustered"],
    "trials":        30,
    "capacity":      1.0,
    "hs_params":     {"hms": 10, "hmcr": 0.8, "par": 0.3, "ni": 1000},
    "bb_timeout":    30.0,
    "bb_max_n":      64,   # B&B only for n<=64; larger sizes use best-known ref
    "results_dir":   os.path.join(os.path.dirname(__file__), "..", "results"),
}

HS_PARAM_SWEEP  = {
    "hms":  [5, 10, 20],
    "hmcr": [0.7, 0.8, 0.9],
    "par":  [0.1, 0.3, 0.5],
    "ni":   [500, 1000, 5000],
}
HS_SWEEP_TRIALS = 10
HS_SWEEP_N      = 128

ALGORITHMS = ["FF", "FFD", "BF", "BFD", "B&B", "HS"]


# ── Helpers ───────────────────────────────────────────────────────────────

def measure_peak_kb(fn, *args, **kwargs):
    """Wrap fn in tracemalloc and return (result, peak_kb).
    Measures Python heap allocations only — excludes interpreter overhead."""
    tracemalloc.start()
    result = fn(*args, **kwargs)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, peak / 1024


def pct_gap(algo_bins, reference_bins):
    """gap = 100*(algo - ref)/ref. Returns None if reference unavailable."""
    if reference_bins is None or reference_bins == 0:
        return None
    return 100.0 * (algo_bins - reference_bins) / reference_bins


def fmt(v, d=4):
    return round(v, d) if v is not None else "N/A"


# ── Single trial ──────────────────────────────────────────────────────────

def run_trial(items, capacity, bb_timeout, hs_params, n):
    """
    Run all algorithms on one item list.
    Returns dict: algo -> (num_bins, runtime_ms, peak_kb, wasted_space)
    Also stores '__reference__' and '__ref_is_optimal__' for gap labeling.
    """
    cfg = EXPERIMENT_CONFIG
    results = {}

    # Greedy heuristics — 4-tuple return: (bins, rt, assignment, waste)
    for label, mod in [("FF",  first_fit),
                       ("FFD", first_fit_decreasing),
                       ("BF",  best_fit),
                       ("BFD", best_fit_decreasing)]:
        (bins, rt, _, waste), peak_kb = measure_peak_kb(mod.run, items, capacity)
        results[label] = (bins, rt, peak_kb, waste)

    # Branch and Bound — exact for n<=64 only
    if n <= cfg["bb_max_n"]:
        (bins, rt, timed_out), peak_kb = measure_peak_kb(
            branch_and_bound.run, items, capacity, bb_timeout
        )
        results["B&B"] = (bins if not timed_out else None, rt, peak_kb, None)
    else:
        results["B&B"] = (None, None, None, None)

    # Harmony Search — 4-tuple return: (bins, rt, history, waste)
    (bins, rt, _, waste), peak_kb = measure_peak_kb(
        harmony_search.run, items, capacity,
        hms=hs_params["hms"], hmcr=hs_params["hmcr"],
        par=hs_params["par"], ni=hs_params["ni"], seed=None,
    )
    results["HS"] = (bins, rt, peak_kb, waste)

    # Reference for gap calculation
    bb_bins = results["B&B"][0]
    if bb_bins is not None:
        # True optimum from B&B — label clearly as optimal
        results["__reference__"]       = bb_bins
        results["__ref_is_optimal__"]  = True
    else:
        # Best solution found across all heuristics — NOT true optimum
        results["__reference__"]       = min(
            v[0] for v in results.values()
            if isinstance(v, tuple) and v[0] is not None
        )
        results["__ref_is_optimal__"]  = False

    return results


# ── Aggregation ───────────────────────────────────────────────────────────

def aggregate(trial_results):
    aggregated = {}
    for algo in ALGORITHMS:
        bins_list  = [t[algo][0] for t in trial_results if t[algo][0] is not None]
        rt_list    = [t[algo][1] for t in trial_results if t[algo][1] is not None]
        mem_list   = [t[algo][2] for t in trial_results if t[algo][2] is not None]
        waste_list = [t[algo][3] for t in trial_results if t[algo][3] is not None]
        gap_list   = [
            pct_gap(t[algo][0], t["__reference__"])
            for t in trial_results
            if t[algo][0] is not None and t["__reference__"] is not None
        ]
        gap_list = [g for g in gap_list if g is not None]

        # Track whether the gap reference was optimal or best-known
        ref_optimal_count = sum(
            1 for t in trial_results if t.get("__ref_is_optimal__", False)
        )
        ref_label = "optimal" if ref_optimal_count == len(trial_results) \
                    else "best-known" if ref_optimal_count == 0 \
                    else "mixed"

        def sm(lst): return statistics.mean(lst)  if lst else None
        def ss(lst): return statistics.stdev(lst) if len(lst) > 1 else (0.0 if lst else None)

        aggregated[algo] = {
            "bins_mean":     sm(bins_list),
            "bins_stdev":    ss(bins_list),
            "rt_mean_ms":    sm(rt_list),
            "rt_stdev_ms":   ss(rt_list),
            "mem_mean_kb":   sm(mem_list),
            "mem_stdev_kb":  ss(mem_list),
            "waste_mean":    sm(waste_list),
            "waste_stdev":   ss(waste_list),
            "gap_mean_pct":  sm(gap_list),
            "gap_stdev_pct": ss(gap_list),
            "gap_reference": ref_label,
            "n_valid":       len(bins_list),
        }
    return aggregated


def write_csv(outpath, rows):
    fieldnames = [
        "n", "algorithm",
        "bins_mean", "bins_stdev",
        "rt_mean_ms", "rt_stdev_ms",
        "mem_mean_kb", "mem_stdev_kb",
        "waste_mean", "waste_stdev",
        "gap_mean_pct", "gap_stdev_pct",
        "gap_reference",   # 'optimal', 'best-known', or 'mixed'
        "n_valid_trials",
    ]
    with open(outpath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


# ── Main experiment ────────────────────────────────────────────────────────

def run_main_experiment(mve_only=False):
    cfg   = EXPERIMENT_CONFIG
    sizes = cfg["mve_sizes"] if mve_only else cfg["input_sizes"]
    tag   = "mve" if mve_only else "full"
    os.makedirs(cfg["results_dir"], exist_ok=True)

    for dist in cfg["distributions"]:
        outpath = os.path.join(cfg["results_dir"], f"results_{dist}_{tag}.csv")
        rows = []

        for n in sizes:
            print(f"  [{dist}]  n={n} ...", end="", flush=True)
            trial_results = []
            for trial in range(cfg["trials"]):
                items = data_generator.generate(n, dist=dist, seed=trial)
                trial_results.append(
                    run_trial(items, cfg["capacity"], cfg["bb_timeout"],
                              cfg["hs_params"], n)
                )
            agg = aggregate(trial_results)
            for algo in ALGORITHMS:
                a = agg[algo]
                rows.append({
                    "n": n, "algorithm": algo,
                    "bins_mean":     fmt(a["bins_mean"]),
                    "bins_stdev":    fmt(a["bins_stdev"]),
                    "rt_mean_ms":    fmt(a["rt_mean_ms"]),
                    "rt_stdev_ms":   fmt(a["rt_stdev_ms"]),
                    "mem_mean_kb":   fmt(a["mem_mean_kb"]),
                    "mem_stdev_kb":  fmt(a["mem_stdev_kb"]),
                    "waste_mean":    fmt(a["waste_mean"]),
                    "waste_stdev":   fmt(a["waste_stdev"]),
                    "gap_mean_pct":  fmt(a["gap_mean_pct"]),
                    "gap_stdev_pct": fmt(a["gap_stdev_pct"]),
                    "gap_reference": a["gap_reference"],
                    "n_valid_trials": a["n_valid"],
                })
            print(" done.")

        write_csv(outpath, rows)
        print(f"  Saved: {outpath}")


# ── HS OAT parameter sweep ────────────────────────────────────────────────

def run_hs_sweep():
    """OAT sweep: vary one HS parameter at a time, hold others at defaults."""
    cfg      = EXPERIMENT_CONFIG
    defaults = cfg["hs_params"].copy()
    os.makedirs(cfg["results_dir"], exist_ok=True)

    outpath    = os.path.join(cfg["results_dir"], "results_hs_sweep.csv")
    fieldnames = ["varied_param", "param_value",
                  "bins_mean", "bins_stdev",
                  "rt_mean_ms", "rt_stdev_ms",
                  "waste_mean", "waste_stdev",
                  "gap_vs_ffd_mean_pct", "gap_vs_ffd_stdev_pct"]
    rows = []

    for param, values in HS_PARAM_SWEEP.items():
        for val in values:
            params = defaults.copy()
            params[param] = val
            print(f"  HS sweep: {param}={val} ...", end="", flush=True)

            bins_list, rt_list, waste_list, gap_list = [], [], [], []
            for trial in range(HS_SWEEP_TRIALS):
                items = data_generator.generate(HS_SWEEP_N, dist="uniform", seed=trial)
                # FFD as reference: B&B too slow at n=128
                ffd_bins, _, _, _ = first_fit_decreasing.run(items)
                hs_bins, rt, _, waste = harmony_search.run(
                    items, cfg["capacity"],
                    hms=params["hms"], hmcr=params["hmcr"],
                    par=params["par"], ni=params["ni"], seed=trial,
                )
                bins_list.append(hs_bins)
                rt_list.append(rt)
                waste_list.append(waste)
                gap_list.append(pct_gap(hs_bins, ffd_bins))

            gap_list = [g for g in gap_list if g is not None]
            rows.append({
                "varied_param":        param,
                "param_value":         val,
                "bins_mean":           fmt(statistics.mean(bins_list)),
                "bins_stdev":          fmt(statistics.stdev(bins_list) if len(bins_list) > 1 else 0),
                "rt_mean_ms":          fmt(statistics.mean(rt_list)),
                "rt_stdev_ms":         fmt(statistics.stdev(rt_list)   if len(rt_list)   > 1 else 0),
                "waste_mean":          fmt(statistics.mean(waste_list)),
                "waste_stdev":         fmt(statistics.stdev(waste_list) if len(waste_list) > 1 else 0),
                "gap_vs_ffd_mean_pct": fmt(statistics.mean(gap_list))  if gap_list else "N/A",
                "gap_vs_ffd_stdev_pct":fmt(statistics.stdev(gap_list) if len(gap_list) > 1 else 0) if gap_list else "N/A",
            })
            print(" done.")

    with open(outpath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"  Saved: {outpath}")


# ── Entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "mve"

    if mode == "mve":
        print("=== MVE (n=32,64,128,256) ===")
        run_main_experiment(mve_only=True)
    elif mode == "full":
        print("=== Full Experiment (n=32..1024) ===")
        run_main_experiment(mve_only=False)
    elif mode == "sweep":
        print("=== HS OAT Parameter Sweep (n=128) ===")
        run_hs_sweep()
    elif mode == "all":
        run_main_experiment(mve_only=True)
        run_main_experiment(mve_only=False)
        run_hs_sweep()
    else:
        print("Usage: python experiment.py [mve|full|sweep|all]")

    print("\nDone.")
