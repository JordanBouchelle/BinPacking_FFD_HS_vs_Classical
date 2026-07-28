"""
Results Visualization — generates all PNG graphs from experiment CSV files.
Run from inside the /code directory:
    python plot_results.py full
    python plot_results.py mve
OUTPUT: /graphs/bins_{dist}_{tag}.png
        /graphs/runtime_{dist}_{tag}.png
        /graphs/memory_{dist}_{tag}.png
        /graphs/gap_{dist}_{tag}.png
        /graphs/waste_{dist}_{tag}.png
        /graphs/hs_sweep_{param}.png  (if sweep CSV exists)
"""

import csv
import os
import sys

try:
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not found. Run: pip install matplotlib")
    sys.exit(1)

ALGORITHMS = ["FF", "FFD", "BF", "BFD", "B&B", "HS"]
COLORS     = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
MARKERS    = ["o", "s", "^", "D", "x", "*"]

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
GRAPHS_DIR  = os.path.join(os.path.dirname(__file__), "..", "graphs")


def load_csv(dist, tag):
    path = os.path.join(RESULTS_DIR, f"results_{dist}_{tag}.csv")
    if not os.path.exists(path):
        return None
    data = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            algo = row["algorithm"]
            n    = int(row["n"])
            data.setdefault(algo, {})[n] = row
    return data


def load_sweep_csv():
    path = os.path.join(RESULTS_DIR, "results_hs_sweep.csv")
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def plot_metric(data, metric_key, ylabel, title, outpath):
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    plotted = False

    for algo, color, marker in zip(ALGORITHMS, COLORS, MARKERS):
        if algo not in data:
            continue
        ns, vals = [], []
        for n in sorted(data[algo]):
            v = data[algo][n].get(metric_key, "N/A")
            try:
                vals.append(float(v))
                ns.append(n)
            except (ValueError, TypeError):
                continue
        if ns:
            ax.plot(ns, vals, label=algo, color=color,
                    marker=marker, linewidth=2, markersize=6)
            plotted = True

    if not plotted:
        print(f"  WARNING: no data found for metric '{metric_key}' — skipping {os.path.basename(outpath)}")
        plt.close()
        return

    ax.set_xlabel("Number of Items (n)", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    try:
        ax.set_xscale("log", base=2)
    except Exception:
        ax.set_xscale("log")
    ax.legend(fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()
    print(f"  Saved: {outpath}")


def plot_hs_sweep(rows):
    os.makedirs(GRAPHS_DIR, exist_ok=True)
    params = {}
    for row in rows:
        p = row["varied_param"]
        params.setdefault(p, []).append(row)

    for param, param_rows in params.items():
        labels = [r["param_value"] for r in param_rows]

        # Try both column name variants
        gap_col = "gap_vs_ffd_mean_pct" if "gap_vs_ffd_mean_pct" in param_rows[0] else "gap_mean_pct"
        bins = [float(r["bins_mean"]) if r.get("bins_mean", "N/A") != "N/A" else 0 for r in param_rows]
        gaps = [float(r[gap_col]) if r.get(gap_col, "N/A") != "N/A" else 0 for r in param_rows]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        ax1.bar(labels, bins, color="#8c564b", alpha=0.8)
        ax1.set_xlabel(param.upper(), fontsize=11)
        ax1.set_ylabel("Mean Bins Used", fontsize=11)
        ax1.set_title(f"HS Bins vs {param.upper()}", fontweight="bold")
        ax1.grid(axis="y", linestyle="--", alpha=0.5)

        ax2.bar(labels, gaps, color="#9467bd", alpha=0.8)
        ax2.set_xlabel(param.upper(), fontsize=11)
        ax2.set_ylabel("Mean Gap vs FFD (%)", fontsize=11)
        ax2.set_title(f"HS Gap vs {param.upper()}", fontweight="bold")
        ax2.grid(axis="y", linestyle="--", alpha=0.5)

        plt.suptitle(f"OAT Parameter Study: {param.upper()}  (n=128, uniform)", fontsize=12, y=1.02)
        plt.tight_layout()
        outpath = os.path.join(GRAPHS_DIR, f"hs_sweep_{param}.png")
        plt.savefig(outpath, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {outpath}")


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "full"
    os.makedirs(GRAPHS_DIR, exist_ok=True)

    for dist in ["uniform", "clustered"]:
        data = load_csv(dist, tag)
        if data is None:
            print(f"  No results file for dist={dist} tag={tag} — run experiment.py first.")
            continue

        label = dist.capitalize()

        plot_metric(data, "bins_mean",
                    "Average Bins Used",
                    f"Solution Quality vs Input Size ({label})",
                    os.path.join(GRAPHS_DIR, f"bins_{dist}_{tag}.png"))

        plot_metric(data, "rt_mean_ms",
                    "Average Runtime (ms)",
                    f"Runtime vs Input Size ({label})",
                    os.path.join(GRAPHS_DIR, f"runtime_{dist}_{tag}.png"))

        plot_metric(data, "mem_mean_kb",
                    "Peak Memory (KB)",
                    f"Peak Memory vs Input Size ({label})",
                    os.path.join(GRAPHS_DIR, f"memory_{dist}_{tag}.png"))

        plot_metric(data, "gap_mean_pct",
                    "Mean Gap from Best-Known (%)",
                    f"Solution Gap vs Input Size ({label})",
                    os.path.join(GRAPHS_DIR, f"gap_{dist}_{tag}.png"))

        plot_metric(data, "waste_mean",
                    "Total Wasted Space",
                    f"Wasted Space vs Input Size ({label})",
                    os.path.join(GRAPHS_DIR, f"waste_{dist}_{tag}.png"))

    sweep = load_sweep_csv()
    if sweep:
        plot_hs_sweep(sweep)
    else:
        print("  No HS sweep results — run: python experiment.py sweep")

    print("\nDone.")


if __name__ == "__main__":
    main()
