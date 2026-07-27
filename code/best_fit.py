"""
ALGORITHM: Best Fit (BF)
PURPOSE:   For each item, find the bin with the least remaining space that
           still fits the item (tightest fit). If no bin fits, open a new one.
           This reduces wasted space compared to First Fit.
INPUT:     items    -- list of floats in (0, 1], each representing item weight
           capacity -- float, bin capacity (default 1.0)
OUTPUT:    assignment -- list of lists; each inner list holds weights in that bin
           num_bins   -- int, total number of bins used
"""

import time
from first_fit import wasted_space


def best_fit(items, capacity=1.0):
    bins = []
    assignment = []

    for item in items:
        best_idx = -1
        best_space = float('inf')

        for i in range(len(bins)):
            remaining = bins[i]
            if remaining >= item and remaining < best_space:
                best_space = remaining
                best_idx = i

        if best_idx == -1:
            bins.append(capacity - item)
            assignment.append([item])
        else:
            bins[best_idx] -= item
            assignment[best_idx].append(item)

    return assignment, len(assignment)


def run(items, capacity=1.0):
    """
    Run Best Fit and return (num_bins, runtime_ms, bin_assignment, total_wasted).

    TIMING SCOPE: runtime_ms covers only the algorithm's execution — the
    bin-selection scan and placement. It does NOT include data generation
    or preprocessing; items are assumed to already be in memory.
    """
    start = time.perf_counter()
    assignment, num_bins = best_fit(items, capacity)
    elapsed = (time.perf_counter() - start) * 1000
    waste = wasted_space(assignment, capacity)
    return num_bins, elapsed, assignment, waste
