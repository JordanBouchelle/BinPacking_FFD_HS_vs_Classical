"""
ALGORITHM: First Fit Decreasing (FFD)
PURPOSE:   Sort items from largest to smallest, then apply First Fit.
           Sorting pre-fills bins with large items first, leaving less
           awkward leftover space and achieving a tighter packing than FF.
INPUT:     items    -- list of floats in (0, 1], each representing item weight
           capacity -- float, bin capacity (default 1.0)
OUTPUT:    assignment -- list of lists; each inner list holds weights in that bin
           num_bins   -- int, total number of bins used
"""

import time
from first_fit import wasted_space


def first_fit_decreasing(items, capacity=1.0):
    sorted_items = sorted(items, reverse=True)   # Theta(n log n)

    bins = []
    assignment = []

    for item in sorted_items:
        placed = False
        for i in range(len(bins)):
            if bins[i] >= item:
                bins[i] -= item
                assignment[i].append(item)
                placed = True
                break
        if not placed:
            bins.append(capacity - item)
            assignment.append([item])

    return assignment, len(assignment)


def run(items, capacity=1.0):
    """
    Run FFD and return (num_bins, runtime_ms, bin_assignment, total_wasted).

    TIMING SCOPE: runtime_ms covers both the sort and the placement loop —
    sorting is an integral part of the FFD algorithm, not preprocessing.
    It does NOT include data generation or file loading; items are assumed
    to already be in memory as a Python list.
    """
    start = time.perf_counter()
    assignment, num_bins = first_fit_decreasing(items, capacity)
    elapsed = (time.perf_counter() - start) * 1000
    waste = wasted_space(assignment, capacity)
    return num_bins, elapsed, assignment, waste
