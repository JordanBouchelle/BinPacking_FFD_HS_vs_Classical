"""
ALGORITHM: First Fit (FF)
PURPOSE:   Greedy bin packing — place each item into the first bin that has enough
           remaining capacity. If no bin fits, open a new one.
INPUT:     items    -- list of floats in (0, 1], each representing item weight
           capacity -- float, bin capacity (default 1.0)
OUTPUT:    assignment -- list of lists; each inner list holds the weights in that bin
           num_bins   -- int, total number of bins used
"""

import time


def first_fit(items, capacity=1.0):
    bins = []       # bins[i] = remaining space in bin i
    assignment = []

    for item in items:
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


def wasted_space(assignment, capacity=1.0):
    """
    Total unused capacity across all bins.
    wasted = sum over bins of (capacity - sum of items in bin).
    Two algorithms may use the same number of bins but pack them differently;
    this metric captures that difference.
    """
    return sum(capacity - sum(b) for b in assignment)


def run(items, capacity=1.0):
    """
    Run First Fit and return (num_bins, runtime_ms, bin_assignment, total_wasted).

    TIMING SCOPE: runtime_ms covers only the algorithm's execution — the placement
    loop and bin tracking. It does NOT include data generation or preprocessing
    (sorting, loading from file). Items are assumed to already be in memory.
    """
    start = time.perf_counter()
    assignment, num_bins = first_fit(items, capacity)
    elapsed = (time.perf_counter() - start) * 1000
    waste = wasted_space(assignment, capacity)
    return num_bins, elapsed, assignment, waste
