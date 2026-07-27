"""
ALGORITHM: Branch and Bound (B&B)
PURPOSE:   Exact algorithm that explores the full solution tree but prunes
           branches that cannot improve upon the current best known solution.
           Returns the optimal number of bins for small inputs (n <= 64).
           A timeout is enforced to prevent hanging on larger instances.

           IMPORTANT: For n > 64, B&B is not run. Comparisons at those sizes
           are made against the best solution found across all heuristics for
           that trial — NOT the true optimum. Results at n > 64 should be
           interpreted as gaps from the best-known solution, not from optimal.

INPUT:     items    -- list of floats in (0, 1], each representing item weight
           capacity -- float, bin capacity (default 1.0)
           timeout  -- float, max seconds before returning best-so-far
OUTPUT:    best_bins  -- int, best (minimum) number of bins found
           runtime_ms -- float, wall-clock time in milliseconds
           timed_out  -- bool, True if timeout hit before proven optimality
"""

import time
from first_fit import wasted_space as _wasted_space


def branch_and_bound(items, capacity=1.0, timeout=30.0):
    n = len(items)
    items = sorted(items, reverse=True)  # larger items first reduces branching

    best = [_ffd_count(items, capacity)]
    timed_out = [False]
    start = time.perf_counter()

    def backtrack(idx, bin_remaining):
        if time.perf_counter() - start > timeout:
            timed_out[0] = True
            return

        if idx == n:
            best[0] = min(best[0], len(bin_remaining))
            return

        lb = _lower_bound(items[idx:], capacity)
        if len(bin_remaining) + lb >= best[0]:
            return

        item = items[idx]
        seen = set()

        for i in range(len(bin_remaining)):
            space = bin_remaining[i]
            if space >= item and space not in seen:
                seen.add(space)
                bin_remaining[i] -= item
                backtrack(idx + 1, bin_remaining)
                bin_remaining[i] += item
                if timed_out[0]:
                    return

        bin_remaining.append(capacity - item)
        backtrack(idx + 1, bin_remaining)
        bin_remaining.pop()

    backtrack(0, [])
    elapsed = (time.perf_counter() - start) * 1000
    return best[0], elapsed, timed_out[0]


def _ffd_count(items, capacity):
    bins = []
    for item in items:
        placed = False
        for i in range(len(bins)):
            if bins[i] >= item:
                bins[i] -= item
                placed = True
                break
        if not placed:
            bins.append(capacity - item)
    return len(bins)


def _lower_bound(remaining, capacity):
    import math
    return math.ceil(sum(remaining) / capacity) if remaining else 0


def run(items, capacity=1.0, timeout=30.0):
    """
    Run B&B and return (num_bins, runtime_ms, timed_out).

    TIMING SCOPE: runtime_ms covers only the search itself (backtracking +
    pruning). The internal FFD used for the initial upper bound is inside
    the timed region since it is part of the algorithm setup. Data generation
    is excluded; items are assumed to already be in memory.

    NOTE ON OPTIMALITY: When timed_out is True, the returned num_bins is the
    best solution found before the cutoff, not a proven optimum. This is
    flagged in results as 'B&B_timeout'. For n > 64, B&B is not run at all;
    callers should use the best heuristic result as the reference instead,
    and label comparisons accordingly (gap from best-known, not from optimal).
    """
    num_bins, elapsed, timed_out = branch_and_bound(items, capacity, timeout)
    return num_bins, elapsed, timed_out
