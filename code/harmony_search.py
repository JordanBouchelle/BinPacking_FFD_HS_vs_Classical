"""
ALGORITHM: Harmony Search (HS)
PURPOSE:   Nature-inspired metaheuristic that maintains a Harmony Memory (HM)
           of candidate solutions. Each iteration generates a new solution by
           either (a) copying from memory with pitch adjustment, or
           (b) random improvisation. The new solution replaces the worst in HM
           if it improves on it, mimicking how musicians converge toward harmony.

           Solution encoding: each solution is a permutation of items. The
           permutation is decoded greedily via First Fit to count bins.
           Pitch adjustment swaps two positions in the permutation.

HYPOTHESIS (stated before running experiments):
    HS is NOT expected to outperform FFD or BFD on solution quality for small
    to medium n (32–256). The greedy decreasing heuristics are well-tuned for
    1D bin packing and are hard to beat without a problem-specific local search.
    However, HS may match or slightly beat the greedy methods on larger n
    (512–1024) if given enough iterations, because its global search can
    occasionally escape local optima that greedy methods fall into.

    On runtime, HS will be significantly slower than all greedy heuristics at
    every input size, since each iteration requires decoding a full permutation.
    B&B will be faster than HS for very small n but becomes infeasible above n=64.

    The primary value of HS in this comparison is demonstrating the quality-
    runtime tradeoff: does the additional compute time produce meaningfully
    fewer bins? The hypothesis is that for most practical input sizes it does
    not, making FFD the preferred algorithm when runtime matters.

INPUT:     items -- list of floats in (0, 1], each representing item weight
           capacity -- float, bin capacity (default 1.0)
           hms  -- int,   Harmony Memory Size (default 10)
           hmcr -- float, Harmony Memory Consideration Rate (default 0.8)
           par  -- float, Pitch Adjustment Rate (default 0.3)
           ni   -- int,   Number of Iterations (default 1000)
           seed -- int or None, random seed for reproducibility
OUTPUT:    best_bins  -- int, fewest bins found across all iterations
           runtime_ms -- float, wall-clock time in milliseconds
           history    -- list of int, best bin count after each iteration
"""

import random
import time
from first_fit import wasted_space


# ── helpers ────────────────────────────────────────────────────────────────

def _decode(permutation, capacity):
    """Apply First Fit to a permutation and return (num_bins, assignment)."""
    bins = []
    assignment = []
    for item in permutation:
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
    return len(bins), assignment


def _random_permutation(items, rng):
    perm = list(items)
    rng.shuffle(perm)
    return perm


def _pitch_adjust(perm, rng):
    """Swap two random positions (small neighbourhood move)."""
    n = len(perm)
    if n < 2:
        return perm
    i, j = rng.sample(range(n), 2)
    perm = list(perm)
    perm[i], perm[j] = perm[j], perm[i]
    return perm


# ── main algorithm ─────────────────────────────────────────────────────────

def harmony_search(items, capacity=1.0, hms=10, hmcr=0.8, par=0.3,
                   ni=1000, seed=None):
    rng = random.Random(seed)

    # Initialise Harmony Memory
    hm_perms = [_random_permutation(items, rng) for _ in range(hms)]
    hm_costs = [_decode(p, capacity)[0] for p in hm_perms]

    best_cost       = min(hm_costs)
    best_assignment = _decode(hm_perms[hm_costs.index(best_cost)], capacity)[1]
    history = []

    for _ in range(ni):
        if rng.random() < hmcr:
            idx = rng.randrange(hms)
            new_perm = list(hm_perms[idx])
            if rng.random() < par:
                new_perm = _pitch_adjust(new_perm, rng)
        else:
            new_perm = _random_permutation(items, rng)

        new_cost, new_assignment = _decode(new_perm, capacity)

        worst_idx = hm_costs.index(max(hm_costs))
        if new_cost < hm_costs[worst_idx]:
            hm_perms[worst_idx] = new_perm
            hm_costs[worst_idx] = new_cost

        if new_cost < best_cost:
            best_cost       = new_cost
            best_assignment = new_assignment

        history.append(best_cost)

    return best_cost, history, best_assignment


def run(items, capacity=1.0, hms=10, hmcr=0.8, par=0.3, ni=1000, seed=None):
    """
    Run Harmony Search and return (num_bins, runtime_ms, history, total_wasted).

    TIMING SCOPE: runtime_ms covers the full HS loop including harmony memory
    initialisation and all ni iterations of improvisation and decoding. It does
    NOT include data generation or file loading; items are assumed to already
    be in memory. The decode step (First Fit on a permutation) is inside the
    timed region because it is called once per iteration and is part of the
    algorithm's core cost.
    """
    start = time.perf_counter()
    best_bins, history, best_assignment = harmony_search(
        items, capacity=capacity, hms=hms, hmcr=hmcr,
        par=par, ni=ni, seed=seed
    )
    elapsed = (time.perf_counter() - start) * 1000
    waste = wasted_space(best_assignment, capacity)
    return best_bins, elapsed, history, waste
