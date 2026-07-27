"""
ALGORITHM: Dataset Generation Utilities
PURPOSE:   Generate synthetic bin packing instances (uniform and clustered)
           and load standard OR-Library benchmark instances from file.
INPUT:     n        -- int, number of items
           seed     -- int or None, random seed
           dist     -- str, 'uniform' or 'clustered'
OUTPUT:    items    -- list of floats, item weights in (0, 1]
"""

import random
import os


# ── Synthetic generators ───────────────────────────────────────────────────

def uniform(n, low=0.1, high=1.0, seed=None):
    """
    Generate n item weights drawn uniformly from [low, high].
    Default: Uniform(0.1, 1.0) — avoids near-zero items that trivially pack.
    """
    rng = random.Random(seed)
    return [rng.uniform(low, high) for _ in range(n)]


def clustered(n, center=0.4, spread=0.1, seed=None):
    """
    Generate n item weights clustered around `center` with Gaussian spread.
    Weights are clipped to (0.05, 1.0] to stay physically meaningful.
    This models real-world scenarios where items have similar sizes.
    """
    rng = random.Random(seed)
    items = []
    for _ in range(n):
        w = rng.gauss(center, spread)
        w = max(0.05, min(1.0, w))
        items.append(w)
    return items


# ── OR-Library loader ──────────────────────────────────────────────────────

def load_orlib(filepath):
    """
    Parse a single OR-Library bin packing instance file.

    Expected format (one problem per file):
        Line 1: number of items (n)
        Line 2: bin capacity (C)
        Lines 3..n+2: one integer item weight per line

    Weights are normalised to (0, 1] by dividing by capacity.

    Returns: (items, capacity=1.0)
    """
    with open(filepath, 'r') as f:
        lines = [l.strip() for l in f if l.strip()]

    n        = int(lines[0])
    capacity = int(lines[1])
    weights  = [int(lines[i + 2]) / capacity for i in range(n)]

    return weights, 1.0


# ── convenience ───────────────────────────────────────────────────────────

def generate(n, dist='uniform', seed=None):
    """Generate items by distribution name ('uniform' or 'clustered')."""
    if dist == 'uniform':
        return uniform(n, seed=seed)
    elif dist == 'clustered':
        return clustered(n, seed=seed)
    else:
        raise ValueError(f"Unknown distribution: {dist}. Use 'uniform' or 'clustered'.")
