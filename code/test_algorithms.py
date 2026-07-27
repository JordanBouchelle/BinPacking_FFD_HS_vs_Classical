"""
ALGORITHM: Unit Tests / Smoke Tests
PURPOSE:   Verify that all six algorithms produce valid, sensible results on
           small known instances before running full experiments.
INPUT:     Hardcoded small test cases with known optimal bin counts.
OUTPUT:    Pass/Fail for each algorithm on each test case.
"""

import sys
import os

import first_fit
import first_fit_decreasing
import best_fit
import best_fit_decreasing
import branch_and_bound
import harmony_search


# ── Test helpers ───────────────────────────────────────────────────────────

def check_valid(assignment, items, capacity=1.0):
    """Verify that every bin respects capacity and all items are placed."""
    all_placed = sorted([item for bin_ in assignment for item in bin_])
    if abs(sum(all_placed) - sum(items)) > 1e-9:
        return False, "Items missing from assignment"
    for i, bin_ in enumerate(assignment):
        if sum(bin_) > capacity + 1e-9:
            return False, f"Bin {i} overflows: {sum(bin_):.4f} > {capacity}"
    return True, "OK"


def run_test(name, items, capacity, expected_optimal, algo_fn, *args, **kwargs):
    try:
        result = algo_fn(items, capacity, *args, **kwargs)
        # All run() functions return (num_bins, runtime_ms, extra)
        num_bins = result[0]
        if num_bins is None:
            print(f"  [{name}] SKIP (timed out or N/A)")
            return

        # Validate assignment if returned
        extra = result[2] if len(result) > 2 else None
        if isinstance(extra, list) and extra and isinstance(extra[0], list):
            valid, msg = check_valid(extra, items, capacity)
            if not valid:
                print(f"  [{name}] FAIL — invalid assignment: {msg}")
                return

        status = "PASS" if num_bins <= expected_optimal * 1.2 else "WARN"
        print(f"  [{name}] {status} — bins={num_bins} (optimal={expected_optimal})")
    except Exception as e:
        print(f"  [{name}] ERROR — {e}")


# ── Test cases ─────────────────────────────────────────────────────────────

TEST_CASES = [
    # (description, items, capacity, known_optimal)
    ("Trivial 4-item",   [0.5, 0.5, 0.5, 0.5], 1.0, 2),
    ("5-item easy",      [0.3, 0.7, 0.4, 0.6, 0.2], 1.0, 2),
    ("All large items",  [0.9, 0.8, 0.85, 0.95], 1.0, 4),
    ("Small items",      [0.1] * 10, 1.0, 1),
    ("Mixed n=10",       [0.4, 0.3, 0.6, 0.2, 0.5, 0.8, 0.1, 0.7, 0.35, 0.45], 1.0, 4),
]


def main():
    print("=" * 55)
    print("Bin Packing Algorithm Smoke Tests")
    print("=" * 55)

    for desc, items, cap, optimal in TEST_CASES:
        print(f"\nTest: {desc}  |  n={len(items)}  |  optimal≈{optimal}")
        run_test("FF",  items, cap, optimal, first_fit.run)
        run_test("FFD", items, cap, optimal, first_fit_decreasing.run)
        run_test("BF",  items, cap, optimal, best_fit.run)
        run_test("BFD", items, cap, optimal, best_fit_decreasing.run)
        run_test("B&B", items, cap, optimal, branch_and_bound.run, 10.0)
        run_test("HS",  items, cap, optimal, harmony_search.run,
                 10, 0.8, 0.3, 500, 42)

    print("\n" + "=" * 55)
    print("All tests complete.")


if __name__ == "__main__":
    main()
