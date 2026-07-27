# BinPacking_FFD_HS_vs_Classical

**CSC 2400 – Design and Analysis of Algorithms | Summer 2026**

A comparison of classical bin packing heuristics against the Harmony Search metaheuristic, investigating solution quality and runtime tradeoffs across multiple input sizes and distributions.

---

## Team Members

- Jordan

---

## Problem Description

The **1D Bin Packing Problem** asks: given *n* items with weights in (0, 1] and bins of capacity 1, what is the minimum number of bins needed to pack all items?

Bin Packing is **NP-Hard** — no known polynomial-time algorithm always produces the optimal solution. This project compares greedy heuristics, an exact method, and a nature-inspired metaheuristic to investigate when each approach is preferable.

---

## Algorithms Implemented

| Algorithm | File | Type |
|---|---|---|
| First Fit (FF) | `code/first_fit.py` | Classical greedy |
| First Fit Decreasing (FFD) | `code/first_fit_decreasing.py` | Classical greedy |
| Best Fit (BF) | `code/best_fit.py` | Classical greedy |
| Best Fit Decreasing (BFD) | `code/best_fit_decreasing.py` | Classical greedy |
| Branch and Bound (B&B) | `code/branch_and_bound.py` | Exact (small n only) |
| Harmony Search (HS) | `code/harmony_search.py` | Nature-inspired metaheuristic |

---

## Repository Structure

```
BinPacking_FFD_HS_vs_Classical/
├── code/
│   ├── first_fit.py
│   ├── first_fit_decreasing.py
│   ├── best_fit.py
│   ├── best_fit_decreasing.py
│   ├── branch_and_bound.py
│   ├── harmony_search.py
│   ├── data_generator.py
│   ├── experiment.py
│   ├── plot_results.py
│   └── test_algorithms.py
├── results/           # CSV output from experiment.py
├── graphs/            # PNG plots from plot_results.py
├── report/            # Final written report (PDF)
├── slides/            # Presentation slides
├── references/        # Papers and citations
├── data/              # OR-Library benchmark instances (optional)
├── requirements.txt
└── README.md
```

---

## Datasets

- **Synthetic (primary):** Uniform random weights in [0.1, 1.0] and clustered weights around 0.4, generated via `data_generator.py`.
- **Benchmark (secondary):** [OR-Library Bin Packing Instances](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/binpackinfo.html) and [BPPLIB](https://site.unibo.it/operations-research/en/research/bpplib-a-bin-packing-problem-library).

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run smoke tests (verify all algorithms work)
```bash
cd code
python test_algorithms.py
```

### 3. Run full experiments
```bash
cd code
python experiment.py
```
Results are saved to `/results/results_uniform.csv` and `/results/results_clustered.csv`.

### 4. Generate graphs
```bash
cd code
python plot_results.py
```
Plots are saved to `/graphs/`.

> **Note:** Branch and Bound is only run for n ≤ 50 due to exponential worst-case runtime. A 30-second timeout is enforced per instance.

---

## Research Questions

1. How does solution quality (bins used) differ across algorithms as n increases from 20 to 1,000?
2. How does runtime scale with n, and at what point does Harmony Search become slower than FFD despite potentially using fewer bins?
3. How sensitive is Harmony Search solution quality to its parameters (HMS, HMCR, PAR)?

---

## GenAI Usage Disclosure

AI assistance (Claude, Anthropic) was used for drafting support during project planning (Check 1) and for code scaffolding during Check 2. All algorithmic logic, complexity analysis, and experimental design reflect the student's own understanding from CSC 2400 coursework. All code has been reviewed and tested for correctness.
