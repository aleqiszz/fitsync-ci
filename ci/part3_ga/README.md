# Part 3: Genetic algorithm and integration (Harith)

Put the GA and the integration work here.

- GA: binary chromosome over the user's "considering" items; fitness from coverage, gap closure,
  the Part 2 fuzzy score, redundancy, cost and a budget penalty. Check it against exhaustive search on small pools.
- Integration: import Part 1 and Part 2 functions into `ai/service/insights.py`
  (see the table in `ci/README.md` for which block each part replaces).

## Inputs from other parts

| Input | From |
| --- | --- |
| `similarity`, `compatibility` functions and `handoff/part3/` files | Part 1 |
| `fuzzy.shopping_check(similarity, versatility_gain)` and `outputs/fuzzy_scores.csv` | Part 2 |

## Outputs Produced

| File | Description |
| --- | --- |
| `outputs/ga_wardrobe_results.csv` | Per-wardrobe (`W1`–`W5`) GA selections, full fitness term breakdowns, exhaustive check, and data provenance flags |
| `outputs/ga_benchmark_30runs.csv` | 30-seed (`0..29`) benchmark comparing GA vs. exhaustive search on 15 candidates (575 combinations, up to 3 picks) |
| `outputs/ga_convergence.png` | High-DPI convergence curve (mean ± SD over 30 seeds) and GA vs. Exhaustive Optimal bar chart |
| `outputs/ga_config.json` | GA hyperparameters, fitness weights, and benchmark summary metrics |
