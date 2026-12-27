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
