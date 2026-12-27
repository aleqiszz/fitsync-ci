# Part 4: Baselines, ablations and validation (Kavi)

Put the baseline, ablation and validation work here.

- Rule-based baseline: the current scoring in `ai/service/insights.py` (`shopping_check()` and `usage_of()`).
- Random and greedy baselines for the GA.
- Ablations: no-NN, no-Fuzzy and no-GA, over at least 5 runs or folds with fixed seeds.
- 50-pair labelling and the 8-user evaluation.

## Inputs from other parts

| Input | From |
| --- | --- |
| `handoff/part4/` (predictions, seeds, splits) | Part 1 |
| `outputs/fuzzy_scores.csv`, `outputs/neglect_scores.csv` | Part 2 |
| GA results | Part 3 |
