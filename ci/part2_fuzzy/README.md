# Part 2: Fuzzy inference system (Alia)

Two Mamdani fuzzy inference systems with centroid defuzzification.

| System | Inputs | Output |
| --- | --- | --- |
| Shopping FIS | similarity (0-1), versatility gain (0-10 outfits) | suitability 0-100; Buy at 70 or more, Maybe at 40 or more, otherwise Skip |
| Wear Insight FIS | wear rate (wears per 30 days), days owned | neglect 0-100; Rarely worn at 65 or more, Watch at 35 or more, otherwise Active |

## Files

| File | What it is |
| --- | --- |
| `fuzzy.py` | The two systems and the functions Part 3 imports |
| `Part2_Fuzzy_FitSync.ipynb` | Plots, scoring of the Part 1 items, comparison with the current rules, stability and scenario tests |
| `outputs/fuzzy_scores.csv` | Suitability and verdict for the 10 considering items (for Part 3 and Part 4) |
| `outputs/neglect_scores.csv` | Neglect score and label for the 44 owned items (for Part 4) |
| `outputs/scenarios_40.csv` | 40 scenarios for all four members to label Buy / Maybe / Skip |

## Using it from Part 3

```python
from fuzzy import shopping_check, neglect_check

shopping_check(similarity=0.02, versatility_gain=9)
# {'suitability': 91.4, 'verdict': 'Buy', 'reason': 'Little overlap with what you own; adds 9 new outfit(s).'}

neglect_check(wear_count_90d=0, days_owned=120)
# {'wear_rate_30d': 0.0, 'neglect': 83.3, 'label': 'Rarely worn'}
```

Both functions are safe to call from FastAPI endpoints (a lock guards the shared simulation objects).

## Running the notebook

1. `pip install -r requirements.txt`
2. Put Raga's `wardrobe_data` folder in `ci/part1_nn/` (or next to the notebook).
3. Open `Part2_Fuzzy_FitSync.ipynb` from this folder and run all cells.

## Results on the Part 1 synthetic data

- Shopping FIS: 2 Buy, 6 Maybe, 2 Skip for the 10 considering items.
- Wear Insight FIS: 9 of 44 owned items labelled Rarely worn.
- Stability: the largest score shift is 2.82 points per step (target: 3 or less).
- Scenario agreement: waiting for all four members' labels.
