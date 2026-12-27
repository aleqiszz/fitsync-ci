# Part 1: Data and neural network (Raga)

Put the data preparation and neural network work here: DeepFashion subset, Fashion-CLIP 512-d embeddings,
test wardrobes, and the models for tagging, compatibility, similarity and versatility.

## Files

| File | What it is |
| --- | --- |
| `smart_wardrobe_part1_mlp.py` | Model A (category, pattern and attribute tagger), Model B1 (compatibility, proxy labels), Model B2 (similarity against the 0.88 cosine cut-off), versatility simulator and the mean ± SD summary |

Run it from this folder with `wardrobe_data/` in place (about 30 seconds on a laptop CPU):

```
pip install numpy pandas matplotlib scikit-learn
python smart_wardrobe_part1_mlp.py
```

It writes `model_a.png`, `model_b_roc.png`, `versatility_considering.csv`, `versatility_core_W1.csv` and `metrics_summary.csv` into `wardrobe_data/`.
The file uses `# %%` cell markers, so VS Code can also run it cell by cell.

## Handoff to the other parts

| File | Used by |
| --- | --- |
| `handoff/part2/fuzzy_inputs.csv` (`item_id, wardrobe_id, status, similarity_score, versatility_gain, wear_count_90d, days_owned`) | Part 2 |
| `handoff/part3/` (coverage, gap closure, similarity and compatibility matrices, models) | Part 3 |
| `handoff/part4/` (predictions, seeds, splits) | Part 4 |

The data folder `wardrobe_data/` is not committed (it holds `.csv`, `.npy` and `.joblib` files).
Share it through the group's Google Drive and keep its file names and columns the same when real data replaces the synthetic set.
