# FitSync AI Module 6: computational intelligence project (BAXI2123)

This folder holds the group's CI work for Module 6 (Wardrobe Insights and Smart Shopping).
The app code outside `ci/` is the FitSync Workshop 2 prototype (Wardrobe and Insights modules only).

The project replaces the fixed thresholds in `ai/service/insights.py` with three CI components:
a neural network scores garments, fuzzy logic grades those scores, and a genetic algorithm picks the best purchase.

## How a shopping check flows

```
User uploads a photo of a candidate item (Insights page, src/modules/insights/ShoppingCheck.tsx)
        |
        v
POST /shopping-check                 (ai/service/main.py)
        |
        v
insights.shopping_check()            (ai/service/insights.py)
  1. Fashion-CLIP embedding           existing /embed
  2. Part 1, neural network           similarity and compatibility -> new outfits (versatility gain)
  3. Part 2, fuzzy logic              suitability 0-100 -> Buy / Maybe / Skip
  4. Part 3, genetic algorithm        best item or set among the user's "considering" items
        |
        v
JSON back to the UI: verdict, score, reasons
```

Wear Insights follows `POST /insights` -> `insights.usage_of()`, where the Part 2 neglect score replaces the "rarely worn" status.

## Folders and owners

| Folder | Part | Owner | Delivers |
| --- | --- | --- | --- |
| `part1_nn/` | Data and neural network | Raga | Embeddings, trained models, `handoff/` files for Parts 2-4 |
| `part2_fuzzy/` | Fuzzy inference system | Alia | `fuzzy.py` (`shopping_check`, `neglect_check`), notebook, `outputs/` |
| `part3_ga/` | Genetic algorithm and integration | Harith | GA module, changes in `ai/service/insights.py` |
| `part4_eval/` | Baselines, ablations and validation | Kavi | Baseline and ablation notebooks, result tables |

## Where each part plugs into `ai/service/insights.py`

| Current code | Replaced by |
| --- | --- |
| `DUP_COSINE = 0.88`, `SIMILAR_COSINE = 0.80` and the near-duplicate block in `shopping_check()` | Part 1 similarity model |
| Score block in `shopping_check()` (starts at 50, verdict at 65 / 40) | `part2_fuzzy.fuzzy.shopping_check()` (done; old version kept as `shopping_check_rule()`) |
| `status` in `usage_of()` (`NEW_DAYS`, `RARE_WINDOW`, `RARE_MAX_WEARS`, `RARE_MIN_OWNED_DAYS`) | `part2_fuzzy.fuzzy.neglect_check()` (done; old version kept as `usage_of_rule()`) |
| Manual choice between "considering" items | Part 3 GA |

## How we work

1. Each member works on a branch named after their part, for example `part2-fuzzy`, and changes only their own folder.
2. When a part is ready, open a pull request into `main`. Another member reviews it before it is merged.
3. Part 3 imports the finished functions into `ai/service/` during integration.
4. Fix random seeds (`random_state`, `np.random.seed`) and log any AI use for Appendix A.

## What stays out of Git

- `.env` files (only `.env.example` is committed)
- `node_modules/`, `.venv/`, `dist/` (rebuild with `npm install` and `pip install -r ai/requirements.txt`)
- Datasets and large files: `.csv`, `.npy`, `.joblib`, `.zip`. Share them through the group's Google Drive.
  Small handoff tables in `ci/**/outputs/` are the exception and are committed.

Raga's synthetic data (`wardrobe_data_part1.zip`) goes in `ci/part1_nn/wardrobe_data/` on your own computer.
