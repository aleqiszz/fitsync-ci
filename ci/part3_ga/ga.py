"""FitSync AI Module 6, Part 3: Genetic Algorithm for Smart Shopping.

Selects the best subset of "considering" wardrobe items under a user budget
and pick limit using a binary-encoded Genetic Algorithm (GA).

Chromosome representation:
    X = [x_1, x_2, ..., x_N], where x_i in {0, 1} (1 = buy, 0 = skip).

Fitness function:
    Fitness(X) = w_coverage   * Coverage(X)
               + w_gap        * GapClosure(X)
               + w_fuzzy      * FuzzyScore(X)
               - w_redundancy * Redundancy(X)
               - w_cost       * Cost(X)
               - P_budget(X)
               - P_picks(X)

Where:
    - Coverage(X)   : sum of normalized versatility_gain (versatility_gain / 10.0)
    - GapClosure(X) : sum of gap_closure scores in [0, 1]
    - FuzzyScore(X) : sum of normalized Part 2 fuzzy suitability (suitability / 100.0)
    - Redundancy(X) : sum of owned similarity_score + sum of pairwise cosine
                      similarity between every pair of selected candidates
    - Cost(X)       : total_price / budget (fraction of budget spent)
    - P_budget(X)   : steep penalty if total_price > budget (0 otherwise)
    - P_picks(X)    : steep penalty if sum(X) > max_picks (0 otherwise)

Safe fallback:
    If budget <= 0, the candidate pool is empty, or every non-empty bundle
    exceeds the budget, the solver returns the all-zero chromosome with
    fitness 0.0 so zero final solutions ever exceed budget.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Relative paths (never hardcode absolute paths)
# ---------------------------------------------------------------------------
PART3_DIR = Path(__file__).resolve().parent
CI_DIR = PART3_DIR.parent
PART1_DATA_DIR = CI_DIR / "part1_nn" / "wardrobe_data"
PART2_DIR = CI_DIR / "part2_fuzzy"
FUZZY_SCORES_PATH = PART2_DIR / "outputs" / "fuzzy_scores.csv"
FUZZY_MODULE_PATH = PART2_DIR / "fuzzy.py"

# Documented fallback defaults used when Part 1 wardrobe_data/ is not yet present
FALLBACK_PRICE_RM = 60.0
FALLBACK_GAP_CLOSURE = 0.0

# ---------------------------------------------------------------------------
# Default fitness weights and penalty strengths
# ---------------------------------------------------------------------------
DEFAULT_WEIGHTS: dict[str, float] = {
    "w_coverage": 0.30,
    "w_gap": 0.15,
    "w_fuzzy": 0.35,
    "w_redundancy": 0.20,
    "w_cost": 0.25,
    "penalty_budget": 100.0,
    "penalty_picks": 50.0,
}


# ---------------------------------------------------------------------------
# Part 2 fuzzy helper (safe lazy import)
# ---------------------------------------------------------------------------
def _load_part2_shopping_score():
    """Safely import `shopping_score` from ci/part2_fuzzy/fuzzy.py if available."""
    if not FUZZY_MODULE_PATH.exists():
        return None
    try:
        spec = importlib.util.spec_from_file_location("part2_fuzzy_module", FUZZY_MODULE_PATH)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return getattr(module, "shopping_score", None)
    except Exception as exc:  # pragma: no cover - optional dependency fallback
        print(f"[Part 3 GA] Warning: could not import shopping_score from fuzzy.py ({exc}).")
        return None


# ---------------------------------------------------------------------------
# Data loading & array preparation
# ---------------------------------------------------------------------------
def _cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Compute an N x N pairwise cosine similarity matrix with 0s on the diagonal."""
    n = len(embeddings)
    if n == 0:
        return np.zeros((0, 0), dtype=float)
    vecs = np.asarray(embeddings, dtype=float)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    # Guard against zero-norm vectors
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    unit = vecs / safe_norms
    sim = unit @ unit.T
    sim = np.clip(sim, -1.0, 1.0)
    np.fill_diagonal(sim, 0.0)
    return sim


def load_candidate_pool(
    wardrobe_id: str | None = None,
    fuzzy_scores_path: Path | None = None,
    part1_data_dir: Path | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Load the candidate pool and candidate-to-candidate similarity matrix.

    Starts from `ci/part2_fuzzy/outputs/fuzzy_scores.csv` (which provides
    `similarity_score`, `versatility_gain`, `suitability`, `verdict`, `reason`).
    - If any row has a missing `suitability` value, computes it via
      `shopping_score` from `ci/part2_fuzzy/fuzzy.py`.
    - Reads Part 1 handoff files from `ci/part1_nn/wardrobe_data/` when present:
        * Prices & metadata: `considering_items.csv` (fallback: `wardrobe_items.csv`
          filtered to `status == 'considering'`).
        * Gap closure: `handoff/part3/gap_closure.csv` (joined on `item_id`).
        * Pairwise similarity matrix: `handoff/part3/similarity_matrix.csv`
          (`index_col=0`, sliced to candidate `item_id`s).
        * Coverage baseline (context): `handoff/part3/coverage.csv` (joined on `wardrobe_id`).
        * Metadata check: `handoff/metadata.json` (prints whether `synthetic_embeddings` is true).
      When these Part 1 handoff files load, sets:
        `data_source = "part1_synthetic_handoff"` and `gap_source = "part1_handoff_gap_closure"`.
    - If Part 1 files are missing, prints a clear warning, uses documented
      fallback defaults (`price = 60.0` RM, `gap_closure = 0.0`, zero pairwise
      similarity matrix), and records `data_source = "fallback_fuzzy_scores_only"`
      and `gap_source = "fallback_default_zero"`.

    Args:
        wardrobe_id: Optional wardrobe filter (e.g., "W1"). If None, returns all.
        fuzzy_scores_path: Optional override path for fuzzy_scores.csv.
        part1_data_dir: Optional override path for Part 1 wardrobe_data/.

    Returns:
        Tuple of (df, pairwise_sim) where `df` is a DataFrame of candidates and
        `pairwise_sim` is an (N, N) numpy float array of pairwise similarities.
    """
    scores_path = Path(fuzzy_scores_path) if fuzzy_scores_path else FUZZY_SCORES_PATH
    data_dir = Path(part1_data_dir) if part1_data_dir else PART1_DATA_DIR

    if not scores_path.exists():
        raise FileNotFoundError(
            f"Base fuzzy scores file not found at {scores_path}. "
            "Make sure ci/part2_fuzzy/outputs/fuzzy_scores.csv exists."
        )

    df = pd.read_csv(scores_path).copy()

    # Fill any missing suitability scores using Part 2's shopping_score()
    if "suitability" not in df.columns or df["suitability"].isna().any():
        shopping_score_fn = _load_part2_shopping_score()
        if shopping_score_fn is not None:
            if "suitability" not in df.columns:
                df["suitability"] = np.nan
            missing_mask = df["suitability"].isna()
            df.loc[missing_mask, "suitability"] = [
                shopping_score_fn(s, v)
                for s, v in zip(
                    df.loc[missing_mask, "similarity_score"],
                    df.loc[missing_mask, "versatility_gain"],
                )
            ]
        else:
            df["suitability"] = df.get("suitability", pd.Series(50.0, index=df.index)).fillna(50.0)

    # Check Part 1 metadata.json and report synthetic_embeddings flag
    metadata_path = data_dir / "handoff" / "metadata.json"
    if metadata_path.exists():
        meta = json.loads(metadata_path.read_text())
        synth_flag = bool(meta.get("synthetic_embeddings", False))
        print(f"[Part 3 GA] Part 1 metadata.json: synthetic_embeddings = {synth_flag}")

    # 1. Prices & item metadata: prefer considering_items.csv, fallback to wardrobe_items.csv
    considering_csv = data_dir / "considering_items.csv"
    wardrobe_items_csv = data_dir / "wardrobe_items.csv"
    items_df: pd.DataFrame | None = None
    if considering_csv.exists():
        items_df = pd.read_csv(considering_csv)
    elif wardrobe_items_csv.exists():
        all_items = pd.read_csv(wardrobe_items_csv)
        items_df = all_items[all_items["status"] == "considering"].copy()

    loaded_part1_prices = False
    if items_df is not None:
        fuzzy_ids = set(df["item_id"].astype(str))
        part1_ids = set(items_df["item_id"].astype(str))
        missing_in_part1 = fuzzy_ids - part1_ids
        if missing_in_part1:
            print(f"[Part 3 GA] WARNING: item_ids in fuzzy_scores.csv missing from Part 1 items: {sorted(missing_in_part1)}")
        else:
            print(f"[Part 3 GA] Verified all {len(fuzzy_ids)} fuzzy_scores item_ids match Part 1 considering items.")

        meta_cols = [
            c for c in ["price", "kind", "color", "pattern", "dress_code", "season", "brand"]
            if c in items_df.columns and c not in df.columns
        ]
        df = df.merge(items_df[["item_id"] + meta_cols], on="item_id", how="left")
        if "price" in df.columns and not df["price"].isna().all():
            loaded_part1_prices = True
        df["price"] = df.get("price", pd.Series(FALLBACK_PRICE_RM, index=df.index)).fillna(FALLBACK_PRICE_RM)
    else:
        print(
            "[Part 3 GA] WARNING: Part 1 considering_items.csv / wardrobe_items.csv not found at "
            f"{data_dir}. Using fallback price={FALLBACK_PRICE_RM:.1f} RM."
        )
        df["price"] = FALLBACK_PRICE_RM

    # 2. Gap closure from handoff/part3/gap_closure.csv
    gap_csv = data_dir / "handoff" / "part3" / "gap_closure.csv"
    loaded_part1_gap = False
    if gap_csv.exists():
        gap_df = pd.read_csv(gap_csv)
        gap_merge_cols = [
            c for c in ["coverage_before", "coverage_after", "gap_closure"]
            if c in gap_df.columns and c not in df.columns
        ]
        df = df.merge(gap_df[["item_id"] + gap_merge_cols], on="item_id", how="left")
        if "gap_closure" in df.columns and not df["gap_closure"].isna().all():
            loaded_part1_gap = True
        df["gap_closure"] = df.get("gap_closure", pd.Series(FALLBACK_GAP_CLOSURE, index=df.index)).fillna(
            FALLBACK_GAP_CLOSURE
        )
    else:
        print(
            f"[Part 3 GA] WARNING: {gap_csv} not found. "
            f"Using fallback gap_closure={FALLBACK_GAP_CLOSURE:.1f}."
        )
        df["gap_closure"] = FALLBACK_GAP_CLOSURE

    # 3. Coverage baseline (context/reference) from handoff/part3/coverage.csv
    cov_csv = data_dir / "handoff" / "part3" / "coverage.csv"
    if cov_csv.exists():
        cov_df = pd.read_csv(cov_csv).rename(columns={"coverage": "wardrobe_coverage"})
        cov_cols = [c for c in ["n_owned", "wardrobe_coverage", "enough_data"] if c in cov_df.columns]
        if cov_cols:
            df = df.merge(cov_df[["wardrobe_id"] + cov_cols], on="wardrobe_id", how="left")

    # Apply optional wardrobe filter before slicing the pairwise matrix
    if wardrobe_id is not None:
        df = df[df["wardrobe_id"] == wardrobe_id].reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    # 4. Candidate-to-candidate pairwise similarity matrix from handoff/part3/similarity_matrix.csv
    sim_csv = data_dir / "handoff" / "part3" / "similarity_matrix.csv"
    loaded_part1_sim = False
    if sim_csv.exists():
        sim_full = pd.read_csv(sim_csv, index_col=0)
        cand_ids = df["item_id"].astype(str).tolist()
        missing_sim = [cid for cid in cand_ids if cid not in sim_full.index or cid not in sim_full.columns]
        if missing_sim:
            print(f"[Part 3 GA] WARNING: item_ids missing from similarity_matrix.csv: {missing_sim}")
            pairwise_sim = np.zeros((len(df), len(df)), dtype=float)
        else:
            pairwise_sim = sim_full.loc[cand_ids, cand_ids].to_numpy(dtype=float)
            np.fill_diagonal(pairwise_sim, 0.0)
            loaded_part1_sim = True
    else:
        print(
            f"[Part 3 GA] WARNING: {sim_csv} not found. "
            "Using zero pairwise similarity matrix."
        )
        pairwise_sim = np.zeros((len(df), len(df)), dtype=float)

    # 5. Record clear provenance flags so mock vs. Part 1 handoff data is never confused
    df["data_source"] = (
        "part1_synthetic_handoff"
        if (loaded_part1_prices and loaded_part1_sim)
        else "fallback_fuzzy_scores_only"
    )
    df["gap_source"] = (
        "part1_handoff_gap_closure"
        if loaded_part1_gap
        else "fallback_default_zero"
    )

    return df, pairwise_sim


def prepare_arrays(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Convert a candidate DataFrame into fast NumPy arrays for fitness evaluation.

    Expected columns (missing optional columns receive safe defaults):
        - versatility_gain : number of new outfits (0..10+)
        - gap_closure      : gap closure score in [0, 1] (default 0.0)
        - suitability      : Part 2 fuzzy suitability in [0, 100] (default 50.0)
        - similarity_score : similarity to owned items in [0, 1] (default 0.0)
        - price            : item price in RM (default 60.0)
        - item_id          : optional string identifier
    """
    n = len(df)
    if n == 0:
        return {
            "item_id": np.array([], dtype=object),
            "versatility_gain": np.array([], dtype=float),
            "gap_closure": np.array([], dtype=float),
            "suitability": np.array([], dtype=float),
            "similarity_score": np.array([], dtype=float),
            "price": np.array([], dtype=float),
        }

    return {
        "item_id": (
            df["item_id"].astype(str).to_numpy()
            if "item_id" in df.columns
            else np.array([f"ITEM-{i+1:02d}" for i in range(n)], dtype=object)
        ),
        "versatility_gain": (
            df["versatility_gain"].astype(float).to_numpy()
            if "versatility_gain" in df.columns
            else np.zeros(n, dtype=float)
        ),
        "gap_closure": (
            df["gap_closure"].astype(float).to_numpy()
            if "gap_closure" in df.columns
            else np.full(n, FALLBACK_GAP_CLOSURE, dtype=float)
        ),
        "suitability": (
            df["suitability"].astype(float).to_numpy()
            if "suitability" in df.columns
            else np.full(n, 50.0, dtype=float)
        ),
        "similarity_score": (
            df["similarity_score"].astype(float).to_numpy()
            if "similarity_score" in df.columns
            else np.zeros(n, dtype=float)
        ),
        "price": (
            df["price"].astype(float).to_numpy()
            if "price" in df.columns
            else np.full(n, FALLBACK_PRICE_RM, dtype=float)
        ),
    }


def _ensure_arrays(df_or_arrays: pd.DataFrame | dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Allow functions to accept either a DataFrame or precomputed arrays."""
    if isinstance(df_or_arrays, pd.DataFrame):
        return prepare_arrays(df_or_arrays)
    return df_or_arrays


# ---------------------------------------------------------------------------
# Fitness evaluation and term breakdown
# ---------------------------------------------------------------------------
def fitness_breakdown(
    chromosome: np.ndarray | list[int],
    arrays: dict[str, np.ndarray],
    budget: float,
    max_picks: int | None = None,
    pairwise_sim: np.ndarray | None = None,
    weights: dict[str, float] | None = None,
) -> dict[str, float | int | bool]:
    """Compute every individual term of the GA fitness function for a chromosome.

    Returns a dictionary containing raw terms, weighted contributions,
    penalties, feasibility flags, and the final `fitness` score.
    """
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    x = np.asarray(chromosome, dtype=int)
    n = len(arrays["price"])

    if n == 0 or len(x) == 0:
        return {
            "num_picks": 0,
            "total_cost": 0.0,
            "budget": float(budget),
            "within_budget": True,
            "within_picks": True,
            "coverage": 0.0,
            "gap_closure": 0.0,
            "fuzzy_score": 0.0,
            "owned_redundancy": 0.0,
            "pairwise_redundancy": 0.0,
            "redundancy": 0.0,
            "cost_norm": 0.0,
            "penalty_budget": 0.0,
            "penalty_picks": 0.0,
            "fitness": 0.0,
        }

    selected_idx = np.flatnonzero(x)
    num_picks = int(len(selected_idx))

    if num_picks == 0:
        return {
            "num_picks": 0,
            "total_cost": 0.0,
            "budget": float(budget),
            "within_budget": True,
            "within_picks": True,
            "coverage": 0.0,
            "gap_closure": 0.0,
            "fuzzy_score": 0.0,
            "owned_redundancy": 0.0,
            "pairwise_redundancy": 0.0,
            "redundancy": 0.0,
            "cost_norm": 0.0,
            "penalty_budget": 0.0,
            "penalty_picks": 0.0,
            "fitness": 0.0,
        }

    # Positive value terms (each normalized per item before summing)
    coverage = float(np.clip(arrays["versatility_gain"][selected_idx] / 10.0, 0.0, 1.0).sum())
    gap_closure = float(np.clip(arrays["gap_closure"][selected_idx], 0.0, 1.0).sum())
    fuzzy_score = float(np.clip(arrays["suitability"][selected_idx] / 100.0, 0.0, 1.0).sum())

    # Redundancy = overlap with owned wardrobe + overlap between selected candidates
    owned_redundancy = float(np.clip(arrays["similarity_score"][selected_idx], 0.0, 1.0).sum())
    pairwise_redundancy = 0.0
    if pairwise_sim is not None and num_picks > 1:
        sub = pairwise_sim[np.ix_(selected_idx, selected_idx)]
        # Sum upper triangle only so each selected pair (i, j) is counted once
        upper = np.triu(np.maximum(sub, 0.0), k=1)
        pairwise_redundancy = float(upper.sum())
    redundancy = owned_redundancy + pairwise_redundancy

    # Cost and hard-constraint penalties
    total_cost = float(arrays["price"][selected_idx].sum())
    if budget <= 0:
        within_budget = False
        cost_norm = 1.0
        p_budget = w["penalty_budget"] * (1.0 + total_cost)
    else:
        within_budget = total_cost <= budget + 1e-9
        cost_norm = total_cost / float(budget)
        if within_budget:
            p_budget = 0.0
        else:
            overflow_ratio = (total_cost - float(budget)) / float(budget)
            p_budget = w["penalty_budget"] * (1.0 + overflow_ratio)

    if max_picks is not None and num_picks > max_picks:
        within_picks = False
        p_picks = w["penalty_picks"] * float(num_picks - max_picks)
    else:
        within_picks = True
        p_picks = 0.0

    fitness = (
        w["w_coverage"] * coverage
        + w["w_gap"] * gap_closure
        + w["w_fuzzy"] * fuzzy_score
        - w["w_redundancy"] * redundancy
        - w["w_cost"] * cost_norm
        - p_budget
        - p_picks
    )

    return {
        "num_picks": num_picks,
        "total_cost": round(total_cost, 4),
        "budget": float(budget),
        "within_budget": bool(within_budget),
        "within_picks": bool(within_picks),
        "coverage": round(coverage, 6),
        "gap_closure": round(gap_closure, 6),
        "fuzzy_score": round(fuzzy_score, 6),
        "owned_redundancy": round(owned_redundancy, 6),
        "pairwise_redundancy": round(pairwise_redundancy, 6),
        "redundancy": round(redundancy, 6),
        "cost_norm": round(cost_norm, 6),
        "penalty_budget": round(p_budget, 6),
        "penalty_picks": round(p_picks, 6),
        "fitness": float(fitness),
    }


def evaluate_fitness(
    chromosome: np.ndarray | list[int],
    arrays: dict[str, np.ndarray],
    budget: float,
    max_picks: int | None = None,
    pairwise_sim: np.ndarray | None = None,
    weights: dict[str, float] | None = None,
) -> float:
    """Return the scalar fitness score for a binary chromosome."""
    return float(
        fitness_breakdown(
            chromosome=chromosome,
            arrays=arrays,
            budget=budget,
            max_picks=max_picks,
            pairwise_sim=pairwise_sim,
            weights=weights,
        )["fitness"]
    )


# ---------------------------------------------------------------------------
# Genetic Algorithm operators
# ---------------------------------------------------------------------------
def _init_population(
    n_items: int,
    pop_size: int,
    max_picks: int | None,
) -> list[np.ndarray]:
    """Create an initial binary population biased toward valid pick counts."""
    population: list[np.ndarray] = []
    # Always seed the all-zero chromosome so feasible fallback is present
    population.append(np.zeros(n_items, dtype=int))

    limit = n_items if max_picks is None else min(n_items, max_picks)
    for _ in range(pop_size - 1):
        chrom = np.zeros(n_items, dtype=int)
        if limit > 0:
            k = random.randint(1, limit)
            chosen = random.sample(range(n_items), k)
            chrom[chosen] = 1
        population.append(chrom)
    return population


def _tournament_select(
    population: list[np.ndarray],
    fitnesses: list[float],
    tournament_size: int,
) -> np.ndarray:
    """Select one parent via k-way tournament selection."""
    k = min(tournament_size, len(population))
    contenders = random.sample(range(len(population)), k)
    best_idx = max(contenders, key=lambda idx: fitnesses[idx])
    return population[best_idx].copy()


def _one_point_crossover(
    parent1: np.ndarray,
    parent2: np.ndarray,
    crossover_rate: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Perform one-point crossover on two binary chromosomes."""
    n = len(parent1)
    if n < 2 or random.random() >= crossover_rate:
        return parent1.copy(), parent2.copy()
    cut = random.randint(1, n - 1)
    child1 = np.concatenate([parent1[:cut], parent2[cut:]])
    child2 = np.concatenate([parent2[:cut], parent1[cut:]])
    return child1, child2


def _bit_flip_mutation(chromosome: np.ndarray, mutation_rate: float) -> np.ndarray:
    """Flip each bit independently with probability `mutation_rate`."""
    mutated = chromosome.copy()
    for i in range(len(mutated)):
        if random.random() < mutation_rate:
            mutated[i] = 1 - mutated[i]
    return mutated


# ---------------------------------------------------------------------------
# Solvers: Genetic Algorithm & Exhaustive Search
# ---------------------------------------------------------------------------
def run_ga(
    df_or_arrays: pd.DataFrame | dict[str, np.ndarray],
    budget: float,
    max_picks: int | None = 3,
    pairwise_sim: np.ndarray | None = None,
    weights: dict[str, float] | None = None,
    pop_size: int = 60,
    generations: int = 80,
    crossover_rate: float = 0.8,
    mutation_rate: float = 0.1,
    tournament_size: int = 3,
    elitism: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the binary Genetic Algorithm to select an optimal shopping bundle.

    Uses fixed seeds (`random.seed` and `np.random.seed`), tournament selection,
    one-point crossover, bit-flip mutation, and elitism.

    Returns a dictionary with:
        - chromosome       : list[int] of length N
        - selected_indices : list[int]
        - selected_items   : list[str]
        - fitness          : float
        - breakdown        : dict from fitness_breakdown()
        - history_best     : list[float] (best fitness per generation)
        - history_mean     : list[float] (mean fitness per generation)
        - runtime_ms       : float
        - seed             : int
    """
    t0 = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)

    arrays = _ensure_arrays(df_or_arrays)
    n_items = len(arrays["price"])

    # Safe fallback: empty pool, non-positive budget, or cheapest item exceeds budget
    if n_items == 0 or budget <= 0 or float(np.min(arrays["price"])) > float(budget):
        zero_chrom = np.zeros(n_items, dtype=int)
        bd = fitness_breakdown(zero_chrom, arrays, budget, max_picks, pairwise_sim, weights)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "chromosome": zero_chrom.tolist(),
            "selected_indices": [],
            "selected_items": [],
            "fitness": 0.0,
            "breakdown": bd,
            "history_best": [0.0] * generations,
            "history_mean": [0.0] * generations,
            "runtime_ms": elapsed_ms,
            "seed": seed,
        }

    population = _init_population(n_items, pop_size, max_picks)
    history_best: list[float] = []
    history_mean: list[float] = []

    best_chrom = np.zeros(n_items, dtype=int)
    best_fit = 0.0

    for _gen in range(generations):
        fitnesses = [
            evaluate_fitness(chrom, arrays, budget, max_picks, pairwise_sim, weights)
            for chrom in population
        ]

        # Track generation statistics (clip extreme negative penalties for readable mean plots)
        ranked_indices = sorted(range(len(population)), key=lambda i: fitnesses[i], reverse=True)
        gen_best_idx = ranked_indices[0]
        gen_best_fit = fitnesses[gen_best_idx]

        if gen_best_fit > best_fit:
            best_fit = gen_best_fit
            best_chrom = population[gen_best_idx].copy()

        history_best.append(float(best_fit))
        feasible_fits = [f for f in fitnesses if f >= 0.0]
        history_mean.append(float(np.mean(feasible_fits)) if feasible_fits else float(np.mean(fitnesses)))

        # Elitism: carry top chromosomes unchanged into the next generation
        elite_count = min(max(elitism, 0), pop_size)
        next_pop = [population[i].copy() for i in ranked_indices[:elite_count]]

        # Fill the rest of the population via tournament selection, crossover, mutation
        while len(next_pop) < pop_size:
            p1 = _tournament_select(population, fitnesses, tournament_size)
            p2 = _tournament_select(population, fitnesses, tournament_size)
            c1, c2 = _one_point_crossover(p1, p2, crossover_rate)
            c1 = _bit_flip_mutation(c1, mutation_rate)
            c2 = _bit_flip_mutation(c2, mutation_rate)
            next_pop.append(c1)
            if len(next_pop) < pop_size:
                next_pop.append(c2)

        population = next_pop

    # Final safety check: guarantee zero final solutions exceed budget or max_picks
    bd = fitness_breakdown(best_chrom, arrays, budget, max_picks, pairwise_sim, weights)
    if not bd["within_budget"] or not bd["within_picks"] or bd["fitness"] < 0.0:
        best_chrom = np.zeros(n_items, dtype=int)
        bd = fitness_breakdown(best_chrom, arrays, budget, max_picks, pairwise_sim, weights)

    selected_idx = np.flatnonzero(best_chrom).tolist()
    selected_items = arrays["item_id"][selected_idx].tolist()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "chromosome": best_chrom.tolist(),
        "selected_indices": selected_idx,
        "selected_items": selected_items,
        "fitness": float(bd["fitness"]),
        "breakdown": bd,
        "history_best": history_best,
        "history_mean": history_mean,
        "runtime_ms": elapsed_ms,
        "seed": seed,
    }


def exhaustive_search(
    df_or_arrays: pd.DataFrame | dict[str, np.ndarray],
    budget: float,
    max_picks: int | None = 3,
    pairwise_sim: np.ndarray | None = None,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate all candidate combinations up to `max_picks` to find the exact optimum.

    Used on small pools (e.g., 15 candidates, up to 3 picks = 575 combinations)
    to validate GA solution quality.
    """
    t0 = time.perf_counter()
    arrays = _ensure_arrays(df_or_arrays)
    n_items = len(arrays["price"])

    best_chrom = np.zeros(n_items, dtype=int)
    best_bd = fitness_breakdown(best_chrom, arrays, budget, max_picks, pairwise_sim, weights)
    best_fit = float(best_bd["fitness"])  # 0.0 for all-zero fallback
    combinations_checked = 0

    if n_items > 0 and budget > 0:
        upper_k = n_items if max_picks is None else min(n_items, max_picks)
        for k in range(1, upper_k + 1):
            for combo in itertools.combinations(range(n_items), k):
                combinations_checked += 1
                chrom = np.zeros(n_items, dtype=int)
                chrom[list(combo)] = 1
                bd = fitness_breakdown(chrom, arrays, budget, max_picks, pairwise_sim, weights)
                if bd["within_budget"] and bd["within_picks"] and bd["fitness"] > best_fit:
                    best_fit = float(bd["fitness"])
                    best_chrom = chrom
                    best_bd = bd

    selected_idx = np.flatnonzero(best_chrom).tolist()
    selected_items = arrays["item_id"][selected_idx].tolist()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "chromosome": best_chrom.tolist(),
        "selected_indices": selected_idx,
        "selected_items": selected_items,
        "fitness": float(best_fit),
        "breakdown": best_bd,
        "combinations_evaluated": combinations_checked,
        "runtime_ms": elapsed_ms,
    }


if __name__ == "__main__":
    pool_df, pair_sim = load_candidate_pool()
    print(f"Loaded {len(pool_df)} candidates (source={pool_df['data_source'].iloc[0]}).")
    for wid, group in pool_df.groupby("wardrobe_id"):
        idx = group.index.to_numpy()
        sub_sim = pair_sim[np.ix_(idx, idx)]
        res = run_ga(group.reset_index(drop=True), budget=150.0, max_picks=2, pairwise_sim=sub_sim, seed=42)
        print(
            f"  {wid}: picks={res['selected_items']} | "
            f"cost=RM{res['breakdown']['total_cost']:.2f} | "
            f"fitness={res['fitness']:.4f} | {res['runtime_ms']:.1f} ms"
        )
