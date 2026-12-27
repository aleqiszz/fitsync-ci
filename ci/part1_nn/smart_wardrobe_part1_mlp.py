# %% Cell 1: Load data
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
np.random.seed(SEED)
DATA = Path("wardrobe_data")

catalog = pd.read_csv(DATA / "catalog_labels.csv")
E = np.load(DATA / "embeddings.npy")
items = pd.read_csv(DATA / "wardrobe_items.csv")
W = np.load(DATA / "wardrobe_embeddings.npy")
assert len(catalog) == len(E) and len(items) == len(W)
SYNTHETIC = catalog["source"].eq("synthetic").any()
if SYNTHETIC:
    print("WARNING: synthetic embeddings. Metrics test the pipeline, not real clothes.")

CATS = sorted(catalog["category"].unique())


def mlp(hidden, seed=SEED, **kw):
    params = dict(hidden_layer_sizes=hidden, alpha=1e-3, max_iter=200,
                  early_stopping=True, n_iter_no_change=15, random_state=seed)
    params.update(kw)
    return make_pipeline(StandardScaler(), MLPClassifier(**params))


# %% Cell 2: Model A - category & attribute tagger (5-fold)
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
y = catalog["category"].to_numpy()
oof = np.empty(len(y), dtype=object)
scores_a = {t: [] for t in ["category", "pattern", "attribute"]}

for tr, te in skf.split(E, y):
    for target in scores_a:
        labels = catalog[target].to_numpy()
        model = mlp((128,)).fit(E[tr], labels[tr])
        pred = model.predict(E[te])
        scores_a[target].append(accuracy_score(labels[te], pred))
        if target == "category":
            oof[te] = pred

taggers = {t: mlp((128,)).fit(E, catalog[t]) for t in scores_a}
# Separate run without early stopping, so the full training loss is visible
curve = mlp((128,), early_stopping=False, max_iter=60).fit(E, y)

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ConfusionMatrixDisplay.from_predictions(y, oof.astype(str), labels=CATS, ax=ax[0],
                                        xticks_rotation=45, colorbar=False)
ax[0].set_title("Model A confusion matrix (out-of-fold)")
ax[1].plot(curve[-1].loss_curve_)
ax[1].set(title="Model A training loss", xlabel="Epoch", ylabel="Log loss")
plt.tight_layout()
plt.savefig(DATA / "model_a.png", dpi=150)
plt.show()

# %% Cell 3: Model B1 - compatibility
# No human compatibility labels exist, so these are RULE-BASED PROXY labels.
# AUC shows how well the MLP learns the rules, not real fashion taste.
NEUTRALS = ["black", "white", "grey", "navy", "beige", "denim", "olive", "brown"]
COLORS = NEUTRALS + ["red", "blue", "green", "pink"]
DRESS = ["casual", "smart casual", "formal", "sport"]
SEASONS = ["all-season", "hot/dry", "rainy"]
TOPS = ["T-shirt", "Shirt", "Blouse", "Sweater"]
BOTTOMS = ["Jeans", "Trousers", "Shorts", "Skirt"]
SLOT = {**dict.fromkeys(TOPS, "top"), **dict.fromkeys(BOTTOMS, "bottom"),
        "Jacket": "outer", "Dress": "dress"}
VALID_SLOTS = [{"top", "bottom"}, {"top", "outer"}, {"bottom", "outer"}, {"dress", "outer"}]


def rule_label(a, b):
    colour = a["color"] in NEUTRALS or b["color"] in NEUTRALS or a["color"] == b["color"]
    d = {a["dress_code"], b["dress_code"]}
    dress = len(d) == 1 or d in [{"casual", "smart casual"}, {"formal", "smart casual"}]
    season = "all-season" in (a["season"], b["season"]) or a["season"] == b["season"]
    pattern = a["pattern"] == "solid" or b["pattern"] == "solid"
    return int(colour + dress + season + pattern >= 3)


def random_item(i, rng):
    return {"id": i, "kind": catalog["category"].iat[i], "pattern": catalog["pattern"].iat[i],
            "color": rng.choice(COLORS), "dress_code": rng.choice(DRESS, p=[.5, .25, .15, .1]),
            "season": rng.choice(SEASONS, p=[.6, .25, .15])}


def compat_pairs(ids, n, rng):
    pairs, labels = [], []
    while len(pairs) < n:
        i, j = rng.choice(ids, 2, replace=False)
        a, b = random_item(i, rng), random_item(j, rng)
        if {SLOT[a["kind"]], SLOT[b["kind"]]} in VALID_SLOTS:
            label = rule_label(a, b)
            if rng.random() < 0.05:            # label noise
                label = 1 - label
            pairs.append((a, b))
            labels.append(label)
    return pairs, np.array(labels)


def compat_features(pairs, va, vb, pca):
    """Order-independent features: paired embeddings + metadata."""
    za, zb = pca.transform(va), pca.transform(vb)
    meta = []
    for a, b in pairs:
        row = []
        for key, values in [("kind", CATS), ("color", COLORS), ("dress_code", DRESS),
                            ("season", SEASONS)]:
            row += [(a[key] == v) + (b[key] == v) for v in values]
        row += [a["color"] == b["color"], a["dress_code"] == b["dress_code"],
                a["season"] == b["season"],
                (a["color"] in NEUTRALS) + (b["color"] in NEUTRALS),
                (a["pattern"] == "solid") + (b["pattern"] == "solid")]
        meta.append(row)
    cos = np.sum(va * vb, axis=1, keepdims=True)
    return np.hstack([za * zb, np.abs(za - zb), cos, np.array(meta, dtype=float)])


def fit_compat(ids, seed, n=6000):
    rng = np.random.default_rng(seed)
    pairs, labels = compat_pairs(ids, n, rng)
    pca = PCA(16, random_state=SEED).fit(E[ids])
    va = E[[a["id"] for a, _ in pairs]]
    vb = E[[b["id"] for _, b in pairs]]
    model = mlp((64, 32), seed).fit(compat_features(pairs, va, vb, pca), labels)
    return model, pca


auc_b = []
plt.figure(figsize=(6, 5))
for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(E)):
    model, pca = fit_compat(tr, SEED + fold)   # test items are never seen in training
    pairs, labels = compat_pairs(te, 1500, np.random.default_rng(100 + fold))
    X = compat_features(pairs, E[[a["id"] for a, _ in pairs]],
                        E[[b["id"] for _, b in pairs]], pca)
    prob = model.predict_proba(X)[:, 1]
    auc_b.append(roc_auc_score(labels, prob))
    fpr, tpr, _ = roc_curve(labels, prob)
    plt.plot(fpr, tpr, label=f"Fold {fold + 1}: AUC {auc_b[-1]:.3f}")
plt.plot([0, 1], [0, 1], "k--")
plt.gca().set(title="Model B compatibility ROC", xlabel="False positive rate",
              ylabel="True positive rate")
plt.legend()
plt.savefig(DATA / "model_b_roc.png", dpi=150)
plt.show()

compat_model, compat_pca = fit_compat(np.arange(len(E)), SEED)

# %% Cell 4: Model B2 - visual similarity vs 0.88 cosine cut-off
# Put your own hand labels in wardrobe_data/similar_pairs.csv (id_a, id_b, similar).
# Otherwise 50 PROXY pairs are used: similar = same category AND same pattern.
group = (catalog["category"] + "|" + catalog["pattern"]).to_numpy()


def proxy_pairs(ids, n, rng):
    ids = np.asarray(ids)
    rows = []
    for k in range(n):
        while True:
            i = rng.choice(ids)
            same = ids[(group[ids] == group[i]) & (ids != i)]
            other = ids[group[ids] != group[i]]
            pool = same if k % 2 == 0 else other
            if len(pool):
                break
        rows.append((i, rng.choice(pool), int(k % 2 == 0)))
    return pd.DataFrame(rows, columns=["id_a", "id_b", "similar"])


def sim_features(p):
    a, b = E[p["id_a"]], E[p["id_b"]]
    return np.hstack([a * b, np.abs(a - b), np.sum(a * b, axis=1, keepdims=True)])


path = DATA / "similar_pairs.csv"
test_pairs = (pd.read_csv(path) if path.exists()
              else proxy_pairs(np.arange(len(E)), 50, np.random.default_rng(SEED)))
assert len(test_pairs) == 50, "Need exactly 50 labelled pairs"
train_ids = np.setdiff1d(np.arange(len(E)), test_pairs[["id_a", "id_b"]].to_numpy())

f1_mlp = []
for run in range(5):
    train = proxy_pairs(train_ids, 6000, np.random.default_rng(200 + run))
    sim_model = mlp((64,), SEED + run).fit(sim_features(train), train["similar"])
    f1_mlp.append(f1_score(test_pairs["similar"], sim_model.predict(sim_features(test_pairs))))

cosine = sim_features(test_pairs)[:, -1]
f1_cos = f1_score(test_pairs["similar"], cosine >= 0.88, zero_division=0)
print(f"Cosine range on test pairs: {cosine.min():.2f} to {cosine.max():.2f}")

# %% Cell 5: Versatility simulator
CORE_KINDS = ["T-shirt", "Shirt", "Jeans", "Trousers", "Jacket"]


def versatility(wardrobe_id, candidate, vector=None, threshold=0.5):
    """Count new outfits that include the candidate (all pairs must be compatible).
    candidate: dict with kind, color, pattern, dress_code, season."""
    mask = (items["wardrobe_id"] == wardrobe_id) & (items["status"] == "owned")
    owned = items[mask].to_dict("records")
    if len(owned) < 4:
        return {"status": "insufficient_data", "new_outfits": None}
    if vector is None or not np.isfinite(vector).all() or not np.any(vector):
        vector = E[catalog["category"] == candidate["kind"]].mean(axis=0)
        vector = vector / np.linalg.norm(vector)

    pieces = [candidate] + owned
    vecs = np.vstack([vector, W[mask.to_numpy()]])
    links = [(i, j) for i, j in itertools.combinations(range(len(pieces)), 2)
             if {SLOT[pieces[i]["kind"]], SLOT[pieces[j]["kind"]]} in VALID_SLOTS]
    if not links:
        return {"status": "ok", "new_outfits": 0}
    pairs = [(pieces[i], pieces[j]) for i, j in links]
    X = compat_features(pairs, vecs[[i for i, _ in links]], vecs[[j for _, j in links]],
                        compat_pca)
    ok = {frozenset(l) for l, p in zip(links, compat_model.predict_proba(X)[:, 1])
          if p >= threshold}

    slot = {s: [i for i, p in enumerate(pieces) if SLOT[p["kind"]] == s]
            for s in ["top", "bottom", "outer", "dress"]}
    bases = list(itertools.product(slot["top"], slot["bottom"])) + [(d,) for d in slot["dress"]]
    outfits = bases + [b + (o,) for b in bases for o in slot["outer"]]
    new = sum(0 in o and all(frozenset(p) in ok for p in itertools.combinations(o, 2))
              for o in outfits)
    return {"status": "ok", "new_outfits": new}


considering = [
    {"item_id": r["item_id"], "kind": r["kind"],
     **versatility(r["wardrobe_id"], r.to_dict(), W[i])}
    for i, r in items[items["status"] == "considering"].iterrows()
]
core = [
    {"color": c, "kind": k,
     **versatility("W1", {"kind": k, "color": c, "pattern": "solid",
                          "dress_code": "casual", "season": "all-season"})}
    for c in NEUTRALS for k in CORE_KINDS
]
considering = pd.DataFrame(considering).sort_values("new_outfits", ascending=False)
core = pd.DataFrame(core).sort_values("new_outfits", ascending=False)
considering.to_csv(DATA / "versatility_considering.csv", index=False)
core.to_csv(DATA / "versatility_core_W1.csv", index=False)
print(considering.to_string(index=False))
print(core.head(10).to_string(index=False))


# %% Cell 6: Summary (mean ± SD)
def fmt(v):
    return f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}"


summary = pd.DataFrame([
    ("A: category Top-1 accuracy (5-fold)", fmt(scores_a["category"]), ">= 0.70"),
    ("A: pattern accuracy (5-fold)", fmt(scores_a["pattern"]), "-"),
    ("A: attribute accuracy (5-fold)", fmt(scores_a["attribute"]), "-"),
    ("B: compatibility AUC (5-fold, proxy)", fmt(auc_b), ">= 0.75"),
    ("B: similarity F1, MLP (5 runs)", fmt(f1_mlp), "beat cosine"),
    ("B: similarity F1, cosine >= 0.88", f"{f1_cos:.3f} (fixed rule)", "baseline"),
], columns=["metric", "mean ± SD", "target"])
summary.to_csv(DATA / "metrics_summary.csv", index=False)
print(summary.to_string(index=False))
