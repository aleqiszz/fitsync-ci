"""FitSync AI Module 6, Part 2: fuzzy inference systems.

Two Mamdani systems, both with centroid defuzzification:

* Shopping FIS: similarity (0-1) and versatility gain (0-10 outfits) -> suitability 0-100 -> Buy / Maybe / Skip.
  Used for items the user is considering buying.
* Wear Insight FIS: wear rate (wears per 30 days) and days owned -> neglect 0-100 -> Active / Watch / Rarely worn.
  Used for items the user already owns.

For integration (Part 3), the two calls to use are:

    from fuzzy import shopping_check, neglect_check
    shopping_check(similarity=0.02, versatility_gain=9)
    # {'suitability': 91.6, 'verdict': 'Buy', 'reason': 'Little overlap with what you own; adds 9 new outfit(s).'}
    neglect_check(wear_count_90d=0, days_owned=120)
    # {'wear_rate_30d': 0.0, 'neglect': 83.3, 'label': 'Rarely worn'}

Requires: numpy, scikit-fuzzy (pip install scikit-fuzzy).
"""
import threading

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

__all__ = [
    "shopping_check", "neglect_check", "shopping_score", "neglect_score", "verdict", "neglect_label",
    "monthly_wear_rate", "shopping_reason", "BUY_AT", "MAYBE_AT", "RARELY_WORN_AT", "WATCH_AT",
]

# Verdict cut-offs on the 0-100 suitability score
BUY_AT = 70
MAYBE_AT = 40
# Labels on the 0-100 neglect score
RARELY_WORN_AT = 65
WATCH_AT = 35

# ---------------------------------------------------------------- Shopping FIS
sim_u = np.arange(0, 1.0001, 0.001)
vers_u = np.arange(0, 10.0001, 0.01)
suit_u = np.arange(0, 100.0001, 0.5)

similarity = ctrl.Antecedent(sim_u, "similarity")
versatility = ctrl.Antecedent(vers_u, "versatility")
suitability = ctrl.Consequent(suit_u, "suitability", defuzzify_method="centroid")

similarity["low"] = fuzz.trimf(sim_u, [0, 0, 0.4])
similarity["medium"] = fuzz.trimf(sim_u, [0.2, 0.5, 0.9])
similarity["high"] = fuzz.trimf(sim_u, [0.5, 1, 1])

# Stylists' "three outfit" and "five outfit" rules: below 3 new outfits is low, 5 or more is fully high.
versatility["low"] = fuzz.trimf(vers_u, [0, 0, 3])
versatility["medium"] = fuzz.trimf(vers_u, [1, 3, 6])   # fades out by 6 so the score never drops as outfits rise
versatility["high"] = fuzz.trapmf(vers_u, [3, 5, 10, 10])

suitability["very_low"] = fuzz.trimf(suit_u, [0, 0, 25])
suitability["low"] = fuzz.trimf(suit_u, [0, 25, 50])
suitability["medium"] = fuzz.trimf(suit_u, [25, 50, 75])
suitability["high"] = fuzz.trimf(suit_u, [50, 75, 100])
suitability["very_high"] = fuzz.trimf(suit_u, [75, 100, 100])

_S, _V, _O = similarity, versatility, suitability
shopping_rules = [
    ctrl.Rule(_S["low"] & _V["high"], _O["very_high"]),
    ctrl.Rule(_S["low"] & _V["medium"], _O["high"]),
    ctrl.Rule(_S["low"] & _V["low"], _O["low"]),
    ctrl.Rule(_S["medium"] & _V["high"], _O["high"]),
    ctrl.Rule(_S["medium"] & _V["medium"], _O["medium"]),
    ctrl.Rule(_S["medium"] & _V["low"], _O["low"]),
    ctrl.Rule(_S["high"] & _V["high"], _O["low"]),          # a near-duplicate stays a poor buy, however versatile
    ctrl.Rule(_S["high"] & _V["medium"], _O["low"]),
    ctrl.Rule(_S["high"] & _V["low"], _O["very_low"]),
]
_shopping_sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(shopping_rules))

# ------------------------------------------------------------- Wear Insight FIS
rate_u = np.arange(0, 8.0001, 0.01)
days_u = np.arange(0, 180.0001, 0.5)
negl_u = np.arange(0, 100.0001, 0.5)

wear_rate = ctrl.Antecedent(rate_u, "wear_rate")
days = ctrl.Antecedent(days_u, "days_owned")
neglect = ctrl.Consequent(negl_u, "neglect", defuzzify_method="centroid")

wear_rate["rare"] = fuzz.trimf(rate_u, [0, 0, 1])
wear_rate["occasional"] = fuzz.trimf(rate_u, [0, 2, 5])   # starts at 0 so neglect never rises as wear rises
wear_rate["frequent"] = fuzz.trapmf(rate_u, [3, 6, 8, 8])

days["new"] = fuzz.trapmf(days_u, [0, 0, 7, 60])
days["established"] = fuzz.trapmf(days_u, [14, 90, 180, 180])

neglect["low"] = fuzz.trimf(negl_u, [0, 0, 50])
neglect["medium"] = fuzz.trimf(negl_u, [25, 50, 75])
neglect["high"] = fuzz.trimf(negl_u, [50, 100, 100])

_R, _D, _N = wear_rate, days, neglect
wear_rules = [
    ctrl.Rule(_D["new"], _N["low"]),
    ctrl.Rule(_D["established"] & _R["rare"], _N["high"]),
    ctrl.Rule(_D["established"] & _R["occasional"], _N["medium"]),
    ctrl.Rule(_D["established"] & _R["frequent"], _N["low"]),
]
_wear_sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(wear_rules))

# The simulation objects keep state between calls, and FastAPI runs sync endpoints in a thread pool.
_lock = threading.Lock()


# ------------------------------------------------------------------ functions
def shopping_score(sim_value, vers_value):
    """Suitability 0-100 for a candidate item. Inputs are clipped to their universes."""
    with _lock:
        _shopping_sim.input["similarity"] = float(np.clip(sim_value, 0, 1))
        _shopping_sim.input["versatility"] = float(np.clip(vers_value, 0, 10))
        _shopping_sim.compute()
        return float(_shopping_sim.output["suitability"])


def verdict(score):
    if score >= BUY_AT:
        return "Buy"
    if score >= MAYBE_AT:
        return "Maybe"
    return "Skip"


def _strongest(var, value):
    degrees = {t: fuzz.interp_membership(var.universe, mf.mf, value) for t, mf in var.terms.items()}
    return max(degrees, key=degrees.get)


def shopping_reason(sim_value, vers_value):
    overlap = {"low": "Little overlap with what you own",
               "medium": "Some overlap with an item you own",
               "high": "Very close to an item you already own"}[_strongest(similarity, float(np.clip(sim_value, 0, 1)))]
    return f"{overlap}; adds {int(vers_value)} new outfit(s)."


def shopping_check(similarity, versatility_gain):
    """One call for /shopping-check: score, verdict and a plain-language reason."""
    score = shopping_score(similarity, versatility_gain)
    return {"suitability": round(score, 1), "verdict": verdict(score),
            "reason": shopping_reason(similarity, versatility_gain)}


def monthly_wear_rate(wear_count_90d, days_owned):
    """Wears per 30 days, measured over days owned kept between 30 and 90, clipped to 8."""
    window = min(max(days_owned, 30), 90)
    return min(wear_count_90d / window * 30, 8)


def neglect_score(rate_value, days_value):
    """Neglect 0-100 from a wear rate (per 30 days) and days owned."""
    with _lock:
        _wear_sim.input["wear_rate"] = float(np.clip(rate_value, 0, 8))
        _wear_sim.input["days_owned"] = float(np.clip(days_value, 0, 180))
        _wear_sim.compute()
        return float(_wear_sim.output["neglect"])


def neglect_label(score):
    if score >= RARELY_WORN_AT:
        return "Rarely worn"
    if score >= WATCH_AT:
        return "Watch"
    return "Active"


def neglect_check(wear_count_90d, days_owned):
    """One call for Wear Insights: wear rate, neglect score and label."""
    rate = monthly_wear_rate(wear_count_90d, days_owned)
    score = neglect_score(rate, days_owned)
    return {"wear_rate_30d": round(rate, 3), "neglect": round(score, 1), "label": neglect_label(score)}


if __name__ == "__main__":
    print(shopping_check(similarity=0.02, versatility_gain=9))
    print(shopping_check(similarity=0.95, versatility_gain=1))
    print(neglect_check(wear_count_90d=0, days_owned=120))
    print(neglect_check(wear_count_90d=0, days_owned=4))
