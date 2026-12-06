import numpy as np
import pandas as pd
from calibration import walk_forward_predictions, fit_margin_to_prob, win_prob
from advanced import ADV_FEATURES
from rest_days import REST_TEAM_FEATURES, REST_CROSS_FEATURES

INJURY_FEATURES = ["PTS_OUT"]      # keep this the same as in predict.py

df = pd.read_csv("model_data.csv", parse_dates=["GAME_DATE"])
base = ["PM_L5", "PM_L10", "PM_L20", "WINPCT_SEASON", "REST", "B2B", "ELO"]
if all(f"{c}_{s}" in df.columns for c in INJURY_FEATURES for s in ("home", "away")):
    base += INJURY_FEATURES
if ADV_FEATURES and all(f"{c}_{s}" in df.columns for c in ADV_FEATURES for s in ("home", "away")):
    base += ADV_FEATURES            # advanced stats chosen in advanced.py (same as predict.py)
use_rest = bool(REST_TEAM_FEATURES or REST_CROSS_FEATURES) and \
    all(f"{c}_{s}" in df.columns for c in REST_TEAM_FEATURES for s in ("home", "away")) and \
    all(c in df.columns for c in REST_CROSS_FEATURES)          # rest features chosen in rest_days.py (same as predict.py)
if use_rest:
    base += REST_TEAM_FEATURES
features = [c + s for c in base for s in ["_home", "_away"]] + (REST_CROSS_FEATURES if use_rest else [])

oos = walk_forward_predictions(df, features)
a, b = fit_margin_to_prob(oos)
oos["P_HOME"] = win_prob(oos["PRED"], a, b)
home_won = oos["MARGIN"] > 0

# From each game's point of view: who does the model favor, and how often did that team win?
fav_prob = np.maximum(oos["P_HOME"], 1 - oos["P_HOME"])
fav_won = (oos["P_HOME"] > 0.5) == home_won
seasons = sorted(oos["SEASON_LABEL"].unique())

print(f"=== Calibration, out-of-sample: {len(oos)} games, seasons {seasons[0]} to {seasons[-1]} ===")
print(f"Margin -> win probability: P(home wins) = 1 / (1 + exp(-({a:.3f} + {b:.3f} x predicted home margin)))")
print("  e.g. predicted home margin:  " + "   ".join(f"{m:+d} -> {win_prob(m, a, b):.0%}" for m in (-10, -5, 0, 3, 5, 10, 15)))
print(f"\nHome teams actually won {home_won.mean():.1%} of games; the model's average home win chance was {oos['P_HOME'].mean():.1%}")
print(f"Accuracy picking the favorite:          {fav_won.mean():.1%}")
print(f"Model's average confidence in its pick: {fav_prob.mean():.1%}   (these two should be close)")
print(f"Average win chance the model gives its underdog: {(1 - fav_prob).mean():.1%}")
print(f"How often the model's underdog actually won:     {1 - fav_won.mean():.1%}")
brier = ((oos["P_HOME"] - home_won) ** 2).mean()
brier_base = ((home_won.mean() - home_won) ** 2).mean()
print(f"Brier score (lower is better): model {brier:.4f} vs. always using the home win rate {brier_base:.4f}")

edges = [0.5, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 1.0]
bucket = pd.cut(fav_prob, edges, include_lowest=True)
t = pd.DataFrame({"bucket": bucket, "model": fav_prob, "won": fav_won}).groupby("bucket", observed=True).agg(
    games=("won", "size"), model=("model", "mean"), actual=("won", "mean"))
print("\nWhen the model's favorite has a win chance of...")
for rng, r in t.iterrows():
    print(f"  {rng.left:.0%}-{rng.right:.0%}   games: {int(r.games):5d}   model says {r.model:.1%}   favorite actually won {r.actual:.1%}")