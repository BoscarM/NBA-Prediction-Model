import pandas as pd
from sklearn.linear_model import LinearRegression
from elo import HOME_ADV
from advanced import ADV_SETS, ADV_COLUMNS
from calibration import walk_forward_predictions, fit_margin_to_prob, win_prob

df = pd.read_csv("model_data.csv", parse_dates=["GAME_DATE"])

old_base = ["PM_L5", "PM_L10", "PM_L20", "WINPCT_SEASON", "REST", "B2B"]


def cols(base):
    return [c + s for c in base for s in ["_home", "_away"]]


has_injuries = "PTS_OUT_home" in df.columns
has_adv = all(f"{c}_home" in df.columns for c in ADV_COLUMNS)
current_base = old_base + ["ELO"] + (["PTS_OUT"] if has_injuries else [])
CURRENT = "Current (+ points out)" if has_injuries else "Previous + Elo"

feature_sets = {"Previous + Elo": cols(old_base + ["ELO"])}
if has_injuries:
    feature_sets[CURRENT] = cols(current_base)
if has_adv:
    for name, adv in ADV_SETS.items():
        feature_sets[name] = cols(current_base + adv)
else:
    print("Advanced stats not found in model_data.csv. Run build_features.py first.\n")

# Honest out-of-sample predictions for every feature set: each season is predicted by a model trained only on EARLIER seasons.
# P_HOME turns each predicted margin into a home-win probability (the same conversion predict.py uses).
results = {}
for name, feats in feature_sets.items():
    oos = walk_forward_predictions(df, feats)
    a, b = fit_margin_to_prob(oos)
    oos["P_HOME"] = win_prob(oos["PRED"], a, b)
    oos["ERR"] = (oos["MARGIN"] - oos["PRED"]).abs()
    oos["HIT"] = (oos["PRED"] > 0) == (oos["MARGIN"] > 0)
    oos["BRIER"] = (oos["P_HOME"] - (oos["MARGIN"] > 0)) ** 2
    results[name] = oos

# Test on every season from 2023-24 onward
test_seasons = [s for s in sorted(df["SEASON_LABEL"].unique()) if s >= "2023-24"]
for season in test_seasons:
    test = df[df["SEASON_LABEL"] == season]
    home_won = test["MARGIN"] > 0
    print(f"\n=== Test season {season}: {int((df['SEASON_LABEL'] < season).sum())} train games, {len(test)} test games ===")
    print(f"Baseline MAE (always 0):          {test['MARGIN'].abs().mean():.2f}")
    print(f"Baseline: higher Elo (+home adv): {(((test['ELO_home'] + HOME_ADV) > test['ELO_away']) == home_won).mean():.1%}")
    for name, oos in results.items():
        o = oos[oos["SEASON_LABEL"] == season]
        print(f"{name:26s} MAE: {o['ERR'].mean():.2f}   Winner accuracy: {o['HIT'].mean():.1%}   Brier: {o['BRIER'].mean():.4f}")

# Summary over FULL seasons only (a partial current season is too small to judge)
full = [s for s in test_seasons if (df["SEASON_LABEL"] == s).sum() >= 800]
if full and has_adv:
    print(f"\n=== Summary over full seasons: {', '.join(full)} ===")
    print("(MAE = average points missed, lower is better. Brier = probability quality, lower is better.)")
    base_mae = {s: results[CURRENT][results[CURRENT]['SEASON_LABEL'] == s]["ERR"].mean() for s in full}
    summary = {}
    for name, oos in results.items():
        per = {s: oos[oos["SEASON_LABEL"] == s] for s in full}
        mae = {s: per[s]["ERR"].mean() for s in full}
        summary[name] = dict(mae=sum(mae.values()) / len(full), brier=sum(per[s]["BRIER"].mean() for s in full) / len(full),
                             better=sum(mae[s] < base_mae[s] - 1e-9 for s in full))
        tag = f"{summary[name]['better']} of {len(full)} seasons better than current" if name in ADV_SETS else ""
        print(f"  {name:26s} avg MAE {summary[name]['mae']:.3f}   avg Brier {summary[name]['brier']:.4f}   {tag}")
    best = min(ADV_SETS, key=lambda n: summary[n]["mae"])
    if summary[best]["better"] == len(full) and summary[best]["mae"] < summary[CURRENT]["mae"]:
        print(f"\nRECOMMENDATION: '{best}' beat the current model in every full season.")
        print(f"In advanced.py set:  ADV_FEATURES = {ADV_SETS[best]}")
    else:
        print(f"\nRECOMMENDATION: no advanced set beat the current model in EVERY full season (closest: '{best}').")
        print("In advanced.py set:  ADV_FEATURES = []   (keeps predictions exactly as they are today)")

if has_injuries:
    # Sanity check: what did the model learn about injuries, using all the data?
    feats = feature_sets[CURRENT]
    full_fit = LinearRegression().fit(df[feats], df["MARGIN"])
    print("\nWhat the model learned (change in predicted home margin per 1 point of missing scoring):")
    for name, coef in zip(feats, full_fit.coef_):
        if "OUT" in name:
            print(f"  {name:14s} {coef:+.3f}")
    print("Expected: PTS_OUT_home negative (home team missing scorers hurts the home margin), PTS_OUT_away positive.")