import pandas as pd
from sklearn.linear_model import LinearRegression
from elo import HOME_ADV
from advanced import ADV_SETS, ADV_COLUMNS, ADV_FEATURES
from rest_days import REST_SETS, REST_TEAM_COLUMNS, REST_CROSS_COLUMNS, REST_TEAM_FEATURES, REST_CROSS_FEATURES
from calibration import walk_forward_predictions, fit_margin_to_prob, win_prob

TEST_ADVANCED = False      # set True to re-test the advanced-stats sets from before (they did not help)

df = pd.read_csv("model_data.csv", parse_dates=["GAME_DATE"])

old_base = ["PM_L5", "PM_L10", "PM_L20", "WINPCT_SEASON", "REST", "B2B"]


def unique(*lists):
    out = []
    for lst in lists:
        for item in lst:
            if item not in out:
                out.append(item)
    return out


def make(team, cross=()):
    """Per-team columns get _home/_away; cross columns (comparing the two teams) are used as they are."""
    return [c + s for c in team for s in ["_home", "_away"]] + list(cross)


has_injuries = "PTS_OUT_home" in df.columns
has_adv = all(f"{c}_home" in df.columns for c in ADV_COLUMNS)
has_rest = all(f"{c}_home" in df.columns for c in REST_TEAM_COLUMNS) and all(c in df.columns for c in REST_CROSS_COLUMNS)
if not has_rest:
    print("Rest features not found in model_data.csv. Run build_features.py first.\n")

# What predict.py uses right now (the settings in advanced.py and rest_days.py)
cur_team = unique(old_base, ["ELO"], ["PTS_OUT"] if has_injuries else [], ADV_FEATURES if has_adv else [], REST_TEAM_FEATURES if has_rest else [])
cur_cross = list(REST_CROSS_FEATURES) if has_rest else []
CURRENT = "Current model"

feature_sets = {"Previous + Elo": make(old_base + ["ELO"])}
feature_sets[CURRENT] = make(cur_team, cur_cross)
candidates = {}                       # name -> (feature columns, text to paste if it wins)
if has_rest:
    for name, s in REST_SETS.items():
        feature_sets[name] = make(unique(cur_team, s["team"]), unique(cur_cross, s["cross"]))
        candidates[name] = f'In rest_days.py set:\n  REST_TEAM_FEATURES = {s["team"]}\n  REST_CROSS_FEATURES = {s["cross"]}'
if has_adv and TEST_ADVANCED:
    for name, adv in ADV_SETS.items():
        feature_sets[name] = make(unique(cur_team, adv), cur_cross)
        candidates[name] = f"In advanced.py set:\n  ADV_FEATURES = {adv}"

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
if full and candidates:
    print(f"\n=== Summary over full seasons: {', '.join(full)} ===")
    print("(MAE = average points missed, lower is better. Brier = probability quality, lower is better.)")
    cur = results[CURRENT]
    base_mae = {s: cur[cur["SEASON_LABEL"] == s]["ERR"].mean() for s in full}
    summary = {}
    for name, oos in results.items():
        per = {s: oos[oos["SEASON_LABEL"] == s] for s in full}
        mae = {s: per[s]["ERR"].mean() for s in full}
        summary[name] = dict(mae=sum(mae.values()) / len(full), brier=sum(per[s]["BRIER"].mean() for s in full) / len(full),
                             better=sum(mae[s] < base_mae[s] - 1e-9 for s in full))
        tag = f"{summary[name]['better']} of {len(full)} seasons better than current" if name in candidates else ""
        print(f"  {name:26s} avg MAE {summary[name]['mae']:.3f}   avg Brier {summary[name]['brier']:.4f}   {tag}")
    best = min(candidates, key=lambda n: summary[n]["mae"])
    if summary[best]["better"] == len(full) and summary[best]["mae"] < summary[CURRENT]["mae"]:
        print(f"\nRECOMMENDATION: '{best}' beat the current model in every full season.")
        print(candidates[best])
    else:
        print(f"\nRECOMMENDATION: nothing beat the current model in EVERY full season (closest: '{best}').")
        print("Leave the settings as they are (REST_TEAM_FEATURES = [] and REST_CROSS_FEATURES = [] in rest_days.py).")

if has_injuries:
    # Sanity check: what did the model learn about injuries, using all the data?
    feats = feature_sets[CURRENT]
    full_fit = LinearRegression().fit(df[feats], df["MARGIN"])
    print("\nWhat the model learned (change in predicted home margin per 1 point of missing scoring):")
    for name, coef in zip(feats, full_fit.coef_):
        if "OUT" in name:
            print(f"  {name:14s} {coef:+.3f}")
    print("Expected: PTS_OUT_home negative (home team missing scorers hurts the home margin), PTS_OUT_away positive.")