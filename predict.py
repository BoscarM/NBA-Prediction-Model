import os
import pandas as pd
from datetime import date
from sklearn.linear_model import LinearRegression
from elo import run_elo, rating_for
from calibration import walk_forward_predictions, fit_margin_to_prob, win_prob
from advanced import ADV_FEATURES, add_advanced_features
from rest_days import REST_TEAM_FEATURES, REST_CROSS_FEATURES, add_rest_features, cross_features

# --- Injury settings: these must match injury_features.py ---
WINDOW = 10          # look at each team's previous 10 games
MIN_GAMES = 5        # need at least 5 earlier games this season (same rule as training)
ROTATION_MIN = 15    # "rotation player" = averages 15+ minutes over that window
# Must match the best row in train_model.py's output.
INJURY_FEATURES = ["PTS_OUT"]

# --- Betting settings ---
MIN_EDGE = 0.05      # only recommend a bet when the model's win chance beats the market price by 5+ points
LOG_FILE = "prediction_log.csv"
TODAY = pd.Timestamp(date.today())

raw = pd.read_csv("nba_games_raw.csv", parse_dates=["GAME_DATE"])
raw["WIN"] = (raw["WL"] == "W").astype(int)
df = pd.read_csv("model_data.csv", parse_dates=["GAME_DATE"])
games_table = pd.read_csv("games_table.csv", parse_dates=["GAME_DATE"])

use_injuries = (os.path.exists("players_raw.csv")
                and all(f"{c}_{s}" in df.columns for c in INJURY_FEATURES for s in ("home", "away")))
if use_injuries:
    players = pd.read_csv("players_raw.csv")
    players["GAME_DATE"] = pd.to_datetime(players["GAME_DATE"]).dt.normalize()
    players["MIN"] = pd.to_numeric(players["MIN"], errors="coerce")
    players["PTS"] = pd.to_numeric(players["PTS"], errors="coerce").fillna(0)
    players = players[players["MIN"] > 0].drop_duplicates(["PLAYER_ID", "TEAM_ID", "GAME_ID"])
else:
    print("Injury data not found, so this will predict WITHOUT injuries.")
    print("(Run pull_players.py, injury_features.py and build_features.py to enable them.)\n")

# Advanced stats (efficiency, pace, opponent-adjusted net rating). Which ones are used is set in advanced.py.
use_adv = bool(ADV_FEATURES) and all(f"{c}_{s}" in df.columns for c in ADV_FEATURES for s in ("home", "away"))
if ADV_FEATURES and not use_adv:
    print("Advanced stats not found in model_data.csv, so this will predict WITHOUT them. (Run build_features.py.)\n")

# Rest / schedule features. Which ones are used is set in rest_days.py.
use_rest = bool(REST_TEAM_FEATURES or REST_CROSS_FEATURES) and \
    all(f"{c}_{s}" in df.columns for c in REST_TEAM_FEATURES for s in ("home", "away")) and \
    all(c in df.columns for c in REST_CROSS_FEATURES)
if (REST_TEAM_FEATURES or REST_CROSS_FEATURES) and not use_rest:
    print("Rest features not found in model_data.csv, so this will predict WITHOUT them. (Run build_features.py.)\n")

base = ["PM_L5", "PM_L10", "PM_L20", "WINPCT_SEASON", "REST", "B2B", "ELO"]
if use_injuries:
    base += INJURY_FEATURES
if use_adv:
    base += ADV_FEATURES
if use_rest:
    base += REST_TEAM_FEATURES
cross = REST_CROSS_FEATURES if use_rest else []
features = [c + s for c in base for s in ["_home", "_away"]] + cross

# Train on every game we have
model = LinearRegression().fit(df[features], df["MARGIN"])

# Learn how a predicted margin maps to a win probability, using honest out-of-sample predictions
CAL_A, CAL_B = fit_margin_to_prob(walk_forward_predictions(df, features))

# Map team abbreviations (e.g. "LAL") to team IDs
latest = raw.sort_values("GAME_DATE").groupby("TEAM_ID").last()
abbr_to_id = {abbr: tid for tid, abbr in latest["TEAM_ABBREVIATION"].items()}


def season_label(d):
    y = d.year if d.month >= 9 else d.year - 1
    return f"{y}-{str(y + 1)[-2:]}"


def team_state(abbr, game_date, elo_state):
    tid = abbr_to_id[abbr]
    games = raw[(raw["TEAM_ID"] == tid) & (raw["GAME_DATE"] < game_date)]
    games = games.sort_values("GAME_DATE")
    pm = games["PLUS_MINUS"]
    this_season = games[games["SEASON_LABEL"] == season_label(game_date)]
    rest = min((game_date - games["GAME_DATE"].iloc[-1]).days, 7)
    return {
        "PM_L5": pm.tail(5).mean(),
        "PM_L10": pm.tail(10).mean(),
        "PM_L20": pm.tail(20).mean(),
        "WINPCT_SEASON": this_season["WIN"].mean() if len(this_season) else 0.5,
        "REST": rest,
        "B2B": int(rest == 1),
        "ELO": rating_for(elo_state, tid, season_label(game_date)),
        "PTS_OUT": 0.0,
        "MIN_OUT": 0.0,
        "last_game": games["GAME_DATE"].iloc[-1],
    }


def current_advanced(game_date, team_ids):
    """Advanced stats going into the upcoming game, built by the SAME code that built the training data.
    Each team gets an empty placeholder game on game_date; its features come only from earlier games."""
    hist = raw[raw["GAME_DATE"] < game_date]
    placeholders = pd.DataFrame({"TEAM_ID": team_ids, "GAME_ID": [-(i + 1) for i in range(len(team_ids))], "GAME_DATE": game_date})
    out = add_advanced_features(pd.concat([hist, placeholders], ignore_index=True))
    out = out[out["GAME_ID"] < 0].set_index("TEAM_ID")
    return {tid: out.loc[tid, ADV_FEATURES].to_dict() for tid in team_ids}


def current_rest(game_date, team_ids):
    """Rest / schedule features going into the upcoming game, built by the SAME code that built the training data."""
    hist = raw[raw["GAME_DATE"] < game_date]
    placeholders = pd.DataFrame({"TEAM_ID": team_ids, "GAME_ID": [-(i + 1) for i in range(len(team_ids))], "GAME_DATE": game_date})
    out = add_rest_features(pd.concat([hist, placeholders], ignore_index=True))
    out = out[out["GAME_ID"] < 0].set_index("TEAM_ID")
    return {tid: out.loc[tid, REST_TEAM_FEATURES].to_dict() for tid in team_ids}


def rotation(abbr, game_date):
    """The team's rotation players, using the same definition as injury_features.py."""
    tid = abbr_to_id[abbr]
    sched = raw[(raw["TEAM_ID"] == tid) & (raw["SEASON_LABEL"] == season_label(game_date))
                & (raw["GAME_DATE"] < game_date)].sort_values("GAME_DATE").drop_duplicates("GAME_ID")
    if len(sched) < MIN_GAMES:
        return None
    recent = sched.tail(WINDOW)
    w = len(recent)
    g = players[(players["TEAM_ID"] == tid) & (players["GAME_ID"].isin(recent["GAME_ID"]))]
    tot = g.groupby("PLAYER_ID").agg(NAME=("PLAYER_NAME", "first"), MIN=("MIN", "sum"), PTS=("PTS", "sum"))
    tot["MPG"] = tot["MIN"] / w          # minutes per team game (a missed game counts as 0)
    tot["PPG"] = tot["PTS"] / w
    tot = tot[tot["MPG"] >= ROTATION_MIN]
    # Drop anyone whose most recent game before this date was for a different team (traded away)
    keep = []
    for pid in tot.index:
        past = players[(players["PLAYER_ID"] == pid) & (players["GAME_DATE"] < game_date)]
        keep.append(past.sort_values("GAME_DATE")["TEAM_ID"].iloc[-1] == tid)
    tot = tot[pd.Series(keep, index=tot.index, dtype=bool)]
    return tot.sort_values("MPG", ascending=False)


def ask_out(abbr, game_date):
    """Show the rotation and ask who is out. Returns (points out, minutes out, names)."""
    rot = rotation(abbr, game_date)
    if rot is None:
        print(f"\n{abbr}: fewer than {MIN_GAMES} games played this season, so no injuries are counted (same as in training).")
        return 0.0, 0.0, []
    print(f"\n{abbr} rotation (averages over the last {WINDOW} games):")
    for i, (_, p) in enumerate(rot.iterrows(), 1):
        print(f"  {i}) {p['NAME']:25s} {p['MPG']:5.1f} min  {p['PPG']:5.1f} pts")
    answer = input(f"Who is OUT for {abbr}? Numbers separated by commas, or press Enter for nobody: ").strip()
    picked = []
    for token in answer.replace(" ", "").split(","):
        if token.isdigit() and 1 <= int(token) <= len(rot):
            picked.append(int(token) - 1)
        elif token:
            print(f"  (ignored '{token}', not a number on the list)")
    out = rot.iloc[sorted(set(picked))]
    return out["PPG"].sum(), out["MPG"].sum(), out["NAME"].tolist()


def parse_percent(text):
    """'63', '63%' or '0.63' -> 0.63. Returns None if blank or unreadable."""
    t = text.strip().replace("%", "")
    if not t:
        return None
    try:
        v = float(t)
    except ValueError:
        return None
    if v > 1:
        v /= 100
    return v if 0.01 <= v <= 0.99 else None


def log_prediction(entry):
    """Save the prediction so grade_log.py can compare strategies once results are in."""
    log = pd.read_csv(LOG_FILE) if os.path.exists(LOG_FILE) else pd.DataFrame()
    if len(log):
        same = (log["GAME_DATE"] == entry["GAME_DATE"]) & (log["HOME"] == entry["HOME"]) & (log["AWAY"] == entry["AWAY"])
        log = log[~same]                         # running the same game again replaces the old row
    pd.concat([log, pd.DataFrame([entry])], ignore_index=True).to_csv(LOG_FILE, index=False)


print("Teams:", " ".join(sorted(abbr_to_id)))
home = input("Home team (e.g. LAL): ").strip().upper()
away = input("Away team (e.g. BOS): ").strip().upper()
d = input("Game date YYYY-MM-DD (Enter for today): ").strip()
game_date = pd.Timestamp(d) if d else TODAY

# Rebuild Elo ratings using only games played before the chosen date
_, elo_state = run_elo(games_table[games_table["GAME_DATE"] < game_date])

h = team_state(home, game_date, elo_state)
a = team_state(away, game_date, elo_state)

if use_adv:
    adv = current_advanced(game_date, [abbr_to_id[home], abbr_to_id[away]])
    for name, s in ((home, h), (away, a)):
        vals = adv[abbr_to_id[name]]
        if any(pd.isna(v) for v in vals.values()):
            print(f"Warning: not enough recent games for {name}'s advanced stats; using 0 (league average) for the missing ones.")
        s.update({k: (0.0 if pd.isna(v) else v) for k, v in vals.items()})

if use_rest and REST_TEAM_FEATURES:
    rest_now = current_rest(game_date, [abbr_to_id[home], abbr_to_id[away]])
    h.update(rest_now[abbr_to_id[home]])
    a.update(rest_now[abbr_to_id[away]])


def predict_margin(h, a):
    row = {f"{c}_home": h[c] for c in base}
    row.update({f"{c}_away": a[c] for c in base})
    if cross:
        row.update({k: int(v) for k, v in cross_features(h["REST"], a["REST"]).items() if k in cross})
    return model.predict(pd.DataFrame([row])[features])[0]


no_injury_margin = predict_margin(h, a)          # the same game assuming nobody is out

if use_injuries:
    for name, s in ((home, h), (away, a)):
        pts, mins, names = ask_out(name, game_date)
        s["PTS_OUT"], s["MIN_OUT"] = pts, mins
        if names:
            print(f"  -> {name} missing {pts:.1f} pts and {mins:.1f} min per game: {', '.join(names)}")

margin = predict_margin(h, a)
p_home = float(win_prob(margin, CAL_A, CAL_B))

winner, loser = (home, away) if margin > 0 else (away, home)
print(f"\nPrediction: {winner} beats {loser} by about {abs(margin):.1f} points")
print(f"(Home margin: {margin:+.1f})")
print(f"Model win probability: {home} {p_home:.1%} | {away} {1 - p_home:.1%}")
print(f"Elo ratings: {home} {h['ELO']:.0f}, {away} {a['ELO']:.0f}")
if use_injuries:
    print(f"Injury effect: with nobody out the home margin would be {no_injury_margin:+.1f}; "
          f"with the injuries you entered it is {margin:+.1f} (shift of {margin - no_injury_margin:+.1f}).")

# --- Compare the model with the market ---
price_home = None
typed = input(f"\nMarket win % for {home} (e.g. 63), or press Enter to skip: ")
if typed.strip():
    price_home = parse_percent(typed)
    if price_home is None:
        print("  (couldn't read that as a percentage between 1 and 99, so skipping the betting check)")

if price_home is not None:
    # The two sides always add to 100%, so a gain for one side is a loss for the other.
    # The value is on whichever side the model rates higher than the market does.
    edge_home = p_home - price_home
    side, side_p, side_price = (home, p_home, price_home) if edge_home >= 0 else (away, 1 - p_home, 1 - price_home)
    edge = side_p - side_price
    expected_return = side_p / side_price - 1            # expected profit per $1 wagered
    kind = "underdog" if side_price < 0.5 else "favorite"
    print(f"\nMarket: {home} {price_home:.0%} | {away} {1 - price_home:.0%}")
    if edge >= MIN_EDGE:
        note = "also the model's projected winner" if side == winner else "NOT the model's projected winner"
        print(f"BET: {side} to win at {side_price:.0%} ({kind}, {note}).")
        print(f"     Model says {side_p:.1%}: edge {edge * 100:+.1f} points, expected return {expected_return:+.1%} per $ wagered.")
    else:
        print(f"NO BET: the best side is {side} but its edge is only {edge * 100:+.1f} points (minimum is {MIN_EDGE * 100:.0f}).")

if game_date >= TODAY:
    log_prediction({
        "GAME_DATE": game_date.strftime("%Y-%m-%d"), "HOME": home, "AWAY": away,
        "PROJ_HOME_MARGIN": round(margin, 2), "P_HOME": round(p_home, 4),
        "MARKET_HOME": price_home if price_home is not None else "",
        "EDGE_HOME": round(p_home - price_home, 4) if price_home is not None else "",
    })
    print(f"\nSaved to {LOG_FILE}.")

for name, s in [(home, h), (away, a)]:
    if (game_date - s["last_game"]).days > 14:
        print(f"Warning: the latest {name} game in your data is {s['last_game'].date()}. Refresh the data.")


# python pull_games.py
# python pull_players.py
# python injury_features.py
# python build_features.py
# python train_model.py
# python calibrate.py        (optional: run once, or after a data refresh)
# python predict.py
# python grade_log.py        (run after games finish, to grade logged predictions)