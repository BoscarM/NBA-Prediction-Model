import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------------------------
# Which rest/schedule features does the live model use?  They ship switched OFF ([]) so nothing changes
# until the backtest says they help. Run train_model.py: it prints the exact two lines to paste below
# (or tells you to leave them as []).  Then run calibrate.py / predict.py as usual.
#   REST_TEAM_FEATURES  = per-team columns (stored as NAME_home / NAME_away)
#   REST_CROSS_FEATURES = columns that compare the two teams (stored as NAME)
# ----------------------------------------------------------------------------------------------
REST_SETS = {
    "+ Schedule density": {"team": ["G_L3", "G_L5"], "cross": []},
    "+ Rest cap": {"team": ["RESTC"], "cross": []},
    "+ B2B vs rested": {"team": [], "cross": ["B2B_HOME_VS_RESTED", "B2B_AWAY_VS_RESTED"]},
    "+ All rest": {"team": ["RESTC", "G_L3", "G_L5"], "cross": ["B2B_HOME_VS_RESTED", "B2B_AWAY_VS_RESTED"]},
}
REST_TEAM_FEATURES = []
REST_CROSS_FEATURES = []

# Every column this file creates (build_features.py stores all of them)
REST_TEAM_COLUMNS = ["RESTC", "G_L3", "G_L5"]
REST_CROSS_COLUMNS = ["B2B_HOME_VS_RESTED", "B2B_AWAY_VS_RESTED"]


def add_rest_features(raw):
    """Schedule features for every row of a one-row-per-team-per-game table. Uses ONLY game dates.

    G_L3 / G_L5 = how many games the team played in the 3 / 5 days before this game
                  (G_L3 = 2 means this is the 3rd game in 4 nights; G_L5 = 3 means the 4th game in 6 nights).
    RESTC       = days since the team's previous game, capped at 3 (so a long break counts the same as 3 days).
    Returns a table with TEAM_ID, GAME_ID and REST_TEAM_COLUMNS."""
    df = raw[["TEAM_ID", "GAME_ID", "GAME_DATE"]].copy()
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df = df.drop_duplicates(["TEAM_ID", "GAME_ID"]).sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    parts = []
    for _, g in df.groupby("TEAM_ID"):
        d = g["GAME_DATE"].values.astype("datetime64[D]")
        idx = np.arange(len(d))
        gap = np.full(len(d), 3.0)                                   # a team's first game counts as fully rested
        gap[1:] = (d[1:] - d[:-1]).astype(int)
        parts.append(pd.DataFrame({
            "TEAM_ID": g["TEAM_ID"].values, "GAME_ID": g["GAME_ID"].values,
            "G_L3": idx - np.searchsorted(d, d - np.timedelta64(3, "D"), side="left"),
            "G_L5": idx - np.searchsorted(d, d - np.timedelta64(5, "D"), side="left"),
            "RESTC": np.minimum(gap, 3.0),
        }))
    return pd.concat(parts, ignore_index=True)


def cross_features(rest_home, rest_away):
    """A back-to-back team (rest == 1 day) facing an opponent with 2+ days of rest.
    Takes the uncapped REST values (numbers or pandas Series); returns {column name: 0/1 values}."""
    rh, ra = np.asarray(rest_home, dtype=float), np.asarray(rest_away, dtype=float)
    return {"B2B_HOME_VS_RESTED": ((rh == 1) & (ra >= 2)).astype(int),
            "B2B_AWAY_VS_RESTED": ((ra == 1) & (rh >= 2)).astype(int)}
