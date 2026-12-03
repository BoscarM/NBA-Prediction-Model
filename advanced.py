import pandas as pd

# ----------------------------------------------------------------------------------------------
# Which advanced features does the live model use?  They ship switched OFF ([]) so nothing changes until
# the backtest says they help. Run train_model.py: it prints the exact ADV_FEATURES line to paste below
# (or tells you to leave it as []).  Then run calibrate.py / predict.py as usual.
# ----------------------------------------------------------------------------------------------
ADV_SETS = {
    "+ Net rating": ["NETRTG_L10", "NETRTG_L20"],
    "+ Off/Def/Pace": ["ORTG_L10", "DRTG_L10", "PACE_L10"],
    "+ Opp-adjusted net rating": ["ADJNR_L10", "ADJNR_L20"],
    "+ All advanced": ["ORTG_L10", "DRTG_L10", "PACE_L10", "NETRTG_L20", "ADJNR_L10", "ADJNR_L20"],
}
ADV_FEATURES = []

# Every column add_advanced_features() creates (build_features.py stores all of them)
ADV_COLUMNS = ["ORTG_L10", "DRTG_L10", "PACE_L10", "NETRTG_L10", "NETRTG_L20", "ADJNR_L10", "ADJNR_L20"]
NEEDED = ["TEAM_ID", "GAME_ID", "GAME_DATE", "MIN", "PTS", "FGA", "FTA", "OREB", "TOV"]


def add_advanced_features(raw):
    """Pre-game advanced features for every row of a one-row-per-team-per-game table.

    ORTG = points scored per 100 possessions, DRTG = points allowed per 100 possessions,
    NETRTG = ORTG - DRTG, PACE = possessions per 48 minutes, ADJNR = a game's net rating plus the
    opponent's own net rating going into that game (so beating a strong team counts for more).
    Every _L10 / _L20 value uses ONLY the team's previous 10 / 20 games (shift(1)), never the game itself.
    Returns a table with TEAM_ID, GAME_ID and the ADV_COLUMNS."""
    missing = [c for c in NEEDED if c not in raw.columns]
    if missing:
        raise ValueError(f"nba_games_raw.csv is missing columns needed for advanced stats: {missing}")
    df = raw[NEEDED].copy()
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df = df.drop_duplicates(["TEAM_ID", "GAME_ID"])

    # Estimated possessions for each team in each game
    df["POSS_EST"] = df["FGA"] - df["OREB"] + df["TOV"] + 0.44 * df["FTA"]

    # The opponent's numbers = the game's total minus this team's own (only when both rows are present and complete)
    gid = df.groupby("GAME_ID")
    paired = (gid["TEAM_ID"].transform("size") == 2) & (gid["PTS"].transform("count") == 2) & (gid["POSS_EST"].transform("count") == 2)
    df["OPP_PTS"] = (gid["PTS"].transform("sum") - df["PTS"]).where(paired)
    df["OPP_POSS_EST"] = (gid["POSS_EST"].transform("sum") - df["POSS_EST"]).where(paired)

    # Per-game efficiency, with the possession count averaged over both teams
    df["POSS"] = (df["POSS_EST"] + df["OPP_POSS_EST"]) / 2
    df["MIN5"] = df["MIN"] / 5                       # minutes per player slot: 48 in regulation, 53 with an overtime
    ok = df[["PTS", "OPP_PTS", "POSS", "MIN5"]].notna().all(axis=1)
    for c in ("PTS", "OPP_PTS", "POSS", "MIN5"):
        df.loc[~ok, c] = float("nan")                # keep numerators and denominators aligned
    df["NR"] = 100 * (df["PTS"] - df["OPP_PTS"]) / df["POSS"]

    df = df.sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)

    def rolling_sum(col, n, minp):
        return df.groupby("TEAM_ID")[col].transform(lambda s: s.shift(1).rolling(n, min_periods=minp).sum())

    for n, minp in ((10, 5), (20, 10)):
        pts, opp, poss = rolling_sum("PTS", n, minp), rolling_sum("OPP_PTS", n, minp), rolling_sum("POSS", n, minp)
        df[f"ORTG_L{n}"] = 100 * pts / poss
        df[f"DRTG_L{n}"] = 100 * opp / poss
        df[f"NETRTG_L{n}"] = df[f"ORTG_L{n}"] - df[f"DRTG_L{n}"]
        if n == 10:
            df["PACE_L10"] = 48 * poss / rolling_sum("MIN5", n, minp)

    # Opponent adjustment: add the opponent's net rating (last 20 games, BEFORE this game) to this game's net rating
    df["_pre"] = df["NETRTG_L20"].fillna(0.0)
    gid = df.groupby("GAME_ID")
    df["OPP_PRE"] = (gid["_pre"].transform("sum") - df["_pre"]).where(gid["TEAM_ID"].transform("size") == 2, 0.0)
    df["ADJNR"] = df["NR"] + df["OPP_PRE"]
    for n, minp in ((10, 5), (20, 10)):
        df[f"ADJNR_L{n}"] = df.groupby("TEAM_ID")["ADJNR"].transform(lambda s: s.shift(1).rolling(n, min_periods=minp).mean())

    return df[["TEAM_ID", "GAME_ID"] + ADV_COLUMNS]
