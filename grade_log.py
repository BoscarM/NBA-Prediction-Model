import pandas as pd

WAGER = 10                                  # dollars per bet
THRESHOLDS = [0.0, 0.03, 0.05, 0.08]        # minimum edge (in probability points) to test

log = pd.read_csv("prediction_log.csv")
raw = pd.read_csv("nba_games_raw.csv", usecols=["TEAM_ABBREVIATION", "GAME_DATE", "MATCHUP", "PLUS_MINUS"])
raw["GAME_DATE"] = pd.to_datetime(raw["GAME_DATE"]).dt.strftime("%Y-%m-%d")
home_rows = raw[raw["MATCHUP"].str.contains("vs.")].rename(
    columns={"TEAM_ABBREVIATION": "HOME", "PLUS_MINUS": "ACTUAL_MARGIN"})[["GAME_DATE", "HOME", "ACTUAL_MARGIN"]]

g = log.merge(home_rows.drop_duplicates(["GAME_DATE", "HOME"]), on=["GAME_DATE", "HOME"], how="left")
pending = int(g["ACTUAL_MARGIN"].isna().sum())
g = g.dropna(subset=["ACTUAL_MARGIN"]).copy()
if pending:
    print(f"{pending} logged game(s) have no result yet (run pull_games.py after the games finish).")
if g.empty:
    raise SystemExit("No graded games yet.")

g["HOME_WON"] = g["ACTUAL_MARGIN"] > 0
g["PICK_HOME"] = g["PROJ_HOME_MARGIN"] > 0
print(f"\n=== {len(g)} graded games, {g['GAME_DATE'].min()} to {g['GAME_DATE'].max()} ===")
print(f"Model picked the winner in {(g['PICK_HOME'] == g['HOME_WON']).mean():.1%} of games")
print(f"Average model win chance for its pick: {g['P_HOME'].where(g['PICK_HOME'], 1 - g['P_HOME']).mean():.1%}")

m = g[pd.to_numeric(g["MARKET_HOME"], errors="coerce").notna()].copy()
m["MARKET_HOME"] = m["MARKET_HOME"].astype(float)
m["EDGE_HOME"] = m["EDGE_HOME"].astype(float)
if m.empty:
    raise SystemExit("None of the graded games have a market price logged, so there is nothing to bet on.")


def bet_results(rows, bet_home):
    """Profit for betting the home side (bet_home True) or the away side on each row."""
    price = rows["MARKET_HOME"].where(bet_home, 1 - rows["MARKET_HOME"])
    won = rows["HOME_WON"].where(bet_home, ~rows["HOME_WON"])
    profit = won * WAGER * (1 - price) / price - (~won) * WAGER
    return price, won, profit


def show(label, rows, bet_home):
    if rows.empty:
        print(f"  {label:42s} no bets")
        return
    price, won, profit = bet_results(rows, bet_home)
    dogs = price < 0.5
    print(f"  {label:42s} bets {len(rows):3d} | won {won.mean():5.1%} | avg price {price.mean():5.1%} | "
          f"underdog bets {int(dogs.sum()):3d} | profit ${profit.sum():8.2f} | ROI {profit.sum() / (WAGER * len(rows)):+6.1%}")


print(f"\nBetting results with ${WAGER} per bet, using the market prices you logged ({len(m)} games):")
show("OLD: always bet the model's projected winner", m, m["PICK_HOME"])
print("NEW: bet only where the model beats the market by at least...")
for t in THRESHOLDS:
    sel = m[m["EDGE_HOME"].abs() >= t]
    show(f"  {t * 100:.0f} points of edge", sel, sel["EDGE_HOME"] > 0)
print("\nA week or two is far too few bets to separate skill from luck - judge this over hundreds of bets.")