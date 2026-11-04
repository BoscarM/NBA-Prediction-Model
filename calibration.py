import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

MIN_TRAIN_GAMES = 3000      # don't test a season unless at least this many earlier games exist to train on


def walk_forward_predictions(df, features):
    """Honest out-of-sample margins: for each season, train ONLY on earlier seasons, then predict that season."""
    parts = []
    for season in sorted(df["SEASON_LABEL"].unique()):
        train = df[df["SEASON_LABEL"] < season]
        test = df[df["SEASON_LABEL"] == season]
        if len(train) < MIN_TRAIN_GAMES or len(test) == 0:
            continue
        model = LinearRegression().fit(train[features], train["MARGIN"])
        out = test[["GAME_DATE", "SEASON_LABEL", "MARGIN"]].copy()
        out["PRED"] = model.predict(test[features])
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def fit_margin_to_prob(oos):
    """Learn how a predicted margin maps to a home-win probability: P = 1 / (1 + exp(-(a + b * margin)))."""
    lr = LogisticRegression(C=1e6, max_iter=1000)      # huge C = essentially no regularization
    lr.fit(oos[["PRED"]], (oos["MARGIN"] > 0).astype(int))
    return float(lr.intercept_[0]), float(lr.coef_[0][0])


def win_prob(margin, a, b):
    """Probability that the HOME team wins, given a predicted home margin."""
    return 1 / (1 + np.exp(-(a + b * np.asarray(margin, dtype=float))))