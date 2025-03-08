from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path("data")


def read(suffix):
    return pd.concat([pd.read_csv(DATA / f"{prefix}{suffix}.csv").assign(league=prefix)
                      for prefix in ("M", "W")], ignore_index=True)


def seed_number(seeds):
    return seeds.str.extract(r"(\d+)", expand=False).astype(int)


def sides(games):
    rows = []
    for side, other in [("W", "L"), ("L", "W")]:
        rows.append(pd.DataFrame(dict(Season=games.Season, TeamID=games[side + "TeamID"],
                                      opponent=games[other + "TeamID"], day=games.DayNum,
                                      margin=games[side + "Score"] - games[other + "Score"],
                                      won=int(side == "W"))))
    return pd.concat(rows, ignore_index=True)


def team_table(games, seeds):
    df = sides(games)
    keys = ["Season", "TeamID"]
    teams = df.groupby(keys).agg(wins=("won", "mean"), margin=("margin", "mean"))
    other = teams.margin.rename("strength").rename_axis(["Season", "opponent"])
    linked = df.join(other, on=["Season", "opponent"])
    teams["schedule"] = linked.groupby(keys).strength.mean()
    late = df[df.day >= 100].groupby(keys).margin.mean()
    teams["form"] = late.reindex(teams.index).fillna(teams.margin)
    ranks = seeds.assign(seed=seed_number(seeds.Seed)).set_index(keys).seed
    teams["seed"] = ranks.reindex(teams.index).fillna(17)
    return teams


def pairs(games):
    a, b = games.WTeamID, games.LTeamID
    return pd.DataFrame(dict(Season=games.Season, low=np.minimum(a, b), high=np.maximum(a, b),
                             y=(a < b).astype(int), league=games.league))


def parse(ids):
    df = ids.str.split("_", expand=True).astype(int)
    df.columns = ["Season", "low", "high"]
    if not df.low.lt(df.high).all():
        raise ValueError("Expected ascending team IDs")
    return df


def differences(df, teams):
    def lookup(side):
        idx = pd.MultiIndex.from_arrays([df.Season, df[side]])
        values = teams.reindex(idx).set_axis(df.index)
        return values.fillna(dict(seed=17, wins=.5, margin=0, schedule=0, form=0))

    return lookup("low") - lookup("high")


def predict(x, y, z):
    model = make_pipeline(StandardScaler(with_mean=False), LogisticRegression(fit_intercept=False))
    return model.fit(x, y).predict_proba(z)[:, 1]


def candidates(x, y, z):
    yield "even", np.full(len(z), .5)
    yield "wins", predict(x[["wins"]], y, z[["wins"]])
    seed = predict(x[["seed"]], y, z[["seed"]])
    yield "seed", seed
    cols = ["margin", "schedule"]
    yield "schedule", predict(x[cols], y, z[cols])
    regular = list(x.columns.drop("seed"))
    yield "regular", predict(x[regular], y, z[regular])
    full = predict(x, y, z)
    yield "full", full
    yield "blend", (full + seed) / 2


def evaluate(df, x):
    rows = []
    for year in range(2021, 2025):
        past, now = df.Season < year, df.Season == year
        for name, p in candidates(x[past], df.y[past], x[now]):
            out = df[now].assign(p=p)
            rows.append(dict(year=year, method=name, games=len(out),
                             brier=brier_score_loss(out.y, p),
                             **{k: brier_score_loss(g.y, g.p) for k, g in out.groupby("league")}))
    return pd.DataFrame(rows)


def select(scores):
    return scores[scores.year < 2024].groupby("method").brier.mean().idxmin()


def submit(sample, pred):
    if not sample.ID.is_unique or len(sample) != len(pred) or not np.all((pred >= 0) & (pred <= 1)):
        raise ValueError("Invalid Stage 2 predictions")
    sample.assign(Pred=pred).to_csv("submission.csv", index=False)


def main():
    teams = team_table(read("RegularSeasonCompactResults"), read("NCAATourneySeeds"))
    df = pairs(read("NCAATourneyCompactResults"))
    df = df[df.Season.between(2000, 2024)]
    x = differences(df, teams)
    scores = evaluate(df, x)
    scores.to_csv("scores.csv", index=False, float_format="%.6f")
    best = select(scores)
    print(scores.pivot(index="method", columns="year", values="brier"), best)
    sample = pd.read_csv(DATA / "SampleSubmissionStage2.csv")
    future = parse(sample.ID)
    if not future.Season.eq(2025).all():
        raise ValueError("Unexpected season")
    z = differences(future, teams)
    submit(sample, next(p for name, p in candidates(x, df.y, z) if name == best))


if __name__ == "__main__":
    main()
