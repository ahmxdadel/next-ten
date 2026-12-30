"""Turn probabilities into action values, player ratings and team chance creation."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nextten.data import DATA, SHOTS, T
from nextten.dataset import HORIZON

GROUPS = {"Goalkeeper": "GK", "Center Back": "CB", "Back": "FB", "Defensive Midfield": "MF", "Center Midfield": "MF",
          "Midfield": "WM", "Attacking Midfield": "WM", "Wing": "WM", "Forward": "FW", "Striker": "FW"}


def position_group(name):
    if "Wing Back" in name:
        return "FB"
    for key in ("Goalkeeper", "Center Back", "Defensive Midfield", "Center Midfield", "Attacking Midfield",
                "Midfield", "Wing", "Forward", "Striker", "Back"):
        if key in name:
            return GROUPS[key]
    return "MF"


def action_values(a, p_home, p_away):
    """Change in (own - opponent) scoring chance caused by each action, for the team that acted.

    A goal is worth 1 minus the chance that already existed. The first action of a period is worth 0.
    """
    before = pd.Series(p_home - p_away).shift().to_numpy()
    after = np.where(a.goal_home, 1.0, np.where(a.goal_away, -1.0, p_home - p_away))
    first = np.r_[True, a.group.to_numpy()[1:] != a.group.to_numpy()[:-1]]
    v = np.where(first, 0.0, after - before)
    return np.where(a.home == 1, v, -v)


def next_ten_xg(a, p_home, p_away):
    """Expected goals from every action, not only shots.

    Each goal is counted by up to HORIZON earlier actions, so the summed probabilities over-count by HORIZON.
    """
    return (pd.DataFrame({"match": a.match.to_numpy(), "home": p_home / HORIZON, "away": p_away / HORIZON})
            .groupby("match").sum())


def rate_players(a, value, minutes, prior_minutes=450):
    """Value per 90 without shots (shot value is mostly finishing luck), shrunk to the position mean."""
    keep = ~a.type.isin(SHOTS + [T["own_goal"]]) & (a.player >= 0)
    total = pd.DataFrame({"player": a.player[keep], "v": value[keep]}).groupby("player").v.sum()
    info = minutes.assign(pos=minutes.position.map(position_group)).sort_values("minutes")
    p = info.groupby("player").agg(name=("name", "last"), team=("team", "last"), pos=("pos", "last"),
                                   minutes=("minutes", "sum"), matches=("match", "nunique"))
    p["value"] = total.reindex(p.index).fillna(0)
    p = p[p.minutes > 0]
    sums = p.groupby("pos")[["value", "minutes"]].sum()
    mean = p.pos.map(sums.value / sums.minutes)
    p["per90"] = 90 * (p.value + prior_minutes * mean) / (p.minutes + prior_minutes)
    p["raw90"] = 90 * p.value / p.minutes
    return p


def split_half(a, value, minutes, min_minutes=450):
    """Do ratings from odd matches agree with ratings from even matches? Overall and within position."""
    order = {m: i % 2 for i, m in enumerate(sorted(a.match.unique()))}
    halves = []
    for h in (0, 1):
        k = (a.match.map(order) == h).to_numpy()
        r = rate_players(a[k], value[k], minutes[minutes.match.map(order) == h])
        halves.append(r[r.minutes >= min_minutes])
    j = halves[0].join(halves[1], how="inner", lsuffix="_a", rsuffix="_b")
    j = j[(j.pos_a == j.pos_b) & (j.pos_a != "GK")]
    within = j.groupby("pos_a")[["raw90_a", "raw90_b"]].transform(lambda s: s - s.mean())
    return dict(players=len(j), overall=float(j.raw90_a.corr(j.raw90_b)),
                within_position=float(within.raw90_a.corr(within.raw90_b)))


def forecast_half_season(matches, xg, a):
    """Which first-half-season metric best predicts second-half goal difference?"""
    shots = a[a.sb_xg.notna() & (a.type != T["penalty"])]
    sx = shots.groupby(["match", "home"]).sb_xg.sum().unstack(fill_value=0)
    m = matches.set_index("match_id").join(xg).join(sx.rename(columns={0: "sa", 1: "sh"})).fillna(0)
    rows = []
    for (comp, _), g in m.groupby(["comp", "season"]):
        if len(g) < 370:  # complete league seasons only
            continue
        for team in set(g.home_name):
            t = g[(g.home_name == team) | (g.away_name == team)].sort_values("date")
            sign = np.where(t.home_name == team, 1, -1)
            d = pd.DataFrame({"goals": sign * (t.hs - t.as_), "shot_xg": sign * (t.sh - t.sa),
                              "next_ten_xg": sign * (t.home - t.away)})
            half = len(d) // 2
            rows.append(dict(comp=comp, team=team, **d[:half].mean(), future=d.goals[half:].mean()))
    return pd.DataFrame(rows)


def correlations(f, n=5000, seed=7):
    """Correlation with the future, and paired bootstrap of each gap to plain goal difference."""
    rng = np.random.default_rng(seed)
    cols = ["goals", "shot_xg", "next_ten_xg"]
    v = f[cols + ["future"]].to_numpy()
    boot = np.array([np.corrcoef(v[i].T)[-1, :-1] for i in rng.integers(len(v), size=(n, len(v)))])
    point = np.corrcoef(v.T)[-1, :-1]
    ci = lambda b: [float(q) for q in np.percentile(b, [2.5, 97.5])]
    return dict(teams=len(f), r={c: [float(point[i]), *ci(boot[:, i])] for i, c in enumerate(cols)},
                next_ten_minus_goals=[float(point[2] - point[0]), *ci(boot[:, 2] - boot[:, 0])],
                next_ten_minus_shot_xg=[float(point[2] - point[1]), *ci(boot[:, 2] - boot[:, 1])])


def main():
    """Uses only matches the relevant model never saw."""
    from nextten.baselines import fit_best, predict_best
    from nextten.dataset import load, tabular

    a, m = load()
    minutes = pd.read_parquet(DATA / "minutes.parquet")
    out = {}

    # Tournaments
    t = m[m.split == "unseen"]
    x = a[a.match.isin(t.match_id)].reset_index(drop=True)
    v = action_values(x, *predict_best(x, "models/gbdt_xg"))
    out["tournaments"] = {}
    for (comp, season), g in t.groupby(["comp", "season"]):
        k = x.match.isin(g.match_id).to_numpy()
        r = rate_players(x[k], v[k], minutes[minutes.match.isin(g.match_id)], prior_minutes=180)
        top = r[(r.minutes >= 270) & (r.pos != "GK")].nlargest(10, "per90")
        out["tournaments"][f"{comp} {season}"] = top[["name", "team", "pos", "minutes", "per90"]].round(3).to_dict("records")

    if not Path("models/no1516_concede.txt").exists():
        other = a.match.map(m[m.season != "2015/2016"].set_index("match_id").split).to_numpy()
        fit_best(a, tabular(a), other == "train", other == "val", "models/no1516")

    # 2015/16 league seasons, with a model trained without that season
    s = m[(m.season == "2015/2016") & (m.gender == "male") & m.comp.isin(["Premier League", "La Liga", "Serie A", "Ligue 1"])]
    x = a[a.match.isin(s.match_id)].reset_index(drop=True)
    p = predict_best(x, "models/no1516")
    xg = next_ten_xg(x, *p)
    f = forecast_half_season(s.rename(columns={"home": "home_name", "away": "away_name"}), xg, x)
    out["forecast"] = correlations(f)
    f.round(4).to_csv("results/forecast_teams.csv", index=False)
    v = action_values(x, *p)
    mins = minutes[minutes.match.isin(s.match_id)]
    out["reliability"] = split_half(x, v, mins)
    r = rate_players(x, v, mins)
    top = r[(r.minutes >= 1200) & (r.pos != "GK")].nlargest(15, "per90")
    out["leagues_1516"] = top[["name", "team", "pos", "minutes", "per90"]].round(3).to_dict("records")
    json.dump(out, open("results/ratings.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ("forecast", "reliability")}, indent=1))
    print(top[["name", "team", "pos", "minutes", "per90"]].to_string())


if __name__ == "__main__":
    main()
