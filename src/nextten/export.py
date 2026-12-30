"""Write the model and the demo's moves as plain JSON for the browser."""
import base64
import json

import numpy as np

from nextten.data import TYPES
from nextten.dataset import load
from nextten.model import GRID, Sequences, predict
from nextten.train import restore

FINAL = 3869685  # Argentina v France, 2022 men's World Cup final (never seen in training)
FIELDS = ("type", "ok", "body", "ref", "dt", "diff", "clock", "pressure")


def model_json(model):
    state = {k: v.numpy() for k, v in model.state_dict().items()}
    return dict(cfg=model.cfg, grid=GRID, types=TYPES, tensors={k: list(v.shape) for k, v in state.items()},
                weights=base64.b64encode(b"".join(v.astype("<f2").tobytes() for v in state.values())).decode())


def events_json(a):
    t = Sequences(a).t
    return [{**{k: round(float(t[k][i]), 3) for k in FIELDS}, "xy": [round(float(v), 4) for v in t["xy"][i]]}
            for i in range(len(a))]


# Invented moves: the StatsBomb licence does not allow passing on match data.
# Each point is (action, x, y) in yards, attacking left to right on a 120 x 80 pitch. The last one is the shot.
MOVES = {
    "Counter-attack": [("recovery", 28, 46), ("pass", 41, 60), ("carry", 58, 64), ("pass", 88, 57), ("carry", 101, 50), ("pass", 109, 37), ("shot", 120, 39)],
    "Cutback": [("recovery", 62, 30), ("pass", 78, 14), ("pass", 92, 22), ("pass", 108, 10), ("carry", 115, 17), ("pass", 107, 37), ("shot", 120, 42)],
    "Early cross": [("recovery", 50, 52), ("pass", 66, 68), ("carry", 84, 71), ("cross", 111, 43), ("shot", 120, 41)],
    "Patient build-up": [("recovery", 20, 40), ("pass", 32, 22), ("pass", 45, 38), ("pass", 61, 56), ("pass", 74, 40), ("pass", 90, 30), ("pass", 104, 41), ("shot", 120, 38)],
    "Through ball": [("recovery", 55, 38), ("pass", 70, 46), ("carry", 79, 43), ("pass", 103, 36), ("shot", 120, 43)],
}


def invented_moves():
    out = []
    for name, points in MOVES.items():
        x, y, events = points[0][1] / 120, points[0][2] / 80, []
        for k, (kind, u, v) in enumerate(points):
            u, v = u / 120, v / 80
            events.append(dict(type=TYPES.index(kind), ok=1, body=0 if kind == "recovery" else 2, ref=1, dt=2, diff=0,
                               clock=round(1.4 + k / 1350, 4), pressure=0, xy=[round(c, 4) for c in (x, y, u, v)]))
            x, y = u, v
        out.append(dict(name=name, side=0, shown=len(events), events=events))
    return out


def page_text():
    """Result cards for the demo, filled from results/ so no number is typed by hand."""
    r = {n: json.load(open(f"results/{n}.json")) for n in ("metrics", "labels", "leak", "transfer", "ratings")}
    un = r["metrics"]["slices"]["unseen"]
    pct = lambda v: round(100 * v, 2)
    skill = {n: pct(un["score"][n]["skill"]) for n in ("zone", "logistic", "transformer", "gbdt", "gbdt_xg")}
    lab, leak = {x["matches"]: {k: pct(np.mean(v)) for k, v in x["skill"].items()} for x in r["labels"]}, r["leak"]
    n1, n2 = sorted(lab)[:2]
    f = {k: round(v[0], 3) for k, v in r["ratings"]["forecast"]["r"].items()}
    lo, hi = r["ratings"]["forecast"]["next_ten_minus_goals"][1:]
    top = [x for x in r["ratings"]["leagues_1516"][:8]]
    short = {"Ángel Fabián Di María Hernández": "Di María", "Lionel Andrés Messi Cuccittini": "Messi", "Santiago Cazorla González": "Cazorla",
             "Mesut Özil": "Özil", "Francesc Fàbregas i Soler": "Fàbregas", "Toni Kroos": "Kroos", "Dimitri Payet": "Payet", "Andrés Iniesta Luján": "Iniesta"}
    cards = [
        dict(title="Accuracy on six tournaments it never saw", digits=1, max=max(skill.values()),
             body=f"Improvement in log loss over always guessing the average, in percent. {un['matches']} matches, men’s and women’s.",
             bars=[["Pitch zones", skill["zone"]], ["Logistic", skill["logistic"]], ["Transformer", skill["transformer"]],
                   ["Boosted trees", skill["gbdt"]], ["Trees, better label", skill["gbdt_xg"], 1]]),
        dict(title="The percentages mean what they say", cal=1,
             body="Each dot is 5% of the transformer’s predictions on 421 held-out matches. On the dashed line, predicted and actual goal rates agree. Both axes are logarithmic."),
        dict(title=f"A better label recovers {round(100 * (lab[n1]['blend'] - lab[n1]['goals']) / (lab[n2]['goals'] - lab[n1]['goals']))}% of the gain from twice the data", digits=1, max=lab[n2]["goals"],
             body="Goals are rare, so I also trained on the quality of the next shots. The gain is largest when matches are few. Average of three repeats, same accuracy measure as above.",
             bars=[[f"{n1} matches, goals", lab[n1]["goals"]], [f"{n1}, better label", lab[n1]["blend"], 1],
                   [f"{n2} matches, goals", lab[n2]["goals"]]]),
        dict(title="A common shortcut nearly doubles the score", digits=1, max=pct(leak["current_included"]["skill"]),
             body="Many versions of this task let the label include the current action, whose result is also an input. The model then gets credit for goals it was shown. Every score here counts only later goals.",
             bars=[["Only later goals", pct(leak["strict_future"]["skill"]), 1], ["Current included", pct(leak["current_included"]["skill"])]]),
        dict(title="First half of a season against the second", digits=2, max=1,
             body=f"Correlation with goal difference in the second half of 2015/16, {r['ratings']['forecast']['teams']} teams. The model matches shot xG. Its lead over plain goals is not statistically certain (95% interval {lo:+.2f} to {hi:+.2f}).",
             bars=[["Goals", f["goals"]], ["Shot xG", f["shot_xg"]], ["Next Ten", f["next_ten_xg"], 1]]),
        dict(title="Who moved the ball best in 2015/16", digits=2, max=top[0]["per90"],
             body="Goals of net advantage added per 90 minutes, shots excluded. Four leagues, at least 1,200 minutes, rated by a model that never saw that season.",
             bars=[[short.get(x["name"], x["name"]), x["per90"], 1] for x in top])]
    how = [
        dict(title="Input", body="The last 64 on-ball actions: what happened, where, whether it worked, by which team, at what score and time."),
        dict(title="Two models", body="Boosted trees are the most accurate and produce the ratings. This page runs the transformer, because its output changes smoothly as you drag."),
        dict(title="It cannot see everything", body="It knows only the ball. A pass into space and a pass into three defenders look the same, so treat a redrawn move as an estimate."),
        dict(title="It works across men’s and women’s football", body="With equal training data, a model trained on men’s matches lost no measurable accuracy on women’s. The reverse cost was small but real.")]
    return dict(verdict="A better label beat a bigger network", cards=cards, how=how,
                lead="I expected the transformer to win. Boosted trees matched or beat it on every test, and teaching them shot quality as well as goals made them better still.")


def main():
    a, m = load()
    a = a[a.match.isin(m[m.split == "unseen"].match_id)].reset_index(drop=True)
    model = restore("models/nextten.pt")
    p = predict(model, a)
    f = (a.match == FINAL).to_numpy()
    fa, r = a[f], m[m.match_id == FINAL].iloc[0]
    offset = np.array([0, 45, 90, 105])[fa.period.to_numpy() - 1]
    data = dict(moves=invented_moves(), final=dict(
        home=r.home, away=r.away, minute=[int(v) for v in offset + fa.sec // 60],
        period=fa.period.tolist(), p=[[round(float(v), 4) for v in q] for q in p[f]],
        goals=[[int(i), int(fa.goal_home.iloc[i])] for i in np.flatnonzero(fa.goal_home | fa.goal_away)]),
        text=page_text(), calibration=json.load(open("results/metrics.json"))["calibration"]["transformer"])
    json.dump(model_json(model), open("web/model.json", "w"))
    json.dump(data, open("web/data.json", "w"), ensure_ascii=False)
    print(len(data["moves"]), "moves; goals in final:", len(data["final"]["goals"]))


if __name__ == "__main__":
    main()
