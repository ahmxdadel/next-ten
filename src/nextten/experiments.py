"""Side questions, each answered with one retrained model:

leak      how much does the usual label (current action included) inflate scores?
transfer  does a model trained on men's football work on women's, and the reverse?
labels    how much is the shot-quality label worth as training data shrinks?
history   does gradient boosting catch up when given more past actions?
"""
import argparse
import json
from pathlib import Path

import numpy as np

from nextten.baselines import fit_gbdt
from nextten.dataset import acting_view, future_any, load, tabular
from nextten.evaluate import bootstrap_mean, losses, score


def leak(a, s):
    x = tabular(a)
    tr, va, te = s == "train", s == "val", s == "test"
    g = a.group.to_numpy()
    for side in ("home", "away"):
        a[f"z_{side}"] = future_any(a[f"goal_{side}"].to_numpy(), g, include_current=True)
    out = {}
    for name, cols in (("strict_future", ("y_home", "y_away")), ("current_included", ("z_home", "z_away"))):
        y = acting_view(a, *cols)[0].astype("float32")
        p = fit_gbdt(x[tr], y[tr], x[va], y[va]).predict(x[te])
        out[name] = score(p, y[te], y[tr].mean())
    return out


def transfer(a, s, gender, match_gender):
    x, y = tabular(a), acting_view(a, "y_home", "y_away")[0].astype("float32")
    rng = np.random.default_rng(7)
    # Same number of training matches for both, so only the source differs
    ids = {g: match_gender.index[(match_gender.gender == g) & (match_gender.split == "train")].to_numpy() for g in ("male", "female")}
    n = min(map(len, ids.values()))
    pred = {}
    for g in ids:
        tr = a.match.isin(rng.choice(ids[g], n, replace=False)).to_numpy()
        va = (s == "val") & (gender == g)
        pred[g] = fit_gbdt(x[tr], y[tr], x[va], y[va]).predict(x)
    out = {"train_matches_each": n}
    for target, other in (("male", "female"), ("female", "male")):
        k = (s == "test") & (gender == target)
        d = losses(pred[other][k], y[k]) - losses(pred[target][k], y[k])
        out[target] = dict(own=score(pred[target][k], y[k], y[k].mean()), other=score(pred[other][k], y[k], y[k].mean()),
                           cost_of_transfer=[float(d.mean()), *bootstrap_mean(d, a.match[k].to_numpy())])
    return out


def labels(a, s, repeats=3):
    """Each repeat draws different training matches and a different model seed."""
    x, te, va = tabular(a), s == "test", s == "val"
    y, q = (acting_view(a, *c)[0].astype("float32") for c in (("y_home", "y_away"), ("q_home", "q_away")))
    base, match, every, out = y[s == "train"].mean(), a.match[te].to_numpy(), a.match.to_numpy(), []
    ye, xe, xv = y[te], x[te], x[va]
    train_ids = np.unique(every[s == "train"])
    for share in (0.05, 0.1, 0.25, 0.5, 1.0):
        skill, gain = {"goals": [], "blend": []}, []
        for rep in range(repeats):
            ids = np.random.default_rng(rep).permutation(train_ids)
            ids = ids[:round(len(ids) * share)]
            tr = np.isin(every, ids)
            p = {k: fit_gbdt(x[tr], t[tr], xv, y[va], seed=rep).predict(xe) for k, t in (("goals", y), ("blend", (y + q) / 2))}
            for k in p:
                skill[k].append(score(p[k], ye, base)["skill"])
            gain.append(losses(p["goals"], ye) - losses(p["blend"], ye))
        d = np.mean(gain, 0)
        out.append(dict(matches=len(ids), skill=skill, gain=[float(d.mean()), *bootstrap_mean(d, match)],
                        gain_each_repeat=[float(g.mean()) for g in gain]))
        print(json.dumps(out[-1]), flush=True)
    return out


def history(a, s):
    y = acting_view(a, "y_home", "y_away")[0].astype("float32")
    tr, va, te = s == "train", s == "val", s == "test"
    out = {}
    for lags in (1, 3, 8):
        x = tabular(a, lags)
        out[lags] = score(fit_gbdt(x[tr], y[tr], x[va], y[va]).predict(x[te]), y[te], y[tr].mean())
        print(lags, out[lags], flush=True)
        del x
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", choices=["leak", "transfer", "labels", "history"])
    name = ap.parse_args().name
    a, m = load()
    mm = m.set_index("match_id")
    s = a.match.map(mm.split).to_numpy()
    if name == "transfer":
        res = transfer(a, s, a.match.map(mm.gender).to_numpy(), mm)
    else:
        keep = s != "unseen"
        if name == "history":  # half the training matches, so eight-lag tables fit in 7 GB of memory
            keep &= (s != "train") | (a.match % 2 == 0).to_numpy()
        a, s = a[keep].reset_index(drop=True), s[keep]
        res = {"leak": leak, "labels": labels, "history": history}[name](a, s)
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
