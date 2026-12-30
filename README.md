# Next Ten

**What is the chance of a goal in the next ten actions?** Next Ten answers that after every pass, carry, tackle and shot in a football match, and uses the answer to rate what each action was worth.

![Interactive demo: an example move drawn on a pitch, with the model's chance of a goal after each pass](docs/demo.png)

Built on 3,961 real matches and 6.9 million actions from StatsBomb Open Data. The demo runs the transformer in the browser with no server: drag a pass and the chance changes. The example moves are invented.

## Main findings

1. **A better training label beat a bigger network.** Goals are rare and noisy. Training on goals *and* the quality of upcoming shots beat training on goals alone in all 15 paired runs. With 148 matches, it recovered 74% of the gain from doubling the data.
2. **The transformer lost, narrowly.** Gradient boosting on the last three actions scored slightly higher on both test sets.
3. **A common shortcut nearly doubles the apparent score.** Letting the label include the current action raises measured skill from 11.7% to 21.6%, because that action's result is also an input.

![Skill against number of training matches for both labels](docs/label_value.png)

## Results

Skill is the improvement in log loss over always predicting the average goal rate. Higher is better. "Unseen" is six whole tournaments from 2022 to 2025 that no model trained on.

| Model | Test (421 matches) | Unseen (294 matches) | Unseen ROC AUC |
|---|---:|---:|---:|
| Pitch zones | 9.52% | 9.69% | 0.756 |
| Logistic regression | 9.80% | 9.78% | 0.762 |
| Transformer | 11.39% | 11.58% | 0.773 |
| Gradient boosting | 11.65% | 11.77% | 0.775 |
| **Gradient boosting + shot-quality label** | **11.75%** | **11.97%** | **0.776** |

The gain from the better label is small but clear of zero on both sets. Reduction in log loss, with 95% intervals that resample whole matches: 0.00007 (0.00002 to 0.00012) on test, and 0.00013 (0.00007 to 0.00019) on unseen tournaments. The transformer's gap to plain gradient boosting is clear on test but not on unseen tournaments (-0.00026 to +0.00002).

### Is it useful?

- **Team strength.** In four 2015/16 leagues (80 teams), first-half-season scores from a model that never saw that season correlate 0.75 with second-half goal difference. Shot xG also gives 0.75 and plain goal difference 0.70. The lead over goals is **not** statistically certain (95% interval -0.04 to +0.17).
- **Player ratings.** Ratings from odd and even matches agree at r = 0.67 for 987 players, or 0.53 within a position. Top five in 2015/16: Di María, Messi, Cazorla, Özil, Fàbregas.
- **Men's and women's football.** With equal training data, a model trained on men's matches lost no measurable accuracy on women's. The reverse cost was small but real.

## What did not work

Log loss on the validation matches (lower is better). Design choices were made on validation only, and no model was changed after seeing test results. Training logs are in `results/dev_logs/`.

| Step | Validation |
|---|---:|
| Transformer v1 | 0.04100 |
| v2: added shot-quality target, weight averaging | 0.04105 |
| v3: positions to the nearest yard | 0.04094 |
| v4: every action seen from the acting team's side (final) | 0.04095 |
| Gradient boosting, goals only | 0.04084 |

Training v4 on goals alone gives 0.04102, so the shot-quality target helped the transformer as well (one run each).

An error breakdown after v2 showed the transformer losing most on missed shots, fouls and keeper actions, where a yard decides everything. That led to v3. Giving gradient boosting eight past actions in place of three moved its skill only from 11.48% to 11.52% (half the training data), so there is little long-range signal for a transformer to find.

## How it works

```mermaid
flowchart LR
  A[StatsBomb events<br>3,961 matches] --> B[data.py<br>on-ball actions]
  B --> C[dataset.py<br>future-only labels, splits by match]
  C --> D[baselines.py<br>zones, logistic, boosting]
  C --> E[model.py<br>causal transformer]
  D --> F[evaluate.py<br>match-level intervals]
  E --> F
  D --> G[ratings.py<br>player and team value]
  E --> H[web/<br>JavaScript inference]
```

Safeguards against fooling myself:

- Labels count only goals **after** the current action, in the same half.
- Fields that reveal the future, such as "this pass was an assist", are never read.
- Splits are by match, plus whole tournaments held out.
- Goals found in the parsed data equal the official score in all 3,961 matches.
- Tests prove that changing future actions cannot change an earlier prediction, and that swapping the teams swaps the outputs.
- The JavaScript model is tested against PyTorch.

## Run it

```bash
pip install -e ".[dev]"
pytest                                   # under a minute
python -m http.server -d web             # demo at http://localhost:8000
./run_all.sh                             # rebuild everything: about 4 hours on 2 CPU cores, no GPU
```

`requirements-lock.txt` has the exact versions used. The trained models are in `models/`. Match data is downloaded, not stored here.

## Limits

The model sees only the ball, not the other 21 players, so it cannot tell a safe pass from a risky one with the same start and end. The better-label result uses StatsBomb's own xG, whose training data is not public. More in the [model card](docs/MODEL_CARD.md).

## Credits

<img src="web/statsbomb.png" alt="StatsBomb" width="220">

Data: [StatsBomb Open Data](https://github.com/statsbomb/open-data). The action-value idea follows VAEP (Decroos et al., 2019). 

Code is MIT licensed. No match data is included here: StatsBomb's [user agreement](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf) does not allow redistributing it or using it, or analysis derived from it, commercially. The trained models and results come from that data, so treat them as non-commercial too.
