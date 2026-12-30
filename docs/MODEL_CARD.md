# Model card: Next Ten

**Models.** `models/gbdt_xg_*.txt` (gradient boosting, the most accurate, used for ratings) and `models/nextten.pt` (causal transformer, used in the browser demo).

**Output.** After each on-ball action, the chance that each team scores within the next ten on-ball actions of the same half.

**Inputs.** Action type, start and end position, success, body part, pressure, time since the last action, clock and score. No player or team identity.

**Training data.** 2,956 matches from StatsBomb Open Data, with 290 more for validation. Men's and women's football, mostly European leagues.

**Good for.** Football analysis, content and teaching.

**Not for.** Betting, or transfer and contract decisions about real people. Ratings carry real uncertainty: odd and even matches agree at about r = 0.67, or 0.53 within a position.

**Known limits**

- It sees only the ball, not where the other 21 players are.
- Ratings favour players in roles that move the ball toward goal. Defending without touching the ball is invisible.
- Men's league data is concentrated in 2015/16, and every other La Liga season here covers only Barcelona matches.
- Shots are left out of player ratings, so finishing is not rated.
- The shot-quality label comes from StatsBomb's own xG model, whose training data is not public.
