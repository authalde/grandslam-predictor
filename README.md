# grandslam-predictor

Predicting the men's Grand Slam winner: a neural network estimates match win probabilities, and a Monte Carlo simulation plays out the draw many times.

## Approach
1. **Match model** (`src/train.py`, PyTorch): antisymmetric MLP, ensemble of 5 seeds (trained on GPU if available). Features use only data available *before* the match: Elo (static, dynamic-K, per surface), ATP rank/points, recent and surface form, head-to-head, rest days, age/height/handedness, rolling serve/return point win rates, retirement history, Grand Slam experience, seed/entry (wildcard, qualifier) and home advantage. Challenger matches feed the player state (Elo, form, rest days) but are not train/test rows. Train 2003-2019, validation 2020-2022, test 2023+. Walkovers are excluded.
2. **Tournament simulation** (`src/simulate.py`): the draw is reconstructed from the results as a tree, 20,000 Monte Carlo simulations per tournament.
3. **Model comparison** (`src/compare_models.py`): logistic regression, gradient boosting, MLP and MLP+boosting on the same split, with or without Challenger data (`--no-challenger`). The MLP is best or tied on every metric.
4. **Walk-forward backtest** (`src/walkforward.py`, 2010-2026): for each year, retrain on earlier data and predict that year. Results are in `data/walkforward_*.csv`.
5. **Single-match prediction** (`src/predict.py`): win probability for any two players, see Usage.

## Results
Test 2023+:

| Match level, Grand Slams (n=2021) | Log loss | Accuracy |
|---|---|---|
| NN | 0.5365 | 72.5% |
| Elo | 0.5561 | 70.9% |
| ATP rank | 0.5849 | 68.7% |

All matches (n=11,743): NN 0.6044, Elo 0.6241, rank 0.6620 log loss.

Challenger data in the player state improves every model by about 0.005-0.007 log loss (MLP, all matches: 0.6044 with vs. 0.6099 without).

Walk-forward 2010-2026: the NN beats Elo on Grand Slam match log loss in all 17 years (mean 0.5096 vs. 0.5293). Over 67 Grand Slams the NN assigns the winner a mean log score of 1.426 (Elo 1.535, rank 1.770), picks the winner first in 49% of tournaments (Elo 46%, rank 42%), and has the winner in its top 5 in 94% (same as Elo).

Backtest over the 16 Grand Slams of 2023-2026 (model trained up to 2019): the winner is always in the top 5, on average ranked 1.7 (NN) vs. 1.8 (Elo). Plain Elo has the better log score for the tournament winner here (1.33 vs. 1.38). With only 16 tournaments, this is statistically thin; the 67-tournament walk-forward is the more reliable comparison.

Feature ablation (validation 2020-22, all matches, log loss, measured on an earlier feature set): all features 0.6002; without age/height/handedness 0.6069; without serve stats 0.6007; neither 0.6087. Age/height/handedness account for the gain, serve statistics add almost nothing. `src/importance.py` computes permutation importance for the current features.

## Data
Not in the repo (`data/raw/` is ignored). The pipeline reads Sackmann-format ATP tour-level match files, one CSV per year (`data/raw/tml-data/2000.csv` ... `2026.csv`) plus the matching `20??_challenger.csv` files, from the Tennis Mastery Lab dataset. The format derives from Jeff Sackmann's tennis_atp data (CC BY-NC-SA 4.0: non-commercial use, attribution required).

## Usage
```
python -m venv .venv && .venv/bin/pip install pandas numpy torch scikit-learn
.venv/bin/python src/train.py
.venv/bin/python src/simulate.py
.venv/bin/python src/compare_models.py [--no-challenger]
.venv/bin/python src/walkforward.py
```

Predict a single match (needs `data/match_models.pt` from `train.py`):
```
.venv/bin/python src/predict.py "Sinner" "Alcaraz" --surface Clay --best-of 5
```
Options: `--surface` (Hard/Clay/Grass, default Hard), `--best-of` (3/5, default 3), `--date` (default today), `--rank-a/-b` and `--points-a/-b` to override stale rankings. Names are case-insensitive substrings; if ambiguous the most recently active player is used. Seed, wildcard, qualifier and home advantage are treated as neutral. The output shows the NN probability next to plain Elo.

## Open items
- **Score prediction:** predict sets and games per set, not just the winner. Idea: a set model from serve/return point win rates (`spw`/`rpw`) and a Markov chain over games, sets and tiebreaks, giving e.g. "3:1 with 31%", expected number of games and tiebreak probability.
- **Calibration check:** reliability diagram to verify that predicted probabilities match observed frequencies; Platt scaling if they do not.
- **Betting odds as a benchmark:** compare against historical bookmaker odds, the hardest test of whether the model adds anything. Depends on finding a data source.
- **Uncertainty in `predict.py`:** show the spread of the 5 ensemble members as an interval, e.g. "47% (42-52%)".
- **Per-match explanation:** which features drove a given prediction (permutation or SHAP for a single match), building on `importance.py`.
- **Women's tour:** the `20??_wta.csv` files are already in the data folder; most of the pipeline should carry over.
- **Web interface:** two dropdowns and a bar chart instead of the command line.
- **Live updates:** script that pulls new results and retrains after each match day.
- **Upcoming tournaments:** predicting them requires the draw, which is only available shortly before the start. Idea: let `simulate.py` read a supplied draw (CSV or list) to give title odds before a Slam.
- `match_num` does not reliably encode bracket positions (about 30% of Grand Slams deviate from the standard layout), so the draw is rebuilt from results. A future draw would need to be supplied explicitly.
