# grandslam-predictor

Predicting the men's Grand Slam winner: a neural network estimates match win probabilities, and a Monte Carlo simulation plays out the draw many times.

## Approach
1. **Match model** (`src/train.py`, PyTorch): antisymmetric MLP. Features use only data available *before* the match: Elo (static, dynamic-K, per surface), ATP rank/points, recent and surface form, head-to-head, rest days, age/height/handedness, rolling serve/return point win rates. Train 2003-2019, validation 2020-2022, test 2023+. Walkovers are excluded.
2. **Tournament simulation** (`src/simulate.py`): the draw is reconstructed from the results as a tree, 20,000 Monte Carlo simulations per tournament.

## Results (test 2023+)
| Match level, Grand Slams (n=2021) | Log loss | Accuracy |
|---|---|---|
| NN | 0.544 | 72.3% |
| Elo | 0.561 | 69.9% |
| ATP rank | 0.585 | 68.7% |

All matches (n=11,743): NN 0.611, Elo 0.632, rank 0.662 log loss.

Feature ablation on validation (2020-22, all matches, log loss): all features 0.6002; without age/height/handedness 0.6069; without serve stats 0.6007; neither 0.6087. Age/height/handedness account for the gain, serve statistics add almost nothing.

Backtest over 16 Grand Slams (2023-2026): the winner is always in the top 5, on average ranked 1.7 (NN) vs. 1.8 (Elo). Plain Elo still has a better log score for the tournament winner (1.34 vs. 1.39). With only 16 tournaments, this is statistically thin.

## Data
Not in the repo (`data/raw/` is ignored). The pipeline reads Sackmann-format ATP tour-level match files, one CSV per year (`data/raw/tml-data/2000.csv` ... `2026.csv`), from the Tennis Mastery Lab dataset. The format derives from Jeff Sackmann's tennis_atp data (CC BY-NC-SA 4.0: non-commercial use, attribution required).

## Usage
```
python -m venv .venv && .venv/bin/pip install pandas numpy torch scikit-learn
.venv/bin/python src/train.py
.venv/bin/python src/simulate.py
.venv/bin/python src/predict.py "Sinner" "Alcaraz" --surface Clay --best-of 5   # single match
```

## Open items
- Predicting upcoming tournaments requires the draw, which is only available shortly before the start.
- `match_num` does not reliably encode bracket positions (about 30% of Grand Slams deviate from the standard layout), so the draw is rebuilt from results. A future draw would need to be supplied explicitly.
