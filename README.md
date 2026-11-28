# grandslam-predictor

Predicting the men's Grand Slam winner: a neural network estimates match win probabilities, and a Monte Carlo simulation plays out the draw many times.

## Approach
1. **Match model** (`src/train.py`, PyTorch): antisymmetric MLP. Features use only data available *before* the match (Elo, surface Elo, ATP rank/points, form, head-to-head). Train 2003–2019, validation 2020–2022, test 2023+.
2. **Tournament simulation** (`src/simulate.py`): the draw is reconstructed from match data as a tree, 20,000 simulations per tournament.

## Results (test 2023+)
| Match level, Grand Slams (n=1943) | Log loss | Accuracy |
|---|---|---|
| NN | 0.548 | 71.5% |
| Elo | 0.556 | 70.9% |
| ATP rank | 0.583 | 68.8% |

Across all matches, betting odds beat the network (0.589 vs. 0.615 log loss).

Backtest over 16 Grand Slams (2023–2026): the winner is always in the top 5, on average ranked 1.9 (NN) vs. 1.7 (Elo). On the log score of the tournament winner, plain Elo beats the NN (1.27 vs. 1.37). With only 16 tournaments, this is statistically thin.

## Data
Not in the repo (`data/raw/` is ignored). Source: Kaggle `dissfya/atp-tennis-2000-2023daily-pull`:
```
curl -L -o data/atp_tennis.zip https://www.kaggle.com/api/v1/datasets/download/dissfya/atp-tennis-2000-2023daily-pull
unzip data/atp_tennis.zip -d data/raw/atp_tennis
```

## Usage
```
python -m venv .venv && .venv/bin/pip install pandas numpy torch scikit-learn
.venv/bin/python src/train.py
.venv/bin/python src/simulate.py
```

## Open items
- Predicting upcoming tournaments requires the draw, which is only available shortly before the start.
- The dataset contains no walkover matches; the draw reconstruction treats them as byes.
