# grandslam-predictor

Vorhersage des Grand-Slam-Siegers (Herren): ein neuronales Netz schätzt Matchgewinn-Wahrscheinlichkeiten, eine Monte-Carlo-Simulation spielt das Draw tausendfach durch.

## Ansatz
1. **Matchmodell** (`src/train.py`, PyTorch): antisymmetrisches MLP, Features nur aus Daten *vor* dem Match (Elo, Belag-Elo, ATP-Rang/-Punkte, Form, Head-to-Head). Train 2003–2019, Validierung 2020–2022, Test 2023+.
2. **Turniersimulation** (`src/simulate.py`): Draw wird aus den Matchdaten als Baum rekonstruiert, 20 000 Simulationen pro Turnier.

## Ergebnisse (Test 2023+)
| Matchebene, Grand Slams (n=1943) | Log-Loss | Accuracy |
|---|---|---|
| NN | 0.548 | 71.5 % |
| Elo | 0.556 | 70.9 % |
| ATP-Rang | 0.583 | 68.8 % |

Auf allen Matches schlagen die Wettquoten das Netz (0.589 vs. 0.615 Log-Loss).

Backtest über 16 Grand Slams (2023–2026): Der Sieger liegt immer in den Top 5, im Mittel auf Rang 1.9 (NN) bzw. 1.7 (Elo). Beim Log-Score des Turniersiegers ist reines Elo besser als das NN (1.27 vs. 1.37). Mit nur 16 Turnieren ist das statistisch dünn.

## Daten
Nicht im Repo (`data/raw/` ist ignoriert). Quelle: Kaggle `dissfya/atp-tennis-2000-2023daily-pull`:
```
curl -L -o data/atp_tennis.zip https://www.kaggle.com/api/v1/datasets/download/dissfya/atp-tennis-2000-2023daily-pull
unzip data/atp_tennis.zip -d data/raw/atp_tennis
```

## Nutzung
```
python -m venv .venv && .venv/bin/pip install pandas numpy torch scikit-learn
.venv/bin/python src/train.py
.venv/bin/python src/simulate.py
```

## Offen
- Vorhersage kommender Turniere braucht das Draw (erst kurz vor Turnierstart verfügbar).
- Datensatz enthält keine Walkover-Matches; Draw-Rekonstruktion behandelt sie als Freilos.
