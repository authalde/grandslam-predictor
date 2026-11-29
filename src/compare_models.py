"""Compare model families on the same split: logistic regression, gradient boosting, MLP, and ensembles.
Model choice is judged on validation (2020-22); test (2023+) is reported for reference only.
Usage: compare_models.py [--no-challenger]"""
import sys
sys.path.insert(0, "src")
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

import train
from features import FEATURES, build, load, tour_level


def mirrored(X, y):
    """Add the swapped-players copy of every row so tree/linear models learn the symmetry."""
    Xm = X.copy(); Xm[:, train.SIGNED] *= -1
    return np.vstack([X, Xm]), np.concatenate([y, 1 - y])


def symmetric_proba(clf, X):
    Xm = X.copy(); Xm[:, train.SIGNED] *= -1
    return (clf.predict_proba(X)[:, 1] + 1 - clf.predict_proba(Xm)[:, 1]) / 2


def main():
    df = tour_level(build(load(include_challenger="--no-challenger" not in sys.argv)))
    tr = df[(df.Date < train.TRAIN_END) & (df.Date >= "2003-01-01")]
    va = df[(df.Date >= train.TRAIN_END) & (df.Date < train.VAL_END)]
    te = df[df.Date >= train.VAL_END]
    sd = (tr[FEATURES].std() + 1e-9).values
    z = lambda a: (a[FEATURES].values / sd).astype(np.float32)
    Xtr, ytr = mirrored(z(tr), tr.y.values)
    pred = {}
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(Xtr, ytr)
    pred["logistic"] = {k: symmetric_proba(lr, z(a)) for k, a in (("va", va), ("te", te))}
    for iters in (150, 400):
        gb = HistGradientBoostingClassifier(max_iter=iters, learning_rate=0.05, max_leaf_nodes=15,
                                            l2_regularization=1.0, early_stopping=False, random_state=0).fit(Xtr, ytr)
        pred[f"boosting-{iters}"] = {k: symmetric_proba(gb, z(a)) for k, a in (("va", va), ("te", te))}
    ms = [train.fit(z(tr), tr.y.values, z(va), va.y.values, seed=s) for s in range(5)]
    pred["mlp"] = {k: np.mean([train.predict(m, z(a)) for m in ms], axis=0) for k, a in (("va", va), ("te", te))}
    best_gb = min((k for k in pred if k.startswith("boosting")), key=lambda k: log_loss(va.y, pred[k]["va"]))
    pred[f"mlp+{best_gb}"] = {k: (pred["mlp"][k] + pred[best_gb][k]) / 2 for k in ("va", "te")}
    sets = {"val": (va, "va"), "test": (te, "te")}
    print(f"{'model':22s}" + "".join(f"{n + ' ' + g:>16s}" for n in sets for g in ("all", "GS")) + "   (logloss / acc)")
    for name, p in pred.items():
        cells = []
        for _, (a, k) in sets.items():
            gs = (a.Series == "Grand Slam").values
            for mask in (np.ones(len(a), bool), gs):
                cells.append(f"{log_loss(a.y[mask], p[k][mask]):.4f}/{accuracy_score(a.y[mask], p[k][mask] > .5):.3f}")
        print(f"{name:22s}" + "".join(f"{c:>16s}" for c in cells))


if __name__ == "__main__":
    main()
