"""Fit the logistic xG model on real cached StatsBomb shots (manual check script)."""

import json
from pathlib import Path

import numpy as np

from touchline.experiments.match_bootstrap import loss_interval_audit, split_by_match
from touchline.models.calibration import brier_score, log_loss
from touchline.models.xg_logistic import LogisticXG
from touchline.pipeline.statsbomb_pipeline import build_from_cache


def main() -> None:
    res = build_from_cache(
        Path("data/raw/cache"), 11, 90, "LALIGA", "2020-2021", max_matches=5
    )
    print("coverage", res.coverage.report())
    print("n_real_shots", res.n_shots)
    x, y = res.features, res.labels
    training, test = split_by_match(res.match_ids)
    m = LogisticXG(epochs=400).fit(x[training], y[training])
    p = m.predict_proba(x[test])
    base = np.full(len(test), y[training].mean())
    print("real xG log loss", round(log_loss(y[test], p), 4),
          "base", round(log_loss(y[test], base), 4))
    print("real xG brier", round(brier_score(y[test], p), 4))
    print("mean predicted xG", round(float(p.mean()), 4),
          "actual goal rate", round(float(y[test].mean()), 4))
    print("held-out uncertainty", json.dumps(loss_interval_audit(y[test], p, res.match_ids[test])))


if __name__ == "__main__":
    main()
