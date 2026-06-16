"""Supervised ML layer for EV / PV detection.

A thin supervised counterpart to the heuristic ``analytics.core.ev_pv``
detector: the same per-meter signals are turned into a feature vector
(:mod:`analytics.ml.features`), a classifier is trained on the *free*
``device_type`` ground truth (:mod:`analytics.ml.train_ev_pv`), registered to
the Unity Catalog Model Registry, and scored in batch by
``analytics.jobs.gold_ev_pv_predictions``.

The feature math is pure numpy/pandas (no Spark, no MLflow) so it is shared
verbatim between training and inference and is unit-testable on a laptop.
"""

from __future__ import annotations
