"""Grid-topology drill-down helpers — pure pandas.

Power the Grid Topology deep-dive explorer: roll the ``gold_grid_topology``
rows up into feeder/cluster summaries and slice meter-level detail for a chosen
cluster. View-agnostic so they are unit-testable.
"""

from __future__ import annotations

import pandas as pd


def feeder_summary(topology: pd.DataFrame) -> pd.DataFrame:
    """One row per feeder: cluster count, meter count, mean purity, agreement.

    A feeder is parsed from the ``inferred_cluster_id`` (``<feeder>-<n>``).
    """
    if topology.empty:
        return pd.DataFrame(
            columns=[
                "feeder_id",
                "n_clusters",
                "n_meters",
                "mean_purity",
                "agreement_rate",
            ]
        )
    df = topology.copy()
    df["feeder_id"] = df["inferred_cluster_id"].str.rsplit("-", n=1).str[0]
    grp = df.groupby("feeder_id")
    out = grp.agg(
        n_clusters=("inferred_cluster_id", "nunique"),
        n_meters=("meter_id", "nunique"),
        mean_purity=("cluster_purity", "mean"),
        agreement_rate=("agrees_with_declared", lambda s: float(s.mean())),
    ).reset_index()
    return out.sort_values("n_meters", ascending=False).reset_index(drop=True)


def cluster_summary(
    topology: pd.DataFrame, feeder_id: str | None = None
) -> pd.DataFrame:
    """One row per inferred cluster, optionally filtered to a feeder."""
    if topology.empty:
        return pd.DataFrame(
            columns=[
                "inferred_cluster_id",
                "cluster_size",
                "dominant_transformer_id",
                "cluster_purity",
                "n_declared_transformers",
            ]
        )
    df = topology.copy()
    if feeder_id is not None:
        df = df[df["inferred_cluster_id"].str.rsplit("-", n=1).str[0] == feeder_id]
    grp = df.groupby("inferred_cluster_id")
    out = grp.agg(
        cluster_size=("cluster_size", "first"),
        dominant_transformer_id=("dominant_transformer_id", "first"),
        cluster_purity=("cluster_purity", "first"),
        n_declared_transformers=("declared_transformer_id", "nunique"),
    ).reset_index()
    return out.sort_values("cluster_size", ascending=False).reset_index(drop=True)


def cluster_members(topology: pd.DataFrame, cluster_id: str) -> pd.DataFrame:
    """Meter-level rows for one inferred cluster (the deepest drill level)."""
    if topology.empty:
        return topology
    members = topology[topology["inferred_cluster_id"] == cluster_id]
    return members.sort_values("agrees_with_declared").reset_index(drop=True)


def topology_agreement(topology: pd.DataFrame) -> dict[str, float]:
    """Headline agreement metrics for the deep-dive KPI strip."""
    if topology.empty:
        return {
            "n_meters": 0,
            "n_clusters": 0,
            "agreement_rate": 0.0,
            "mean_purity": 0.0,
        }
    return {
        "n_meters": int(topology["meter_id"].nunique()),
        "n_clusters": int(topology["inferred_cluster_id"].nunique()),
        "agreement_rate": float(topology["agrees_with_declared"].mean()),
        "mean_purity": float(topology["cluster_purity"].mean()),
    }
