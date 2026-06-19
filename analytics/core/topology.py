"""Grid Topology Mapping (CONTRACT.md §5 use-case 4 -- the deep-dive).

Infer which meters share a transformer purely from how their voltage time
series move together. Meters fed from the same transformer/secondary see a
common voltage component (the shared upstream source impedance and tap), so
their per-interval voltages are more correlated with each other than with
meters on a different transformer.

Pipeline (all pure numpy/pandas, no sklearn):

1. Pivot Silver into a meter x timestamp voltage matrix on the common time grid.
2. Compute the pairwise Pearson correlation of meters' voltage series.
3. Build a graph linking meter pairs whose correlation exceeds a threshold and
   take connected components as the inferred clusters.
4. Confirm against the declared ``transformer_id``: for each inferred cluster,
   the dominant declared transformer and the purity (fraction of the cluster on
   it); per meter, whether the inference agrees with its declared transformer.

This confirms/repairs topology records and surfaces meters whose measured
behaviour disagrees with their declared transformer.

NOTE ON SIGNAL: the current generator draws each meter's base voltage
independently, so on *generated* data the cross-meter voltage correlation is
weak and clusters will be dominated by noise. The algorithm is correct and is
validated here on deterministic fixtures with a real shared component; see
``analytics/README.md`` for the generator enhancement that would inject a
per-transformer common-mode voltage so this use-case has live signal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

# Two meters are linked when their voltage-series correlation exceeds this.
DEFAULT_CORR_THRESHOLD = 0.7
# A meter needs at least this many overlapping intervals with another to be
# eligible for a correlation edge.
MIN_OVERLAP = 6
# Upper bound on the number of meters fed into a single voltage-correlation
# matrix. The correlation is O(meters^2), so an unbounded group is quadratically
# expensive; a feeder with more meters than this is deterministically split into
# sub-batches of at most this size (see :func:`map_topology_bounded`). 2000 keeps
# each matrix at ~4M pairs, matching the CONTRACT spec ("groups of 2000 meters").
DEFAULT_MAX_GROUP_METERS = 2000

GOLD_GRID_TOPOLOGY_COLUMNS: tuple[str, ...] = (
    "meter_id",
    "feeder_id",
    "declared_transformer_id",
    "inferred_cluster_id",
    "cluster_size",
    "dominant_transformer_id",
    "cluster_purity",
    "agrees_with_declared",
)


@dataclass(frozen=True)
class TopologyClustering:
    """Result of a voltage-correlation clustering run."""

    meter_ids: list[str]
    # cluster label per meter (same order as meter_ids)
    labels: npt.NDArray[np.int_]
    corr: npt.NDArray[np.float64]


def voltage_matrix(silver_interval: pd.DataFrame) -> tuple[list[str], npt.NDArray[np.float64]]:
    """Pivot Silver into a (meter x timestamp) voltage matrix.

    Returns the meter ids (row order) and the matrix of ``voltage_v_avg`` with
    NaNs where a meter has no read at a timestamp. Columns are the sorted union
    of event timestamps.
    """
    pivot = silver_interval.pivot_table(
        index="meter_id",
        columns="event_ts",
        values="voltage_v_avg",
        aggfunc="mean",
    ).sort_index()
    return list(pivot.index.astype(str)), pivot.to_numpy(dtype=np.float64)


def pairwise_correlation(matrix: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Pairwise Pearson correlation of rows, tolerant of NaNs.

    Each pair is correlated over only the timestamps both meters observed; a
    pair with fewer than :data:`MIN_OVERLAP` shared points (or zero variance on
    either side) gets correlation 0. The diagonal is 1.
    """
    n = matrix.shape[0]
    corr = np.eye(n, dtype=np.float64)
    for a in range(n):
        for b in range(a + 1, n):
            mask = np.isfinite(matrix[a]) & np.isfinite(matrix[b])
            if int(np.sum(mask)) < MIN_OVERLAP:
                continue
            xa = matrix[a, mask]
            xb = matrix[b, mask]
            if np.std(xa) <= 0.0 or np.std(xb) <= 0.0:
                continue
            c = float(np.corrcoef(xa, xb)[0, 1])
            if not np.isfinite(c):
                c = 0.0
            corr[a, b] = corr[b, a] = c
    return corr


def _connected_components(corr: npt.NDArray[np.float64], threshold: float) -> npt.NDArray[np.int_]:
    """Label connected components of the graph linking corr >= threshold.

    Plain iterative DFS over the adjacency implied by the thresholded
    correlation matrix -- deterministic, no external graph library.
    """
    n = corr.shape[0]
    labels = np.full(n, -1, dtype=np.int_)
    adj = corr >= threshold
    cluster = 0
    for start in range(n):
        if labels[start] != -1:
            continue
        stack = [start]
        labels[start] = cluster
        while stack:
            node = stack.pop()
            neighbours = np.nonzero(adj[node])[0]
            for nb in neighbours:
                if labels[nb] == -1:
                    labels[nb] = cluster
                    stack.append(int(nb))
        cluster += 1
    return labels


def cluster_by_voltage_correlation(
    silver_interval: pd.DataFrame,
    *,
    corr_threshold: float = DEFAULT_CORR_THRESHOLD,
) -> TopologyClustering:
    """Cluster meters by voltage-series correlation (connected components)."""
    meter_ids, matrix = voltage_matrix(silver_interval)
    if not meter_ids:
        return TopologyClustering([], np.array([], dtype=np.int_), np.empty((0, 0)))
    corr = pairwise_correlation(matrix)
    labels = _connected_components(corr, corr_threshold)
    return TopologyClustering(meter_ids=meter_ids, labels=labels, corr=corr)


def map_topology(
    silver_interval: pd.DataFrame,
    *,
    corr_threshold: float = DEFAULT_CORR_THRESHOLD,
) -> pd.DataFrame:
    """Infer shared-transformer clusters and confirm vs declared topology.

    Returns the ``gold_grid_topology`` payload: one row per meter with its
    declared transformer, inferred cluster, the cluster's dominant declared
    transformer + purity, and whether the inference agrees with the declaration.
    """
    cols = list(GOLD_GRID_TOPOLOGY_COLUMNS)
    if silver_interval.empty:
        return pd.DataFrame(columns=cols)

    clustering = cluster_by_voltage_correlation(silver_interval, corr_threshold=corr_threshold)
    declared = silver_interval.groupby("meter_id")["transformer_id"].first().astype(str).to_dict()
    feeder = silver_interval.groupby("meter_id")["feeder_id"].first().astype(str).to_dict()

    out = pd.DataFrame(
        {
            "meter_id": clustering.meter_ids,
            "inferred_cluster_id": clustering.labels,
        }
    )
    out["feeder_id"] = out["meter_id"].map(feeder)
    out["declared_transformer_id"] = out["meter_id"].map(declared)

    # Per cluster: size, dominant declared transformer, and purity.
    cluster_size = out.groupby("inferred_cluster_id")["meter_id"].transform("size")
    out["cluster_size"] = cluster_size

    # Cluster id may be an int (this function) or a feeder-namespaced string
    # (the by-feeder job wrapper), so key the lookups by the label as-is.
    dominant: dict[Any, str] = {}
    purity: dict[Any, float] = {}
    for cid, grp in out.groupby("inferred_cluster_id"):
        counts = grp["declared_transformer_id"].value_counts()
        dominant[cid] = str(counts.index[0])
        purity[cid] = float(counts.iloc[0] / len(grp))
    out["dominant_transformer_id"] = out["inferred_cluster_id"].map(dominant)
    out["cluster_purity"] = out["inferred_cluster_id"].map(purity)
    out["agrees_with_declared"] = out["declared_transformer_id"] == out["dominant_transformer_id"]

    return out[cols]


def chunk_meter_ids(meter_ids: list[str], max_group_meters: int) -> list[list[str]]:
    """Split meter ids into deterministic sub-batches of at most ``max_group_meters``.

    Meters are sorted first so the chunking is a pure function of the id set
    (independent of input row order), which keeps the bounded clustering
    reproducible. A non-positive ``max_group_meters`` disables sub-batching
    (everything in one chunk).
    """
    ordered = sorted(set(meter_ids))
    if max_group_meters <= 0 or len(ordered) <= max_group_meters:
        return [ordered] if ordered else []
    return [ordered[i : i + max_group_meters] for i in range(0, len(ordered), max_group_meters)]


def map_topology_bounded(
    silver_interval: pd.DataFrame,
    *,
    corr_threshold: float = DEFAULT_CORR_THRESHOLD,
    max_group_meters: int = DEFAULT_MAX_GROUP_METERS,
) -> pd.DataFrame:
    """:func:`map_topology` with the correlation work bounded per sub-batch.

    Transformer membership is only resolved among meters that already share a
    (globally-unique) feeder, but a feeder can still hold far more meters than is
    tractable for a single O(n^2) correlation matrix. This splits the feeder's
    meters into sub-batches of at most ``max_group_meters`` (via
    :func:`chunk_meter_ids`), runs the clusterer per sub-batch, and namespaces the
    inferred cluster id with the sub-batch index so ids stay distinct across
    chunks. Each correlation matrix is therefore at most
    ``max_group_meters x max_group_meters`` regardless of feeder size.

    Output columns are exactly :data:`GOLD_GRID_TOPOLOGY_COLUMNS`, unchanged from
    :func:`map_topology`. When a feeder fits in a single sub-batch the per-meter
    rows are identical to :func:`map_topology` apart from the ``c0-`` cluster-id
    prefix.
    """
    cols = list(GOLD_GRID_TOPOLOGY_COLUMNS)
    if silver_interval.empty:
        return pd.DataFrame(columns=cols)

    chunks = chunk_meter_ids(list(silver_interval["meter_id"].astype(str)), max_group_meters)
    parts: list[pd.DataFrame] = []
    for chunk_idx, chunk in enumerate(chunks):
        sub = silver_interval[silver_interval["meter_id"].astype(str).isin(chunk)]
        mapped = map_topology(sub, corr_threshold=corr_threshold)
        mapped["inferred_cluster_id"] = (
            "c" + str(chunk_idx) + "-" + mapped["inferred_cluster_id"].astype(str)
        )
        parts.append(mapped)
    return pd.concat(parts, ignore_index=True)[cols]
