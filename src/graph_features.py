"""Create graph-derived node features used by the simplified detectors."""

import networkx as nx
import numpy as np
import pandas as pd


def add_graph_features(graph: nx.Graph, nodes: pd.DataFrame) -> pd.DataFrame:
    """Add degree and neighbour-feature statistics without using labels."""

    result = nodes.copy()
    feature_columns = [
        column for column in result.columns
        if column.startswith("feature_") or column.startswith("feat_")
    ]
    values = result.set_index("node_id")[feature_columns].to_dict("index")
    degrees = dict(graph.degree)
    neighbour_means = {}

    for node in result["node_id"]:
        neighbour_values = [values[n] for n in graph.neighbors(node) if n in values]
        if neighbour_values:
            neighbour_means[node] = float(np.mean(list(neighbour_values[0].values()))) if len(neighbour_values) == 1 else float(np.mean([np.mean(list(row.values())) for row in neighbour_values]))
        else:
            neighbour_means[node] = 0.0

    result["feature_graph_degree"] = result["node_id"].map(degrees).fillna(0).astype(float)
    result["feature_neighbor_mean"] = result["node_id"].map(neighbour_means).fillna(0.0)
    return result
