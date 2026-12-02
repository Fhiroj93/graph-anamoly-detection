"""Download and prepare the public Tolokers graph anomaly dataset.

Source: https://huggingface.co/datasets/JaySuryavanshi/graph-anomaly-tolokers
The dataset card reports 11,758 nodes, 10 features, 519,000 edges, and
adjudicated anomaly labels. We keep a reproducible 3,000-node stratified
sample for a fast classroom experiment.
"""

from pathlib import Path

import networkx as nx
import pandas as pd


DATA_URL = "https://huggingface.co/datasets/JaySuryavanshi/graph-anomaly-tolokers/resolve/main/nodes.parquet?download=true"
EDGES_URL = "https://huggingface.co/datasets/JaySuryavanshi/graph-anomaly-tolokers/resolve/main/edges.parquet?download=true"


def prepare(output_dir: str | Path, sample_size: int = 3000, seed: int = 42) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    nodes = pd.read_parquet(DATA_URL)
    edges = pd.read_parquet(EDGES_URL)

    anomalies = nodes[nodes["label"] == 1]
    normal_count = min(sample_size - len(anomalies), int((nodes["label"] == 0).sum()))
    normal = nodes[nodes["label"] == 0].sample(n=normal_count, random_state=seed)
    selected = pd.concat([anomalies, normal], ignore_index=True).sort_values("node_id")
    selected_ids = set(selected["node_id"].tolist())
    selected_edges = edges[
        edges["src"].isin(selected_ids) & edges["dst"].isin(selected_ids)
    ].copy()

    # Reindex to compact IDs and add degree as a graph feature.
    id_map = {old: new for new, old in enumerate(selected["node_id"].tolist())}
    selected["node_id"] = selected["node_id"].map(id_map)
    selected_edges["src"] = selected_edges["src"].map(id_map)
    selected_edges["dst"] = selected_edges["dst"].map(id_map)
    graph = nx.Graph()
    graph.add_nodes_from(selected["node_id"].tolist())
    graph.add_edges_from(selected_edges[["src", "dst"]].itertuples(index=False, name=None))
    selected["degree"] = selected["node_id"].map(dict(graph.degree)).fillna(0).astype(int)

    selected.to_csv(output / "tolokers_nodes.csv", index=False)
    selected_edges.to_csv(output / "tolokers_edges.csv", index=False)
    (output / "README.txt").write_text(
        "Public dataset: Tolokers graph anomaly detection dataset\n"
        "Source: https://huggingface.co/datasets/JaySuryavanshi/graph-anomaly-tolokers\n"
        f"Sampled nodes: {len(selected)}\n"
        f"Sampled anomalies: {int(selected['label'].sum())}\n"
        f"Induced edges: {len(selected_edges)}\n",
        encoding="utf-8",
    )
    print(f"Saved {len(selected)} public nodes and {len(selected_edges)} induced edges to {output}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    prepare(project_root / "data" / "public")
