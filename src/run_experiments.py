"""Run all detectors across context sizes and datasets."""

from pathlib import Path

import pandas as pd

from baseline_detector import calculate_anomaly_scores, calculate_manual_roc_auc
from few_shot_detector import calculate_few_shot_scores
from load_data import load_demo_dataset
from zero_shot_detector import calculate_zero_shot_scores
from graph_features import add_graph_features


def load_nodes(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def run_for_dataset(name: str, nodes: pd.DataFrame, edges: pd.DataFrame, context_sizes: list[int]) -> list[dict]:
    graph = __import__("networkx").Graph()
    graph.add_nodes_from(nodes["node_id"].tolist())
    graph.add_edges_from(edges[["src", "dst"]].itertuples(index=False, name=None))
    nodes = add_graph_features(graph, nodes)
    rows = []
    for context_size in context_sizes:
        methods = {
            "Baseline": (calculate_anomaly_scores(nodes), "anomaly_score"),
            "Few-shot": (*calculate_few_shot_scores(nodes, context_size),),
            "Zero-shot": (*calculate_zero_shot_scores(nodes, context_size),),
        }
        for method, result in methods.items():
            scores = result[0]
            score_column = {"Baseline": "anomaly_score", "Few-shot": "few_shot_score", "Zero-shot": "zero_shot_score"}[method]
            ranked = scores.sort_values(score_column, ascending=False).head(10)
            tp = int(ranked["label"].sum())
            positives = int(scores["label"].sum())
            precision = tp / 10
            recall = tp / positives if positives else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            auc = calculate_manual_roc_auc(scores["label"].to_numpy(), scores[score_column].to_numpy())
            rows.append({"dataset": name, "method": method, "context_size": context_size, "top_k": 10, "precision": precision, "recall": recall, "f1_score": f1, "roc_auc": auc})
    return rows


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    demo_graph, demo_nodes = load_demo_dataset(root / "data" / "raw")
    demo_edges = pd.DataFrame(list(demo_graph.edges()), columns=["src", "dst"])
    rows = run_for_dataset("Synthetic demo", demo_nodes, demo_edges, [3, 5, 10, 15])
    public_nodes_path = root / "data" / "public" / "tolokers_nodes.csv"
    if public_nodes_path.exists():
        public_edges = pd.read_csv(root / "data" / "public" / "tolokers_edges.csv")
        rows.extend(run_for_dataset("Tolokers public sample", load_nodes(public_nodes_path), public_edges, [3, 5, 10, 15]))
    else:
        print("Public dataset not found; run python src/prepare_public_dataset.py first.")
    output = root / "results" / "experiments"
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "context_size_comparison.csv", index=False)
    print(f"Saved experiment table to {output / 'context_size_comparison.csv'}")


if __name__ == "__main__":
    main()
