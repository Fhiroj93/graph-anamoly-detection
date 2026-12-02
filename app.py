"""On-demand Streamlit dashboard for graph anomaly detection."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from baseline_detector import calculate_anomaly_scores, calculate_manual_roc_auc
from few_shot_detector import calculate_few_shot_scores
from load_data import load_demo_dataset
from zero_shot_detector import calculate_zero_shot_scores

st.set_page_config(page_title="Graph Anomaly Detection", page_icon="🔎", layout="wide")


@st.cache_data
def load_graph_data():
    return load_demo_dataset(PROJECT_ROOT / "data" / "raw")


@st.cache_data
def run_detector(method: str, context_size: int):
    _, nodes = load_graph_data()
    if method == "Baseline":
        return calculate_anomaly_scores(nodes), [], "anomaly_score"
    if method == "Few-shot":
        scores, context = calculate_few_shot_scores(nodes, context_size)
        return scores, context, "few_shot_score"
    scores, context = calculate_zero_shot_scores(nodes, context_size)
    return scores, context, "zero_shot_score"


def top_k_metrics(scores: pd.DataFrame, score_column: str, k: int) -> dict[str, float]:
    ranked = scores.sort_values(score_column, ascending=False).head(k)
    true_positives = int(ranked["label"].sum())
    actual_positives = int(scores["label"].sum())
    precision = true_positives / k if k else 0.0
    recall = true_positives / actual_positives if actual_positives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1_score": f1}


def draw_live_graph(graph: nx.Graph, nodes: pd.DataFrame, highlighted: list[int]):
    labels = nodes.set_index("node_id")["label"].to_dict()
    layout = nx.spring_layout(graph, seed=42)
    figure, axis = plt.subplots(figsize=(12, 7))
    normal = [n for n in graph if labels.get(n, 0) == 0 and n not in highlighted]
    actual = [n for n in graph if labels.get(n, 0) == 1 and n not in highlighted]
    nx.draw_networkx_edges(graph, layout, ax=axis, alpha=0.16, width=0.7, edge_color="gray")
    nx.draw_networkx_nodes(graph, layout, ax=axis, nodelist=normal, node_color="#4c78a8", node_size=55)
    nx.draw_networkx_nodes(graph, layout, ax=axis, nodelist=actual, node_color="#f2a0a8", node_size=80, node_shape="X", label="Ground-truth anomaly")
    predicted_anomaly = [n for n in highlighted if labels.get(n, 0) == 0]
    predicted_known = [n for n in highlighted if labels.get(n, 0) == 1]
    nx.draw_networkx_nodes(graph, layout, ax=axis, nodelist=predicted_anomaly, node_color="#7c3aed", node_size=190, node_shape="D", label="Predicted anomaly")
    nx.draw_networkx_nodes(graph, layout, ax=axis, nodelist=predicted_known, node_color="#ef5b6b", node_size=190, node_shape="X", label="Predicted + ground truth")
    axis.set_title("On-demand graph view: highlighted nodes are current top predictions")
    axis.axis("off")
    figure.tight_layout()
    return figure


st.title("🔎 Graph Anomaly Detection")
st.caption("On-demand educational demonstration inspired by ARC and ARCzero")

try:
    graph, nodes = load_graph_data()
except FileNotFoundError:
    st.error("Demo data is missing. Run `python src/data_generator.py` first.")
    st.stop()

st.sidebar.header("On-demand detection controls")
method = st.sidebar.selectbox("Choose a method", ["Baseline", "Few-shot", "Zero-shot"])
top_k = st.sidebar.slider("Top predictions to display", 5, 20, 10)
context_size = st.sidebar.slider("Context size", 3, 15, 5)
st.sidebar.caption("Changing these controls reruns the detector from source data.")

scores, context_ids, score_column = run_detector(method, context_size)
ordered = scores.sort_values(score_column, ascending=False).reset_index(drop=True)
metrics = top_k_metrics(ordered, score_column, top_k)
auc = calculate_manual_roc_auc(ordered["label"].to_numpy(), ordered[score_column].to_numpy())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total nodes", len(scores))
c2.metric("Known anomalies", int(nodes["label"].sum()))
c3.metric("On-demand ROC-AUC", f"{auc:.3f}")
c4.metric("Top-k F1", f"{metrics['f1_score']:.3f}")

if method == "Baseline":
    st.info("Baseline calculates distance from the average normal-node feature profile.")
elif method == "Few-shot":
    st.info(f"Few-shot is using labelled normal context nodes: {context_ids}")
else:
    st.info(f"Zero-shot selected pseudo-normal nodes without labels: {context_ids}")

st.subheader("On-demand graph view")
highlighted = ordered.head(top_k)["node_id"].tolist()
st.pyplot(draw_live_graph(graph, nodes, highlighted), use_container_width=True)

st.subheader(f"Top {top_k} on-demand predictions - {method}")
st.dataframe(ordered.head(top_k)[["node_id", score_column, "degree", "label"]], use_container_width=True, hide_index=True)

st.subheader("On-demand anomaly score distribution")
st.bar_chart(ordered.head(top_k).set_index("node_id")[[score_column]])

st.subheader("On-demand method comparison")
comparison_rows = []
for name in ["Baseline", "Few-shot", "Zero-shot"]:
    result, _, column = run_detector(name, context_size)
    result_metrics = top_k_metrics(result, column, top_k)
    result_auc = calculate_manual_roc_auc(result["label"].to_numpy(), result[column].to_numpy())
    comparison_rows.append({"model": name, "roc_auc": result_auc, **result_metrics})
comparison = pd.DataFrame(comparison_rows)
st.dataframe(comparison, use_container_width=True, hide_index=True)
st.bar_chart(comparison.set_index("model")[["roc_auc", "precision", "recall", "f1_score"]])
st.caption("Labels are shown only because this is a controlled demonstration dataset.")
