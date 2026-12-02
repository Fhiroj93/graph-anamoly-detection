"""Interactive Streamlit dashboard with uploaded-dataset detection."""

from io import BytesIO
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from baseline_detector import calculate_anomaly_scores, calculate_manual_roc_auc
from few_shot_detector import calculate_few_shot_scores
from load_data import load_demo_dataset
from zero_shot_detector import calculate_zero_shot_scores
from graph_features import add_graph_features

st.set_page_config(page_title="Graph Anomaly Detection", page_icon="🔎", layout="wide")


def feature_columns(nodes: pd.DataFrame) -> list[str]:
    return [c for c in nodes.columns if c.startswith("feature_") or c.startswith("feat_")]


def validate_nodes(nodes: pd.DataFrame) -> list[str]:
    errors = []
    if "node_id" not in nodes.columns:
        errors.append("Node CSV must contain a node_id column.")
    if not feature_columns(nodes):
        errors.append("Node CSV must contain feature_... or feat_... numerical columns.")
    if "label" in nodes.columns and not nodes["label"].dropna().isin([0, 1]).all():
        errors.append("The optional label column must contain only 0 and 1 values.")
    if nodes["node_id"].duplicated().any():
        errors.append("node_id values must be unique.")
    if nodes[feature_columns(nodes)].isna().any().any():
        errors.append("Feature columns cannot contain missing values.")
    return errors


def validate_edges(edges: pd.DataFrame, node_ids: set) -> list[str]:
    errors = []
    if not {"src", "dst"}.issubset(edges.columns):
        errors.append("Edge CSV must contain src and dst columns.")
    else:
        unknown = set(edges["src"]).union(edges["dst"]) - node_ids
        if unknown:
            errors.append(f"Edge CSV contains {len(unknown)} node IDs absent from the node CSV.")
    return errors


def graph_from_edges(nodes: pd.DataFrame, edges: pd.DataFrame) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(nodes["node_id"].tolist())
    graph.add_edges_from(edges[["src", "dst"]].itertuples(index=False, name=None))
    return graph


def load_builtin_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    graph, nodes = load_demo_dataset(PROJECT_ROOT / "data" / "raw")
    edges = pd.DataFrame(list(graph.edges()), columns=["src", "dst"])
    return nodes, edges


def uploaded_or_builtin() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    st.sidebar.subheader("Dataset source")
    source = st.sidebar.radio("Choose input", ["Built-in sample", "Upload CSV files"])
    if source == "Built-in sample":
        nodes, edges = load_builtin_dataset()
        return nodes, edges, "Built-in synthetic sample"

    node_file = st.sidebar.file_uploader("Upload node CSV", type="csv", key="nodes")
    edge_file = st.sidebar.file_uploader("Upload edge CSV", type="csv", key="edges")
    if not node_file or not edge_file:
        st.info("Upload both CSV files to begin. You can download the sample files below.")
        sample_nodes, sample_edges = load_builtin_dataset()
        st.download_button("Download sample nodes CSV", sample_nodes.to_csv(index=False), "sample_nodes.csv", "text/csv")
        st.download_button("Download sample edges CSV", sample_edges.to_csv(index=False), "sample_edges.csv", "text/csv")
        st.stop()
    return pd.read_csv(node_file), pd.read_csv(edge_file), "Uploaded dataset"


def run_uploaded_detector(nodes: pd.DataFrame, method: str, context_size: int):
    if method == "Baseline":
        return calculate_anomaly_scores(nodes), [], "anomaly_score", "Unsupervised median + MAD baseline"
    if method == "Zero-shot":
        result, context = calculate_zero_shot_scores(nodes, context_size)
        return result, context, "zero_shot_score", "Zero-shot pseudo-normal context"
    if "label" not in nodes.columns:
        # Without labels, use the lowest baseline scores as an explicitly named
        # fallback context. This keeps the upload usable without pretending it
        # is labelled few-shot learning.
        baseline = calculate_anomaly_scores(nodes)
        context = baseline.nsmallest(context_size, "anomaly_score")["node_id"].tolist()
        context_nodes = nodes[nodes["node_id"].isin(context)].copy()
        context_features = feature_columns(nodes)
        values = nodes[context_features].to_numpy(float)
        reference = context_nodes[context_features].to_numpy(float)
        mean, spread = reference.mean(axis=0), reference.std(axis=0)
        spread[spread == 0] = 1.0
        result = nodes.copy()
        result["few_shot_score"] = np.sqrt((((values - mean) / spread) ** 2).mean(axis=1))
        return result.sort_values("few_shot_score", ascending=False), context, "few_shot_score", "Few-shot-style fallback: context inferred because labels are absent"
    result, context = calculate_few_shot_scores(nodes, context_size)
    return result, context, "few_shot_score", "Few-shot labelled normal context"


def metrics_if_labels(scores: pd.DataFrame, column: str, top_k: int) -> dict | None:
    if "label" not in scores.columns:
        return None
    labels = scores["label"].to_numpy()
    values = scores[column].to_numpy()
    ranked = scores.sort_values(column, ascending=False).head(top_k)
    true_positives = int(ranked["label"].sum())
    positives = int(scores["label"].sum())
    precision = true_positives / top_k if top_k else 0.0
    recall = true_positives / positives if positives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"Precision": precision, "Recall": recall, "F1-score": f1, "ROC-AUC": calculate_manual_roc_auc(labels, values)}


def draw_graph(graph: nx.Graph, nodes: pd.DataFrame, predicted: list, context: list):
    labels = nodes.set_index("node_id")["label"].to_dict() if "label" in nodes else {}
    layout = nx.spring_layout(graph, seed=42)
    fig, axis = plt.subplots(figsize=(12, 7))
    all_nodes = set(graph.nodes)
    truth = {n for n in all_nodes if labels.get(n, 0) == 1}
    predicted_set = set(predicted)
    nx.draw_networkx_edges(graph, layout, ax=axis, alpha=.14, edge_color="gray")
    nx.draw_networkx_nodes(graph, layout, ax=axis, nodelist=list(all_nodes - truth - predicted_set), node_color="#4c78a8", node_size=45, label="Normal / unlabelled")
    if "label" in nodes:
        nx.draw_networkx_nodes(graph, layout, ax=axis, nodelist=list(truth - predicted_set), node_color="#f2a0a8", node_shape="X", node_size=95, label="Ground-truth anomaly")
    nx.draw_networkx_nodes(graph, layout, ax=axis, nodelist=list(predicted_set - truth), node_color="#7c3aed", node_shape="D", node_size=170, label="Predicted anomaly")
    nx.draw_networkx_nodes(graph, layout, ax=axis, nodelist=list(predicted_set & truth), node_color="#ef5b6b", node_shape="X", node_size=190, label="Predicted + ground truth")
    nx.draw_networkx_nodes(graph, layout, ax=axis, nodelist=list(set(context) - predicted_set), node_color="#16a6a0", node_shape="o", node_size=130, label="Context node")
    axis.set_title("Dataset-dependent graph visualization")
    axis.legend(scatterpoints=1)
    axis.axis("off")
    fig.tight_layout()
    return fig


st.title("🔎 Graph Anomaly Detection")
st.caption("On-demand dataset-dependent detection inspired by ARC and ARCzero")
nodes, edges, dataset_name = uploaded_or_builtin()
node_errors = validate_nodes(nodes)
edge_errors = validate_edges(edges, set(nodes["node_id"]) if "node_id" in nodes else set())
if node_errors or edge_errors:
    for error in node_errors + edge_errors:
        st.error(error)
    st.stop()

st.subheader(dataset_name)
with st.expander("Preview uploaded data", expanded=True):
    st.write("Node records")
    st.dataframe(nodes.head(10), width="stretch", hide_index=True)
    st.write("Edge records")
    st.dataframe(edges.head(10), width="stretch", hide_index=True)

st.sidebar.subheader("Detection controls")
method = st.sidebar.selectbox("Choose a method", ["Baseline", "Few-shot", "Zero-shot"])
top_k = st.sidebar.slider("Predictions to display", 5, 20, 10)
context_size = st.sidebar.slider("Context size", 3, 15, 5)
graph = graph_from_edges(nodes, edges)
nodes = add_graph_features(graph, nodes)
scores, context, score_column, explanation = run_uploaded_detector(nodes, method, context_size)
scores = scores.sort_values(score_column, ascending=False).reset_index(drop=True)
predicted = scores.head(top_k)["node_id"].tolist()

c1, c2, c3 = st.columns(3)
c1.metric("Nodes", len(nodes))
c2.metric("Edges", len(edges))
c3.metric("Features", len(feature_columns(nodes)))
st.info(explanation)
if context:
    st.caption(f"Context node IDs: {context}")

st.subheader("Calculated graph result")
st.pyplot(draw_graph(graph, nodes, predicted, context), width="stretch")
st.subheader(f"Top {top_k} predicted anomalies")
columns = ["node_id", score_column]
if "degree" in scores:
    columns.append("degree")
if "label" in scores:
    columns.append("label")
st.dataframe(scores.head(top_k)[columns], width="stretch", hide_index=True)
st.bar_chart(scores.head(top_k).set_index("node_id")[[score_column]])

metrics = metrics_if_labels(scores, score_column, top_k)
if metrics is None:
    st.warning("No ground-truth label column was uploaded. Predictions and scores are shown, but evaluation metrics are not calculated.")
else:
    st.subheader("Evaluation metrics")
    st.dataframe(pd.DataFrame([metrics]), width="stretch", hide_index=True)

st.download_button("Download calculated scores", scores.to_csv(index=False), "anomaly_scores.csv", "text/csv")
