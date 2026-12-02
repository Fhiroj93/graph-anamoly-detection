# Technical correctness notes

## Label leakage policy

The detectors generate predictions without using ground-truth anomaly labels:

- **Baseline:** uses the median feature profile and median absolute deviation
  across all nodes. It does not select normal nodes from the `label` column.
- **Few-shot:** intentionally uses a small labelled set of normal nodes as its
  context because that is the definition of the few-shot setting.
- **Zero-shot:** selects pseudo-normal context from feature values only and
  does not read labels during context selection.

The `label` column is used after scoring only to calculate ROC-AUC, precision,
recall, F1-score, and to colour the controlled demonstration visualizations.

## Evaluation interpretation

The dataset is synthetic and deliberately separates normal and anomalous
features, so perfect metrics are expected. These values demonstrate that the
pipeline is functioning; they are not evidence of real-world performance.

## Terminology

The Streamlit interface performs **on-demand dynamic detection**. It reruns the
selected detector when a user changes the method or context-size control. It is
not continuous real-time monitoring, streaming inference, or a live event
processing system.

## Public dataset experiment

We added a reproducible sample of the public Tolokers graph anomaly dataset.
The source dataset contains node features and adjudicated anomaly labels. The
project samples 3,000 nodes and retains edges induced by those nodes so the
experiment remains fast enough for classroom use.

Run:

```powershell
python src/prepare_public_dataset.py
python src/run_experiments.py
```

The comparison table is written to
`results/experiments/context_size_comparison.csv` and contains Precision,
Recall, F1-score, and ROC-AUC for Baseline, Few-shot, and Zero-shot at context
sizes 3, 5, 10, and 15. The public sample is not expected to produce perfect
scores; that is a more realistic result than the intentionally easy synthetic
demo.

## Graph-structure usage

The detectors now receive graph-derived features before scoring:

- `feature_graph_degree`: number of connections for each node.
- `feature_neighbor_mean`: average feature magnitude of the node's neighbours.

These features are calculated from the uploaded edge list and are not based on
ground-truth labels. Therefore, changing the edge CSV can change anomaly
scores, rankings, and predictions. The project remains a simplified
feature-distance implementation, but it now uses graph structure as well as
node attributes.
