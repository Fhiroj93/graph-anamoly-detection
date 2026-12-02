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
