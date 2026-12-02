# Graph Anomaly Detection

### Interactive research-oriented prototype for baseline, few-shot, and zero-shot anomaly detection on attributed graphs

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NetworkX](https://img.shields.io/badge/Graph-NetworkX-2C3E50)](https://networkx.org/)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![GitHub](https://img.shields.io/badge/Repository-GitHub-181717?logo=github&logoColor=white)](https://github.com/Fhiroj93/dm-assignment)

## Live application

**[Launch Graph Anomaly Detection](https://dm-research-work.streamlit.app/)**

The deployed Streamlit dashboard supports the built-in demonstration dataset and user-uploaded node and edge CSV files. Detection results are recalculated from the selected data and controls.

## Overview

Graph anomaly detection identifies nodes whose attributes or relationships differ from the dominant behaviour in a network. The project represents:

- **Nodes:** entities such as users, devices, accounts, or transactions.
- **Edges:** relationships or connections between entities.
- **Node features:** numerical attributes describing each node.
- **Labels:** optional ground-truth values used for evaluation.

The implementation is inspired by generalist graph anomaly detection, especially few-shot and zero-shot context selection.

## Detection methods

| Method | Context strategy | Prediction process |
|---|---|---|
| Baseline | Robust typical-node profile | Uses median and MAD feature distances. |
| Few-shot | Small labelled normal context | Uses a limited set of known normal nodes. |
| Zero-shot | Automatically selected pseudo-context | Selects typical nodes without reading labels during prediction. |

The detectors use node attributes together with graph-derived features:

- feature_graph_degree: number of connections for each node.
- feature_neighbor_mean: average feature magnitude of neighbouring nodes.

Changing the uploaded edge list can therefore change anomaly scores and rankings.

## Dashboard workflow

    Choose built-in data or upload CSV files
                  ↓
    Validate node columns, features, labels, and edge IDs
                  ↓
    Preview supplied data
                  ↓
    Construct graph-derived features
                  ↓
    Select Baseline, Few-shot, or Zero-shot
                  ↓
    Calculate dataset-dependent scores
                  ↓
    Display rankings, graph markers, and downloadable results
                  ↓
    Evaluate only when valid ground-truth labels exist

## Dataset formats

### Node CSV

Required columns:

    node_id,feature_1,feature_2,feature_3,feature_4
    0,0.25,0.10,0.44,0.31
    1,0.18,0.20,0.38,0.29

Optional evaluation column:

    node_id,feature_1,feature_2,feature_3,feature_4,label
    0,0.25,0.10,0.44,0.31,0
    1,0.18,0.20,0.38,0.29,1

Labels must be binary: 0 normal and 1 anomalous.

### Edge CSV

    src,dst
    0,3
    0,25
    1,8

The dashboard also accepts older two-column edge files without headers.

## Included sample files

- [Sample node CSV](data/raw/demo_nodes.csv)
- [Sample edge CSV](data/raw/demo_edges.csv)
- [Tolokers node sample](data/public/tolokers_nodes.csv)
- [Tolokers edge sample](data/public/tolokers_edges.csv)
- [Public dataset preparation script](src/prepare_public_dataset.py)
- [Experiment comparison table](results/experiments/context_size_comparison.csv)

The synthetic graph contains 90 nodes, 336 edges, 80 normal nodes, 10 anomalous nodes, and four original numerical features.

The public sample is derived from the [Tolokers graph anomaly dataset](https://huggingface.co/datasets/JaySuryavanshi/graph-anomaly-tolokers).

## Validation and evaluation

The application validates:

- node_id presence and uniqueness.
- Feature-column presence.
- Missing feature values.
- Binary labels when supplied.
- src and dst edge columns.
- Edge IDs that exist in the node file.

When labels exist, the dashboard reports Precision, Recall, F1-score, and ROC-AUC. Without labels, it shows predictions and scores but does not manufacture metrics.

## Project structure

    dm-assignment/
    ├── app.py                         # Streamlit dashboard
    ├── requirements.txt               # Dependencies
    ├── README.md                      # Project documentation
    ├── TECHNICAL_NOTES.md             # Methodology notes
    ├── LECTURER_NOTES.md              # Presentation preparation
    ├── team_guide.html                # Team preparation guide
    ├── data/raw/                      # Built-in synthetic CSV files
    ├── data/public/                   # Public Tolokers sample files
    ├── notebooks/                     # Experiment notes
    ├── results/                       # Charts, metrics, and tables
    └── src/
        ├── data_generator.py          # Synthetic graph generation
        ├── load_data.py               # Graph and node loading
        ├── graph_features.py          # Degree and neighbour features
        ├── explore_data.py            # Exploration charts
        ├── baseline_detector.py       # Baseline detector
        ├── few_shot_detector.py       # Few-shot detector
        ├── zero_shot_detector.py      # Zero-shot detector
        ├── evaluate_models.py         # Evaluation utilities
        ├── prepare_public_dataset.py  # Public data preparation
        └── run_experiments.py         # Context-size experiments

## Setup and run

    git clone https://github.com/Fhiroj93/dm-assignment.git
    cd dm-assignment
    python -m pip install -r requirements.txt
    python src/data_generator.py
    python src/explore_data.py
    python src/baseline_detector.py
    python src/few_shot_detector.py
    python src/zero_shot_detector.py
    python src/evaluate_models.py
    python -m streamlit run app.py

For public-data experiments:

    python src/prepare_public_dataset.py
    python src/run_experiments.py

The resulting comparison table is saved to results/experiments/context_size_comparison.csv.

## Methodology notes

- Baseline prediction uses median and MAD rather than ground-truth labels.
- Few-shot uses labelled normal context when labels are supplied.
- Zero-shot context selection does not read ground-truth labels.
- Labels are used after scoring for evaluation and controlled visualization.
- The dashboard performs on-demand dynamic detection when data or controls change.
- The methods are transparent statistical implementations of the research ideas.

## Team resources

- [Lecturer notes](LECTURER_NOTES.md)
- [Technical notes](TECHNICAL_NOTES.md)
- [Premium team guide](team_guide.html)
- [Public experiment notes](notebooks/08_public_experiments.md)

## Academic reference

Liu, Y., Li, S., Zheng, Y., Chen, Q., Zhang, C., Yu, P. S., and Pan, S. **From Few-Shot to Zero-Shot: Towards Generalist Graph Anomaly Detection.**

## License

This repository is intended for educational and academic demonstration purposes.

