# Public dataset experiments

The project uses a reproducible 3,000-node sample of the public Tolokers graph
anomaly dataset from Hugging Face:

https://huggingface.co/datasets/JaySuryavanshi/graph-anomaly-tolokers

Run:

```powershell
python src/prepare_public_dataset.py
python src/run_experiments.py
```

The output table is:

```text
results/experiments/context_size_comparison.csv
```

It records `dataset`, `method`, `context_size`, `precision`, `recall`,
`f1_score`, and `roc_auc` for the synthetic demo and public Tolokers sample.
