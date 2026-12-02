# Part 4 - Baseline anomaly detector

Run this command from the `dm-assignment` folder:

```powershell
python src/baseline_detector.py
```

The baseline is an unsupervised reference method. It calculates how far each
node's features are from a robust typical-node profile built from all feature
rows. It does not use the label column to generate predictions. A larger
distance means a higher anomaly score. Labels are used only after scoring for
evaluation.

Results are saved in `results/baseline/`:

- `baseline_scores.csv`: every node and its score.
- `baseline_scores.png`: score visualization.
- `metrics.txt`: ROC-AUC and top predictions.
