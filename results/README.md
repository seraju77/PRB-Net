# Results

| Path | Content |
|---|---|
| `predictions/development_predictions.csv` | Out-of-fold probabilities of twelve methods for 4,555 development alarms, averaged over three seeds |
| `predictions/test_predictions.csv` | Probabilities for the 482 official test alarms, averaged over 15 models per method |
| `tables/performance_*.csv` | AUROC, AUPRC, Challenge score with 95% intervals, and further metrics |
| `tables/comparison_*.csv` | PRB-Net minus each alternative: paired record-level bootstrap, DeLong and McNemar tests, Holm-adjusted |
| `tables/operating_points.csv` | Thresholds fixed to a target sensitivity on development data, applied to the test set |
| `tables/threshold_stability.csv` | Test score when the threshold is selected again on resampled development records |
| `tables/beat_timing.csv`, `tables/beat_evidence_morphology.csv` | Beat timing, and relation of the beat evidence to QRS width and similarity |

All tables except the last two are written by `python scripts/analyze.py`. The last two need the signals and come from the notebook.

**Licence of the predictions.** The two prediction files contain event identifiers, splits and labels of
[VTaC v1.0](https://doi.org/10.13026/8td2-g363) (Lehman et al., PhysioNet, 2024), to which model probabilities were added.
VTaC is distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and these files are shared under the same licence.
