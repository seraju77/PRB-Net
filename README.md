<h1 align="center">PRB-Net</h1>
<p align="center"><b>Patient-Referenced Morphology and Beat-Timing Supervision<br>for Verifying Ventricular Tachycardia Alarms in Intensive Care</b></p>

<p align="center">
  <a href="https://orcid.org/0009-0000-5729-7640">Md Serajun Nabi</a><br>
  AI for Digital Pathology Lab, Faculty of AI and Engineering, Multimedia University, Malaysia
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.x">
  <a href="https://physionet.org/content/vtac/1.0/"><img src="https://img.shields.io/badge/Dataset-VTaC%20v1.0-1F5A99" alt="VTaC v1.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-2E8B57" alt="MIT licence"></a>
</p>

<p align="center">
  <a href="#method">Method</a> · <a href="#results">Results</a> · <a href="#quick-start">Quick start</a> ·
  <a href="#repository">Repository</a> · <a href="#citation">Citation</a>
</p>

Bedside monitors raise many ventricular tachycardia (VT) alarms that are not confirmed on review. PRB-Net examines the signals
recorded before an alarm and decides whether it should be retained. It follows two elements of expert reading: it compares the
ECG with **the patient's own beat**, and it gathers evidence at **individual beats**. The only clinical label it needs is the alarm label.

| On the official VTaC test set (482 alarms) | |
|---|---|
| **Challenge score** | **91.56** (95% CI 87.63–94.88), the highest of twelve methods |
| **True alarms retained** | **136 of 137** (99.3%) |
| **False alarms removed** | **309 of 345** (89.6%) |
| **AUROC** | **0.980** (95% CI 0.964–0.993) |
| **Size and speed** | 0.92 million parameters, 0.45 ms per alarm on a GPU |

## Method

<p align="center"><img src="assets/architecture.png" width="960" alt="PRB-Net architecture: patient reference, shared SE-ResNet encoder, timing-gated beat evidence and alarm decision"></p>

1. **Patient reference.** The median beat of the preceding 29.5 s is compared with every sample of the 10 s alarm window. The similarity trace *s(t)* shows when the morphology departs from the patient's baseline, without trainable parameters.
2. **Beat-timing supervision.** Automatically detected QRS times teach a shared SE-ResNet *where* beats occur. No beat types are given.
3. **Timing-gated evidence.** A local head with a view of 280 ms responds to the morphology (*q<sub>k</sub>*) and is gated by the beat probability (*p<sub>k</sub>*). The product *v<sub>k</sub>* is accumulated by a differentiable noisy-OR.
4. **Decision.** The accumulated evidence is scaled and added to the pooled alarm logit, so the evidence shown is part of the decision.

The traces in the diagram come from one VTaC alarm; for illustration, the beat shape is the median of its beats before the change of rhythm.

<details>
<summary><b>Inside the two proposed components</b></summary>
<br>
<table>
<tr>
<td width="50%" align="center" valign="top"><img src="assets/similarity.png" alt="Patient-referenced similarity"><br><b>Patient-referenced similarity.</b> Reference beats are aligned and reduced to their median; the window is unfolded into one segment per sample; both are normalised and multiplied.</td>
<td width="50%" align="center" valign="top"><img src="assets/evidence.png" alt="Timing-gated beat evidence"><br><b>Timing-gated beat evidence.</b> The local and timing heads are multiplied frame by frame and accumulated by noisy-OR.</td>
</tr>
</table>
</details>

Equations, layers and training settings: **[docs/METHOD.md](docs/METHOD.md)**

### What the network shows

<p align="center"><img src="assets/evidence_example.png" width="560" alt="ECG, similarity, beat probability, local response and evidence for a true and a false alarm"></p>

For a true alarm, the evidence *v<sub>k</sub>* is confined to the run of broad beats. For a false alarm, disturbed complexes
also produce a local response, but most of it is suppressed by the gate. Both are development alarms that the model had not seen.
Across 63,448 development beats, the evidence rises with QRS width (Spearman 0.45) and with departure from the patient's own beat.

## Results

PRB-Net is compared with eleven alternatives on the same folds and seeds: five ablations, three pooling operators and three
established approaches. The official test set was used once, with thresholds selected on development data.

<p align="center"><img src="assets/performance.png" width="1000" alt="ROC curves, Challenge score, false alarms removed and true alarms missed for twelve methods"></p>

| Method | AUROC | Challenge score (95% CI) | Sensitivity | Specificity | Δ score (95% CI) | *p*<sub>Holm</sub> |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **PRB-Net** | **0.980** | **91.56** (87.63–94.88) | **0.993** | **0.896** | – | – |
| *Ablations* | | | | | | |
| w/o patient reference | 0.981 | 88.16 (83.53–92.36) | 0.985 | 0.861 | +3.40 (1.10 to 6.16) | 0.008 |
| w/o beat timing | 0.979 | 86.75 (80.84–91.85) | 0.971 | 0.867 | +4.82 (1.21 to 9.39) | 0.012 |
| Wide-context head | 0.982 | 88.07 (83.64–92.23) | 0.993 | 0.846 | +3.50 (1.42 to 5.93) | 0.002 |
| Average pooling | 0.979 | 89.09 (84.57–93.21) | 0.993 | 0.861 | +2.47 (0.61 to 4.74) | 0.017 |
| Plain encoder | 0.978 | 88.98 (84.18–93.12) | 0.985 | 0.872 | +2.58 (0.42 to 5.26) | 0.017 |
| *Pooling operators* | | | | | | |
| Attention pooling | 0.977 | 88.78 (84.24–92.97) | 0.985 | 0.870 | +2.79 (0.70 to 5.37) | 0.015 |
| Max pooling | 0.976 | 86.23 (81.39–90.76) | 0.978 | 0.846 | +5.33 (2.48 to 8.66) | 0.002 |
| Recurrent pooling | 0.980 | 85.80 (80.92–90.13) | 0.993 | 0.814 | +5.76 (3.33 to 8.53) | 0.002 |
| *Established approaches* | | | | | | |
| Siamese-style reference | 0.981 | 86.83 (82.31–91.01) | 0.993 | 0.829 | +4.73 (2.43 to 7.35) | 0.002 |
| FCN | 0.898 | 69.00 (62.13–75.73) | 0.891 | 0.730 | +22.56 (15.98 to 29.24) | 0.002 |
| Gradient boosting | 0.894 | 68.91 (62.10–76.23) | 0.876 | 0.751 | +22.65 (15.84 to 29.59) | 0.002 |

<sub>Δ score: PRB-Net minus the alternative, from 10,000 paired resamples of patient records; *p* values are Holm-adjusted over eleven comparisons.</sub>

- **At the prespecified threshold**, PRB-Net has the highest Challenge score, and its advantage over all eleven alternatives is supported after correction.
- **Against established approaches**, it gains more than 22 points over the FCN and gradient boosting, and it stays ahead in every resample of the threshold analysis.
- **Discrimination** (AUROC) is on a par with the variants that share its encoder, on the test set and in cross-validation, where some of these variants also reach a slightly higher score. The added value lies in the operating point on the test set and in the beat evidence.

### Threshold stability

<p align="center"><img src="assets/robustness.png" width="1000" alt="Challenge score across thresholds, and test score after threshold resampling"></p>

A single score depends on where the threshold falls. When the threshold is selected again on 1,000 resampled development sets,
PRB-Net keeps the highest median test score (89.92) and ranks first most often (47.8% of resamples; 8.3% would be expected by chance).
Differences from the variants with the same encoder are smaller than this variation once the test records are resampled as well.

All tables, including the development set, operating points and secondary tests: **[results/](results/)**

## Quick start

```bash
git clone https://github.com/seraju77/PRB-Net.git
cd PRB-Net
pip install -r requirements.txt

python scripts/analyze.py        # reproduce every statistic from the saved predictions (CPU, about 1 minute)
python scripts/plot_results.py   # redraw the result figures
python -m pytest -q              # tests on artificial signals
```

**Train on VTaC.** The dataset is openly available from [PhysioNet](https://physionet.org/content/vtac/1.0/).

```bash
python scripts/train.py --data /path/to/vtac                    # PRB-Net, 5 folds x 3 seeds
python scripts/train.py --data /path/to/vtac --methods all      # all twelve methods
```

**Use the network.**

```python
import torch
from prbnet import build_model

model = build_model("prb_net").eval()
u = torch.randn(1, 12, 2500)          # 4 signals, 2 similarity traces, 6 masks; see prbnet/data.py
out = model(u)

torch.sigmoid(out["logit"])           # probability of a true alarm
out["evidence"]                       # beat evidence v_k, one value per 40 ms
```

Download, resuming, the Kaggle notebook and the method keys: **[docs/REPRODUCE.md](docs/REPRODUCE.md)**

## Repository

```
prbnet/        the package
  signals.py     filters, QRS timing, patient-referenced similarity
  data.py        VTaC reader, network input, augmentation
  models.py      PRB-Net and the compared networks
  engine.py      training and inference
  metrics.py     Challenge score, record-level bootstrap, DeLong, McNemar, Holm
scripts/       train.py, analyze.py, plot_results.py
notebooks/     the self-contained Kaggle notebook of the published run
results/       predictions and tables
docs/          method and reproduction guide
tests/         unit tests and an end-to-end run on artificial signals
```

## Scope

The evaluation covers one public retrospective dataset and an ensemble of 15 models. The beat evidence was compared with
automatic measurements, not with expert beat labels. PRB-Net is research software and not a medical device; external and
prospective validation is needed before any clinical use.

## Citation

The article is in preparation. Until it appears, please cite this repository:

```bibtex
@software{nabi2026prbnet,
  author  = {Nabi, Md Serajun},
  title   = {{PRB-Net}: Patient-Referenced Morphology and Beat-Timing Supervision for Verifying Ventricular Tachycardia Alarms in Intensive Care},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/seraju77/PRB-Net}
}
```

Please also cite the dataset: Lehman et al., *VTaC: A Benchmark Dataset of Ventricular Tachycardia Alarms from ICU Monitors*,
NeurIPS Datasets and Benchmarks, 2023, and [PhysioNet, 2024](https://doi.org/10.13026/8td2-g363).

## Licence

Code: [MIT](LICENSE). The prediction files contain VTaC identifiers and labels and are shared under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), as described in [results/README.md](results/README.md).
