# Reproducing the results

## Statistics and figures (no GPU, no signals)

```bash
python scripts/analyze.py        # rewrites results/tables, about 1 minute
python scripts/plot_results.py   # rewrites assets/performance.png and assets/robustness.png
```

## Data

[VTaC v1.0](https://physionet.org/content/vtac/1.0/) is openly available from PhysioNet under CC BY-SA 4.0:

```bash
wget -r -N -c -np https://physionet.org/files/vtac/1.0/
```

`--data` accepts the unpacked folder or the zip file. The loader needs `event_labels.csv`, `benchmark_data_split.csv` and the
waveform files, wherever they lie below that folder.

## Training

```bash
python scripts/train.py --data /path/to/vtac --methods prb_net --out runs    # PRB-Net
python scripts/train.py --data /path/to/vtac --methods all --out runs        # all twelve methods
python scripts/analyze.py --predictions runs --out runs
```

Checkpoints are stored per fold and seed, and an interrupted experiment resumes. The complete experiment (165 networks and
gradient boosting) took 5.8 hours on Kaggle with the *GPU T4 x2* setting.

The official test set is used once, after cross-validation. Every threshold comes from the development predictions.

## Notebook

[`notebooks/prb_net_vtac_kaggle.ipynb`](../notebooks/prb_net_vtac_kaggle.ipynb) is the self-contained notebook that produced the
published predictions. The package is a restructured version of it: given the same seed, both yield the same initial weights,
inputs and outputs for all eleven networks. Weights saved by the notebook can be loaded with
`prbnet.models.load_notebook_checkpoint`. GPU training is not bit-exact, so a new run may differ slightly from the published numbers.

## Method keys

| Key | Method |
|---|---|
| `prb_net` | PRB-Net |
| `no_reference`, `no_timing`, `wide_context`, `average_pooling`, `plain_encoder` | ablations |
| `attention_pooling`, `max_pooling`, `recurrent_pooling` | alternative pooling |
| `siamese`, `fcn`, `gradient_boosting` | established approaches under the same protocol |
