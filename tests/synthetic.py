"""A tiny artificial dataset in the VTaC file layout, for tests only. It contains no patient data."""

import numpy as np
import pandas as pd


def write_dataset(root, records=20, seed=0):
    """Write recordings with regular beats; "true" alarms end with a run of fast, broad beats."""
    rng = np.random.default_rng(seed)
    labels, split = [], []
    fs, onset = 250, 75_000
    for r in range(records):
        for a in range(2):
            event, true = f"r{r:03d}_{a:04d}", (r + a) % 2 == 0
            n = onset + 1000
            x = rng.normal(0, 8, (n, 4))
            t = np.arange(-50, 51) / fs
            beats = np.arange(100, onset - (1500 if true else 0), 200)
            fast = np.arange(onset - 1450, onset - 60, 90) if true else []
            for p, width, height in [(p, 0.012, 300) for p in beats] + [(p, 0.05, -420) for p in fast]:
                span = slice(max(p - 50, 0), p + 51)
                wave = height * np.exp(-0.5 * (t / width) ** 2)[-(span.stop - span.start):]
                x[span, 0] += wave
                x[span, 1] += 0.7 * wave
                x[span, 2] += 0.3 * abs(height) * np.exp(-0.5 * ((t - 0.1) / 0.08) ** 2)[-(span.stop - span.start):]
            names = ["II", "V", "PLETH", "ABP"][: 4 if r % 3 == 0 else 3]
            folder = root / "waveforms" / f"r{r:03d}"
            folder.mkdir(parents=True, exist_ok=True)
            x[:, : len(names)].astype("<i2").tofile(folder / f"{event}.dat")
            header = [f"{event} {len(names)} {fs} {n}"] + [f"{event}.dat 16 1000 16 0 0 0 0 {c}" for c in names]
            (folder / f"{event}.hea").write_text("\n".join(header) + "\n")
            labels.append(dict(record=f"r{r:03d}", event=event, decision=str(true)))
            split.append(dict(record=f"r{r:03d}", event=event, split="test" if r % 5 == 4 else "train"))
    pd.DataFrame(labels).to_csv(root / "event_labels.csv", index=False)
    pd.DataFrame(split).to_csv(root / "benchmark_data_split.csv", index=False)
