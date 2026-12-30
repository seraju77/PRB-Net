"""Reading VTaC v1.0 and building network inputs."""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import FS, MARGIN, ONSET, SEGMENT, STRIDE, WINDOW
from .signals import beat_descriptors, detect_qrs, filter_channel, patient_similarity, qrs_widths

LEAD_ORDER = ["II", "V", "V1", "V2", "I", "III", "aVR", "aVL", "aVF", "V3", "V4", "V5", "V6", "MCL", "MCL1"]
NOT_ECG = {"PLETH", "ABP", "ART", "PPG", "RESP", "CVP", "PAP", "SPO2"}


class VTaC:
    """Access to VTaC v1.0, either unpacked in a folder or as the original zip file."""

    def __init__(self, root):
        root = Path(root)
        zips = [root] if root.suffix == ".zip" else sorted(root.rglob("vtac*.zip"))
        if zips:
            self._zip = zipfile.ZipFile(zips[0])
            self._index = {Path(n).name: n for n in self._zip.namelist() if not n.endswith("/")}
        else:
            self._zip = None
            self._index = {p.name: p for p in root.rglob("*") if p.is_file()}
        for name in ("event_labels.csv", "benchmark_data_split.csv"):
            if name not in self._index:
                raise FileNotFoundError(f"{name} not found in {root}. See docs/REPRODUCE.md for the download.")

    def read(self, name):
        return self._zip.read(self._index[name]) if self._zip else Path(self._index[name]).read_bytes()

    def splits(self):
        """Development alarms (official training + validation) and official test alarms."""
        labels = pd.read_csv(io.BytesIO(self.read("event_labels.csv")), dtype=str)
        split = pd.read_csv(io.BytesIO(self.read("benchmark_data_split.csv")), dtype=str)
        table = split.merge(labels[["event", "decision"]], on="event", validate="one_to_one")
        table["y"] = table.decision.str.strip().str.lower().map({"true": 1, "false": 0})
        assert table.y.notna().all(), "unexpected label in event_labels.csv"
        is_test = table.split.str.lower().str.contains("test")
        dev, test = table[~is_test].reset_index(drop=True), table[is_test].reset_index(drop=True)
        assert not set(dev.record) & set(test.record), "a patient record appears in both sets"
        return dev, test

    def load_alarm(self, event):
        """Signals recorded in the 40 s *before* the alarm, filtered and referenced to the patient."""
        head = [l.split() for l in self.read(event + ".hea").decode().splitlines() if l.strip() and l[0] != "#"]
        n = int(head[0][1])
        assert float(head[0][2].split("/")[0]) == FS and all(h[1] == "16" for h in head[1:n + 1]), event
        names = [h[-1] for h in head[1:n + 1]]
        raw = np.frombuffer(self.read(event + ".dat"), "<i2").reshape(-1, n)[:ONSET][-SEGMENT:].astype(np.float32)
        raw[raw == -32768] = np.nan

        ecg = sorted((c for c in names if c.upper() not in NOT_ECG),
                     key=lambda c: LEAD_ORDER.index(c) if c in LEAD_ORDER else 99)[:2]
        first = lambda options: next((c for c in names if c.upper() in options), None)
        channels = ecg + [None] * (2 - len(ecg)) + [first(("PLETH", "PPG")), first(("ABP", "ART"))]

        long = WINDOW + MARGIN
        signals, earlier = np.zeros((4, long), np.float32), np.zeros((4, WINDOW), np.float32)
        signal_mask, filtered = np.zeros(4, np.float32), {}
        for j, channel in enumerate(channels):
            if channel is None:
                continue
            v = raw[:, names.index(channel)]
            missing = np.isnan(v)
            if missing[-WINDOW:].mean() > 0.5 or np.nanstd(v[-WINDOW:]) < 1e-6:
                continue
            if missing.any():
                t = np.arange(len(v))
                v = np.interp(t, t[~missing], v[~missing])
            f = filter_channel(v, "ecg" if j < 2 else "pleth" if j == 2 else "abp")
            signals[j], earlier[j], signal_mask[j] = f[-long:], f[:WINDOW], 1
            if j < 2:
                filtered[j] = f
        similarity, reference_mask = np.zeros((2, long), np.float32), np.zeros(2, np.float32)
        for j, f in filtered.items():
            similarity[j], reference_mask[j] = patient_similarity(f, long)
        lead = signals[0] if signal_mask[0] else signals[1]
        qrs = detect_qrs(lead)
        return dict(signals=signals, earlier=earlier, signal_mask=signal_mask, similarity=similarity,
                    reference_mask=reference_mask, qrs=qrs, widths=qrs_widths(lead, qrs))


class AlarmTensors:
    """All alarms of one set on the training device."""

    KEYS = ("signals", "earlier", "signal_mask", "similarity", "reference_mask", "qrs")

    def __init__(self, vtac, events, device="cpu", verbose=True):
        alarms = []
        for i, event in enumerate(events):
            alarms.append(vtac.load_alarm(event))
            if verbose and i % 1000 == 999:
                print(f"  {i + 1} alarms read", flush=True)
        self.descriptors = pd.DataFrame([beat_descriptors(a) for a in alarms])
        for key in self.KEYS:
            setattr(self, key, torch.tensor(np.stack([a[key] for a in alarms]), device=device))
        self.device = device

    def __len__(self):
        return len(self.signals)

    def batch(self, index, train=False, reference=True, earlier=False):
        """Network input U (12 x 2500) and, in training, the beat-timing target (250 frames).

        Channels: 4 signals, 2 similarity traces, 4 signal masks, 2 reference masks.
        Training adds a random shift, gain, noise, drift, electrode artefacts and missing sensors.
        """
        d, n = self.device, len(index)
        mask, target = self.signal_mask[index].clone(), None
        if earlier:
            x, sim, ref = self.earlier[index], torch.zeros(n, 2, WINDOW, device=d), torch.zeros(n, 2, device=d)
        else:
            x, sim, ref = self.signals[index], self.similarity[index], self.reference_mask[index].clone()
            if train:
                shift = torch.randint(0, MARGIN + 1, (n, 1, 1), device=d) + torch.arange(WINDOW, device=d)[None, None]
                x = x.gather(2, shift.expand(n, 4, WINDOW))
                sim = sim.gather(2, shift.expand(n, 2, WINDOW))
                target = self.qrs[index].gather(1, shift[:, 0]).view(n, WINDOW // STRIDE, STRIDE).any(-1).float()
            else:
                x, sim = x[..., -WINDOW:], sim[..., -WINDOW:]
        x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-6)
        if train:
            x, mask = _augment(x, mask)
        if not reference:
            ref = torch.zeros_like(ref)
        ref = ref * mask[:, :2]
        expand = lambda m: m[..., None].expand(-1, -1, WINDOW)
        return torch.cat([x.clamp(-8, 8) * mask[..., None], sim * ref[..., None], expand(mask), expand(ref)], 1), target


def _augment(x, mask):
    n, d = len(x), x.device
    rand = lambda *shape: torch.rand(*shape, device=d)
    on = lambda p, *shape: (rand(*shape) < p).float()
    t = torch.arange(WINDOW, device=d)[None, None] / FS
    x = (x * (0.7 + 0.6 * rand(n, 4, 1))
         + on(0.4, n, 4, 1) * 0.25 * rand(n, 4, 1) * torch.randn_like(x)
         + on(0.4, n, 4, 1) * 0.5 * rand(n, 4, 1) * torch.sin(6.283 * (rand(n, 4, 1) * 0.5 * t + rand(n, 4, 1))))
    start = rand(n, 4, 1) * 10
    x = x + on(0.15, n, 4, 1) * 3 * (rand(n, 4, 1) - 0.5) * ((t > start) & (t < start + 0.5)).float()
    keep = torch.stack([on(0.95, n), on(0.85, n), on(0.85, n), on(0.85, n)], 1)
    has_ecg = keep[:, 0] * mask[:, 0] + keep[:, 1] * mask[:, 1] > 0
    keep[:, 0] = torch.where(has_ecg, keep[:, 0], torch.ones_like(keep[:, 0]))
    return x, mask * keep
