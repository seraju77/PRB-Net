"""Signal processing: filters, QRS timing, patient reference and beat descriptors."""

import numpy as np
import scipy.signal as ss

from .config import FS, WINDOW

_SOS = {
    "ecg": np.concatenate([ss.butter(2, 1, "highpass", fs=FS, output="sos"),
                           ss.butter(2, 30, "lowpass", fs=FS, output="sos")]),
    "pleth": ss.butter(2, [0.5, 8], "bandpass", fs=FS, output="sos"),
    "abp": ss.butter(2, 16, "lowpass", fs=FS, output="sos"),
}
_NOTCH = [ss.iirnotch(f, 30, FS) for f in (50, 60)]


def filter_channel(x, kind):
    """Zero-phase filtering of one channel; ``kind`` is "ecg", "pleth" or "abp"."""
    x = x - np.median(x)
    if kind == "ecg":
        for b, a in _NOTCH:
            x = ss.filtfilt(b, a, x)
    return ss.sosfiltfilt(_SOS[kind], x)


def detect_qrs(x):
    """Boolean mask of QRS times from slope energy over 120 ms.

    Peaks are at least 200 ms apart and at least 0.3 times the 99th percentile
    of the energy. The detector gives beat *times* only, never beat types.
    """
    energy = np.convolve(np.diff(x, prepend=x[0]) ** 2, np.ones(30) / 30, "same")
    mask = np.zeros(len(x), bool)
    if energy.max() > 0:
        mask[ss.find_peaks(energy, distance=50, height=0.3 * np.percentile(energy, 99))[0]] = True
    return mask


def reference_beat(reference):
    """Median of the aligned beats (200 ms) in the reference interval, or ``None`` with fewer than five beats."""
    beats = []
    for p in np.flatnonzero(detect_qrs(reference)):
        lo = max(p - 12, 0)
        a = lo + int(np.argmax(np.abs(reference[lo:p + 13])))
        if a >= 25 and a + 25 <= len(reference):
            beats.append(reference[a - 25:a + 25])
    return np.median(beats, 0) if len(beats) >= 5 else None


def patient_similarity(segment, n):
    """Similarity of each of the last ``n`` samples to the patient's own beat.

    Every 200 ms segment of the window is centred, normalised and multiplied by
    the normalised reference beat, which gives a correlation in [-1, 1] per
    sample. Returns ``(similarity, available)``.
    """
    beat = reference_beat(segment[:-n])
    if beat is None:
        return np.zeros(n, np.float32), 0.0
    beat = beat - beat.mean()
    norm = np.linalg.norm(beat)
    if norm < 1e-6:
        return np.zeros(n, np.float32), 0.0
    unfolded = np.lib.stride_tricks.sliding_window_view(np.pad(segment[-n:], 25, mode="edge"), 50)[:n]
    unfolded = unfolded - unfolded.mean(1, keepdims=True)
    s = unfolded @ (beat / norm) / (np.linalg.norm(unfolded, axis=1) + 1e-6)
    return s.astype(np.float32), 1.0


def qrs_widths(x, mask):
    """Approximate QRS width (ms) at each detected beat. Used for analysis only, never as a network input."""
    w = np.zeros(len(x), np.float32)
    for p in np.flatnonzero(mask):
        lo, hi = max(p - 30, 0), min(p + 30, len(x))
        a = lo + int(np.argmax(np.abs(x[lo:hi])))
        y = np.abs(x - np.median(x[max(a - 75, 0):a + 75]))
        threshold = 0.3 * y[a]
        left = right = a
        while left > max(a - 50, 0) and y[left] > threshold:
            left -= 1
        while right < min(a + 50, len(x) - 1) and y[right] > threshold:
            right += 1
        w[p] = (right - left) / FS * 1000
    return w


def beat_descriptors(alarm):
    """Hand-crafted descriptors of the alarm window, for gradient boosting and error analysis."""
    x, available = alarm["signals"][:, -WINDOW:], alarm["signal_mask"]
    mask, sim = alarm["qrs"][-WINDOW:], alarm["similarity"][:, -WINDOW:]
    ref, widths = alarm["reference_mask"], alarm["widths"][-WINDOW:]
    p = np.flatnonzero(mask)
    rr = np.diff(p) / FS
    nan = np.nan
    f = {
        "beats_per_s": len(p) / 10,
        "rr_mean": rr.mean() if len(rr) else nan,
        "rr_sd": rr.std() if len(rr) > 1 else nan,
        "rr_min": rr.min() if len(rr) else nan,
        "max_rate_5_beats": 60 * 4 / np.convolve(rr, np.ones(4), "valid").min() if len(rr) >= 4 else nan,
    }
    w = widths[p]
    f["width_median"] = np.median(w) if len(w) else nan
    f["width_max"] = w.max() if len(w) else nan
    f["share_wide_beats"] = (w > 100).mean() if len(w) else nan

    lead = 0 if ref[0] else 1 if ref[1] else None
    if lead is not None and len(p):
        s = np.array([sim[lead, max(q - 10, 0):q + 10].max() for q in p])
        run = longest = 0
        for k in range(len(p)):
            run = run + 1 if s[k] < 0.6 and (k == 0 or rr[k - 1] < 0.6) else 0
            longest = max(longest, run)
        f.update(similarity_min=s.min(), similarity_mean=s.mean(), share_unlike_beats=(s < 0.6).mean(),
                 longest_fast_unlike_run=longest)
    else:
        f.update(similarity_min=nan, similarity_mean=nan, share_unlike_beats=nan, longest_fast_unlike_run=nan)

    f.update(has_pleth=available[2], has_abp=available[3], ecg_leads=available[0] + available[1],
             has_reference=float(ref.max() > 0))
    pulse = 3 if available[3] else 2 if available[2] else None
    if pulse is not None:
        y = x[pulse] / (x[pulse].std() + 1e-6)
        f["pulse_sd_ratio_late_early"] = y[-1250:].std() / (y[:1250].std() + 1e-6)
        f["pulse_peaks_per_s"] = len(ss.find_peaks(y, distance=75, prominence=0.5)[0]) / 10
    else:
        f["pulse_sd_ratio_late_early"] = f["pulse_peaks_per_s"] = nan
    e = x[0] if available[0] else x[1]
    f["ecg_noise_index"] = np.diff(e, 2).std() / (e.std() + 1e-6)
    return f
