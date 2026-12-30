# Method

PRB-Net verifies a ventricular tachycardia (VT) alarm from signals recorded **before** the alarm. This page follows the
data through the network and points to the code for each step.

## 1. Input

| Part | Length | Use |
|---|---|---|
| Reference interval | 29.5 s | the patient's own beat |
| Margin | 0.5 s | random shift in training |
| Alarm window | 10 s, 2500 samples at 250 Hz | classification |

Two ECG leads, finger pulse (PLETH) and arterial pressure (ABP) are filtered with zero phase inside this segment. A missing
channel is set to zero and marked in a mask, so the network can tell a missing signal from a flat one.

The network input **U** has 12 channels: 4 signals, 2 similarity traces, 4 signal masks and 2 reference masks.
Code: [`prbnet/data.py`](../prbnet/data.py), [`prbnet/signals.py`](../prbnet/signals.py).

## 2. Patient-referenced similarity

<p align="center"><img src="../assets/similarity.png" width="520" alt="Reference beats are aligned and reduced to a median beat; the alarm window is unfolded; both are normalised and multiplied"></p>

1. A slope-energy detector finds QRS times $d_m$ in the reference interval.
2. Each beat is aligned to its largest deflection within ±48 ms, and the sample-wise **median** of the 200 ms beats gives $\mathbf{b}$. At least five beats are required.
3. The alarm window is unfolded into one 200 ms segment per sample.
4. Segments and reference are centred, scaled to unit length and multiplied:

$$s(t)=\frac{\sum_j \tilde w_t(j)\,\tilde b(j)}{\lVert\tilde w_t\rVert\,\lVert\tilde b\rVert+\varepsilon}\in[-1,1]$$

The trace shows *when* the morphology departs from the patient's baseline. It has no trainable parameters.
Code: `patient_similarity` in [`prbnet/signals.py`](../prbnet/signals.py).

## 3. Shared encoder

| Stage | Channels | Frames |
|---|---:|---:|
| Convolution, kernel 15 | 48 | 2500 |
| SE-residual block, stride 2 | 64 | 1250 |
| SE-residual block, stride 5 | 96 | 250 |
| SE-residual block | 128 | 250 |
| SE-residual block, dilation 2 (twice) | 128 | 250 |

The output **H** has one frame per 40 ms. Average pooling and a linear layer give the pooled logit $z_{\mathrm{avg}}$.

## 4. Timing-gated beat evidence

<p align="center"><img src="../assets/evidence.png" width="520" alt="The local head and the timing head are multiplied per frame and accumulated by noisy-OR"></p>

**Timing head.** A 1 × 1 convolution maps **H** to a beat probability $p_k$ per frame. Detected QRS times supervise it, so the
encoder learns *where* beats occur. The target carries no information on beat type.

**Local head.** A small convolutional branch reads the ECG, its similarity traces and their masks with a receptive field of
280 ms and returns a response $q_k$. Pulse channels are withheld, since QRS morphology is an electrical property. This head
is trained **only through the alarm label**.

**Gating and accumulation.** Evidence arises where a beat is likely *and* its morphology resembles that of true alarms:

$$v_k=p_k\,q_k,\qquad P_{\mathrm{any}}=1-\prod_{k=1}^{250}(1-v_k),\qquad \ell_{\mathrm{event}}=\log\frac{P_{\mathrm{any}}}{1-P_{\mathrm{any}}}$$

$$z=z_{\mathrm{avg}}+\mathrm{softplus}(\alpha)\,\mathrm{clip}(\ell_{\mathrm{event}},-60,60)+\gamma,\qquad \hat p=\sigma(z)$$

The evidence is thus a term of the decision and can be displayed beside the ECG.
Code: `LocalHead`, `NoisyOr` and `AlarmNet` in [`prbnet/models.py`](../prbnet/models.py).

## 5. Training

$$\mathcal L=\mathcal L_{\mathrm{alarm}}+0.5\,\mathcal L_{\mathrm{beat}}$$

$\mathcal L_{\mathrm{alarm}}$ is the binary cross-entropy with smoothed labels, and $\mathcal L_{\mathrm{beat}}$ the cross-entropy of
the beat probability with a positive-class weight of 4.

| Setting | Value |
|---|---|
| Optimiser | AdamW, weight decay 0.01, one-cycle schedule with maximum 2 × 10⁻³ |
| Epochs, batch | 30, 96 |
| Augmentation | shift, gain, noise, drift, electrode artefact, missing sensors |
| Selection | best epoch on 10% of the training records |
| Ensemble | 5 folds × 3 seeds |

## 6. Statistics

- Whole patient **records** are resampled, because alarms from one record are correlated.
- PRB-Net is compared with every alternative on the same 10,000 resamples; *p* values are Holm-adjusted over eleven comparisons per metric and dataset.
- Thresholds come from development predictions only. Their stability is examined by selecting them again on 1,000 resampled development sets.
- DeLong and McNemar tests treat alarms as independent and are reported as secondary analyses.

Code: [`prbnet/metrics.py`](../prbnet/metrics.py), [`scripts/analyze.py`](../scripts/analyze.py).
