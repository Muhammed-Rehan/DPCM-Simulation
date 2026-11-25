# End-to-End DPCM Simulation in Python

**Subject:** Analog and Digital Communications
**Topic:** Differential Pulse Code Modulation (DPCM) — transmitter, channel and receiver simulated end to end.

---

## 1. Objective

To simulate a complete DPCM communication link in Python:

1. **Transmitter** – predict each sample, quantize the *prediction error*, and convert it to a bit stream.
2. **Channel** – ideal, binary symmetric channel (BSC), or BPSK over AWGN.
3. **Receiver** – recover the quantized error from the bits and rebuild the signal.

and to measure how much better DPCM performs than ordinary PCM at the same bit rate.

---

## 2. Theory in brief

Neighbouring samples of a band-limited signal (speech, audio) are strongly correlated. Instead of
coding `x[n]` itself, DPCM codes only the *unpredictable part* — the difference between the sample
and a prediction of it. That difference has a much smaller variance, so for the same number of bits
the quantization step is smaller and the SNR is higher.

### Transmitter (closed-loop)

```
                 +                         e[n]                     e_q[n]
 x[n] ---------> (+) ------------------> [Quantizer] ----+----------------> index -> b bits -> channel
                  ^ -                                    |
                  |                                      v
              x_pred[n]  <---- [Predictor] <---- x_rec[n] = x_pred[n] + e_q[n]
```

| Quantity | Equation |
|---|---|
| Prediction | `x_pred[n] = a1·x_rec[n-1] + a2·x_rec[n-2] + … + ap·x_rec[n-p]` |
| Prediction error | `e[n] = x[n] − x_pred[n]` |
| Quantized error | `e_q[n] = Q(e[n])` |
| Reconstruction | `x_rec[n] = x_pred[n] + e_q[n]` |

The predictor uses the **reconstructed** samples `x_rec` (not the original `x`). This is the key idea
of closed-loop DPCM: the receiver only ever has `x_rec`, so the transmitter must predict from the
same data. It also stops the quantization errors from accumulating — the overall error is
`x[n] − x_rec[n] = e[n] − e_q[n]`, i.e. just the quantizer error of that one sample.

### Receiver

```
 bits -> index -> e_q[n] ---> (+) ---> x_rec[n]  (output)
                               ^
                               |
                           x_pred[n] <---- [Predictor] <---- x_rec[n]
```

The receiver contains an identical predictor. On an error-free channel its output is identical to the
transmitter's local reconstruction (the program asserts this).

### Predictor design

The coefficients are the minimum mean-square-error linear predictor, obtained from the autocorrelation
`R(k)` by solving the Yule–Walker (Wiener–Hopf) equations `R·a = r`. They are computed once and are assumed
known to the receiver (sent as side information). The first `p` samples are sent unquantized as a start-up header.

### Quantizer

`b`-bit uniform **mid-rise** quantizer with `L = 2^b` levels over `[−vmax, +vmax]`, step size `Δ = 2·vmax / L`.
`vmax` is the peak of the prediction error. Each quantizer index is mapped to a `b`-bit natural binary word.

### Performance measures

* **Prediction gain** `Gp = σx² / σe²` (dB) – how much the predictor reduces the signal variance.
* **SQNR** `= Σx² / Σ(x − x̂)²` (dB).
* Ideal DPCM gain over PCM ≈ `Gp`.

### Channel models

* **BSC** – every bit is flipped independently with probability `p`.
* **BPSK/AWGN** – bits mapped to ±1, Gaussian noise added with `σ² = 1 / (2·Eb/N0)`, hard-decision detection.
  Theoretical BER = `½·erfc(√(Eb/N0))`; the simulation reproduces this curve.

---

## 3. Project structure

```
dpcm_project/
├── dpcm.py            # building blocks: signals, MP3/WAV loading, predictor, quantizer, Tx, channels, Rx, metrics
├── main.py            # runs the end-to-end simulation, sweeps and plots
├── requirements.txt   # numpy, matplotlib (miniaudio optional, for MP3 input)
├── README.md          # this file
├── docs/              # DPCM_Presentation.pptx, DPCM_Presentation_Speech.docx, DPCM_Project_Report.docx
├── results/                 # default run (ideal channel): plots, original.wav / received.wav, console output
└── results_noisy_example/   # example run with channel noise ON (BPSK/AWGN, Eb/N0 = 5 dB)
```

---

## 4. How to run

```bash
pip install -r requirements.txt

python main.py                                   # speech-like signal, 3 bits, order-2 predictor
python main.py --signal sine --bits 4 --order 1  # different signal / parameters
python main.py --signal sine --freq 1000         # sine wave at a chosen frequency (Hz, must be below fs/2)
python main.py --noise awgn --ebn0 6             # channel noise ON: BPSK over AWGN at Eb/N0 = 6 dB
python main.py --noise bsc --ber 0.001           # channel noise ON: random bit flips, probability 0.001
python main.py --noise off                       # channel noise OFF (ideal channel, the default)
python main.py --signal wav --wav input.wav --seconds 2   # your own 16-bit WAV file
python main.py --no-sweeps                       # skip the parameter sweeps (faster)
```

### Channel noise: switch it on, off, or vary it

The channel sits between the DPCM transmitter and receiver and corrupts the transmitted **bits**. Choose it with `--noise`:

| Option | Meaning |
|---|---|
| `--noise off` | ideal channel, no errors (the **default**) |
| `--noise awgn --ebn0 <dB>` | BPSK over additive white Gaussian noise. **Lower Eb/N0 = noisier.** Default level 6 dB |
| `--noise bsc --ber <p>` | binary symmetric channel: every bit is flipped with probability `p`. Default `0.001` |
| `--seed <n>` | different random noise realisation (same level, different error positions) |

Examples: `--noise awgn --ebn0 10` (almost clean), `--noise awgn --ebn0 4` (very noisy), `--noise off` (clean).
The older forms `--ebn0 6` and `--ber 0.001` (without `--noise`) still work and switch the matching noise on.
If `--noise off` is given, any level options are ignored.

**Choosing a noise level.** For the default 8 kHz speech-like signal (24 000 bits), Eb/N0 of about 4 to 8 dB shows
the effect clearly. For CD-rate music (44.1 kHz, 6 bits per sample, about 1.6 million bits per 6 s) the transition
from "ruined" to "clean" lies around **Eb/N0 = 9 to 11 dB**, because even a very small BER hits a long recording.
Lower values give mostly noise.

The console summary reports the number of bit errors and how many received code words (samples) were corrupted.
When noise is ON the program also writes `10_channel.png` and `11_error_propagation.png` (see the plot list below).

### Running DPCM on an MP3 file and listening to the result

```bash
pip install miniaudio                            # one-time: MP3 decoder (see note below)

python main.py --signal mp3 --mp3 song.mp3 --bits 6 --order 4 --play
python main.py --signal mp3 --mp3 song.mp3 --start 30 --seconds 15 --bits 5 --order 4
```

What happens: the MP3 is decoded, the stereo channels are averaged to **mono**, and the chosen
excerpt (`--start`, `--seconds`; default first 10 s) goes through the full transmitter → channel → receiver chain
at the file's **original sampling rate**. Two WAV files are written to `results/`:

| File | Content |
|---|---|
| `original.wav` | the (mono) excerpt that went into the transmitter |
| `received.wav` | the output of the DPCM receiver — **this is what you listen to** |

Add `--play` to hear the original followed by the DPCM output straight away (uses `winsound` on Windows,
`afplay` on macOS, `paplay`/`aplay`/`ffplay` on Linux). If no player is found, just open the two WAV files
in any media player.

**MP3 decoding.** Python cannot decode MP3 on its own, so `dpcm.py` tries, in order: `miniaudio`
(`pip install miniaudio`, nothing else needed), `soundfile` (`pip install soundfile`) and the `ffmpeg`
command-line program (if it is installed and on the PATH). Any one of them is enough.

**What to try**
* `--bits 2 / 4 / 6 / 8` — hear the quantization noise fall as the bits increase (roughly 6 dB per bit).
* Compare against plain PCM at the same bits using the printed SQNR numbers.
* `--noise awgn --ebn0 11`, then `10` and `9` — hear the output go from clean to damaged as the channel gets noisier (or `--noise bsc --ber 1e-5` / `1e-4`).
* `--vmax-percentile 99.9` — a finer quantizer step for music with occasional loud transients.

| Option | Meaning | Default |
|---|---|---|
| `--signal` | `sine`, `multitone`, `speech`, `wav`, `mp3` | `speech` |
| `--wav` / `--mp3` | path to the input file (with `--signal wav` / `--signal mp3`) | – |
| `--start` | start position inside the WAV/MP3 file (seconds) | `0` |
| `--seconds` | duration to simulate | `1` (synthetic), `10` (files) |
| `--fs` | sampling rate for synthetic signals | `8000` |
| `--freq` | sine frequency in Hz (with `--signal sine`; must be below `fs/2`) | `300` |
| `--bits` | bits per sample | `3` |
| `--order` | predictor order `p` | `2` |
| `--vmax-percentile` | quantizer range = this percentile of `|e|` (100 = peak) | `100` |
| `--noise` | `off`, `awgn` or `bsc` (channel noise) | `off` (or inferred from `--ebn0` / `--ber`) |
| `--ebn0` | noise level for `awgn`: Eb/N0 in dB (lower = noisier) | `6` when `--noise awgn` |
| `--ber` | noise level for `bsc`: bit-flip probability | `0.001` when `--noise bsc` |
| `--seed` | random seed of the channel noise | `1` |
| `--zoom-start` | start time (s) of the window shown in the waveform plots | automatic |
| `--zoom-len` | number of samples shown in the waveform plots | `200` |
| `--play` | play original, then DPCM output | off |
| `--out` | output folder | `results` |
| `--no-sweeps` | skip the parameter sweeps | off |

For long recordings the parameter sweeps (plots 03–06 and 12) are run on an excerpt of at most 24 000 samples (about 0.5 s of
CD-rate audio) taken from the middle of the signal so that they finish quickly; the main run and the WAV files use the full selected excerpt.

---

## 5. Results (default run: speech-like signal, 8 kHz, 3 bits/sample, order 2)

| Metric | Value |
|---|---|
| Bit rate | 24 kbit/s |
| Predictor coefficients | a1 = 1.7275, a2 = −0.7875 |
| Prediction gain | 14.02 dB |
| **DPCM SQNR** | **24.03 dB** |
| PCM SQNR (same 3 bits) | 15.11 dB |
| **DPCM advantage** | **≈ 8.9 dB** |

SQNR versus number of bits (error-free channel):

| bits | DPCM (dB) | PCM (dB) |
|---|---|---|
| 1 | 10.29 | 3.51 |
| 2 | 17.82 | 8.91 |
| 3 | 24.03 | 15.11 |
| 4 | 30.08 | 21.21 |
| 5 | 36.07 | 26.95 |
| 6 | 42.11 | 32.98 |
| 7 | 48.20 | 39.02 |
| 8 | 54.19 | 45.07 |

Prediction gain and SQNR against predictor order (3 bits, error-free channel):

| order | gain (dB) | DPCM SQNR (dB) |
|---|---|---|
| 1 | 10.91 | 18.42 |
| 2 | 14.02 | 24.03 |
| 3 | 14.23 | 26.08 |
| 4 | 14.32 | 26.20 |
| 5 | 15.18 | 27.19 |
| 6 | 15.43 | 27.31 |
| 7 | 15.53 | 27.52 |
| 8 | 15.59 | 27.47 |

End-to-end SNR over BPSK/AWGN (order 2, 3 bits, seed 1, one noise realisation):

| Eb/N0 (dB) | theoretical BER | bit errors (of 23 994) | SNR (dB) |
|---|---|---|---|
| 0 | 7.9e-2 | 1809 | −4.42 |
| 2 | 3.8e-2 | 870 | −1.46 |
| 4 | 1.3e-2 | 293 | 2.93 |
| 6 | 2.4e-3 | 51 | 10.47 |
| 8 | 1.9e-4 | 2 | 22.35 |
| 10 | 3.9e-6 | 0 | 24.03 |

The noisy example (`--noise awgn --ebn0 5`) gave 144 bit errors (BER 6.0e-3), 143 of 7998 code words corrupted, and an end-to-end SNR of 5.69 dB.

Plots in `results/` (the program writes all of them; 10 and 11 only when channel noise is ON):

| File | Shows |
|---|---|
| `01_waveforms.png` | **the whole chain in five panels:** original signal, quantized error at the transmitter, quantized error at the receiver (channel-corrupted samples marked with red crosses), reconstructed signal, reconstruction error |
| `02_histograms.png` | amplitude histograms of `x[n]` and `e[n]` (prediction narrows the distribution) and how often each quantizer level is used |
| `03_snr_vs_bits.png` | DPCM vs PCM SQNR as bits per sample increase |
| `04_snr_vs_order.png` | effect of predictor order on prediction gain and SQNR |
| `05_snr_vs_ber.png` | end-to-end SNR vs channel BER for predictor orders 1, 2, 4 (and the selected one): the robustness trade-off |
| `06_link_vs_ebn0.png` | simulated vs theoretical BPSK BER, and DPCM SNR vs Eb/N0 |
| `07_prediction.png` | predictor output vs the actual signal, and the prediction error left to transmit |
| `08_quantizer.png` | quantizer input-output staircase with the actual samples, and the quantization-error histogram (compared with `step²/12`) |
| `09_spectrum.png` | spectra of the signal, the prediction error and the reconstruction error |
| `10_channel.png` | *(noise ON)* transmitted BPSK symbols vs noisy received values with bit errors marked, and the histogram of received values (two Gaussian clouds, threshold at 0) with measured vs theoretical BER |
| `11_error_propagation.png` | *(noise ON)* receiver output vs what it should be, and their difference: each channel error rings through the predictor and slowly dies away |
| `12_noise_levels.png` | the same signal received at ideal, 10, 6, 4 and 2 dB Eb/N0, with BER and SNR for each |

Use `--zoom-start` and `--zoom-len` to choose which part of the signal appears in plots 01, 07 and 12.
A ready-made noisy example (Eb/N0 = 5 dB) is in `results_noisy_example/`.

`original.wav` and `received.wav` can be played to hear the result.

### Observations

* DPCM beats PCM by roughly the prediction gain (≈ 9 dB here, i.e. about 1.5 extra bits' worth of quality) at the same bit rate; the same quality as 3-bit PCM needs only ≈ 2 bits with DPCM.
* The biggest improvement comes from going from order 1 to order 2; higher orders give diminishing returns.
* Each extra bit adds ≈ 6 dB, the usual `6.02·b` rule.
* DPCM is sensitive to channel errors: a wrong bit corrupts `e_q[n]` and, because the predictor feeds back
  its own output, the error spreads to following samples (it decays because the predictor is stable).
  A single most-significant-bit error causes a large error. In the noisy-channel runs the end-to-end SNR drops sharply
  compared to the error-free value (e.g. ≈ 24 dB → ≈ 4.7 dB at BER ≈ 1 %).
* **Predictor order can trade quality for robustness.** On a synthetic music-like test clip (6 bits, BER = 10⁻⁴) the end-to-end SNR was
  about 10.7 dB with an order-1 predictor but only about 6.5 dB with order 4, even though order 4 gives the higher
  SNR on a clean channel. A stronger predictor has poles closer to the unit circle, so a wrong bit "rings" for longer in the
  receiver. This is why practical DPCM/ADPCM systems use leaky predictors or error protection. The effect depends on the signal and
  operating point: on the default speech-like signal (3 bits, BSC) orders 1, 2 and 4 gave about 11.7, 13.8 and 14.5 dB at BER = 10⁻³,
  so there the higher order was slightly *better*.
* **DPCM is not a compression scheme like MP3.** DPCM still sends `b` bits for every sample (6 bits × 44.1 kHz ≈ 265 kbit/s
  per channel), whereas a typical MP3 uses about 128 kbit/s for both channels. DPCM's benefit is better quality than PCM at the same
  bit rate, or the same quality with fewer bits per sample.

---

## 6. Assumptions and limitations

* Predictor coefficients and `vmax` are known at the receiver (side information); the first `p` samples are sent without quantization.
* Fixed (non-adaptive) predictor and quantizer — no adaptive DPCM (ADPCM).
* Natural binary mapping of quantizer indices; no channel coding or Gray coding.
* The "speech-like" test signal is synthetic; use `--signal wav` or `--signal mp3` for real audio.
* Audio files are converted to mono (channel average) before processing; the sampling rate is not changed.
* The whole excerpt is processed in memory with a per-sample Python loop (about 0.5 s per 5 s of CD-quality audio); keep `--seconds` to a minute or two.

## 7. Documentation for presentation

The `docs/` folder contains the slide deck (`DPCM_Presentation.pptx`), a speaker script with demo cues
(`DPCM_Presentation_Speech.docx`) and the full project report (`DPCM_Project_Report.docx`).

## 8. Possible extensions

* Adaptive quantizer / predictor (ADPCM).
* Gray-coded indices, or error-protection codes to improve robustness to bit errors.
* Non-uniform (µ-law) quantizer for the prediction error.
* Leaky predictors to limit error propagation.
* Compare with delta modulation (1-bit, order-1 DPCM).
