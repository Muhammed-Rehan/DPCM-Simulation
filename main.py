"""
main.py - Run the end-to-end DPCM simulation and generate all plots/results.
 
Examples
--------
    python main.py                                  # speech-like signal, 3 bits, order 2, ideal channel
    python main.py --signal sine --bits 4 --order 1
    python main.py --signal sine --freq 1000        # sine wave at a chosen frequency (Hz)
    python main.py --noise awgn --ebn0 6            # BPSK over AWGN at Eb/N0 = 6 dB
    python main.py --noise bsc --ber 0.001          # binary symmetric channel, bit-flip probability 0.001
    python main.py --noise off                      # ideal channel (default)
    python main.py --signal wav --wav input.wav --seconds 2
    python main.py --signal mp3 --mp3 song.mp3 --seconds 10 --bits 6 --play
    python main.py --zoom-start 0.2 --zoom-len 300  # choose the part of the signal shown in the waveform plots
"""
 
from __future__ import annotations
 
import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
 
import matplotlib
matplotlib.use("Agg")                       # works without a display
import matplotlib.pyplot as plt
import numpy as np
 
import dpcm as D
 
SWEEP_MAX_SAMPLES = 24000          # parameter sweeps use at most this many samples (keeps them quick)
DEFAULT_EBN0_DB = 6.0              # used when --noise awgn is given without --ebn0
DEFAULT_BER = 1e-3                 # used when --noise bsc is given without --ber
 
 
# --------------------------------------------------------------------------- #
# One complete transmitter -> channel -> receiver run
# --------------------------------------------------------------------------- #
@dataclass
class LinkResult:
    tx: D.TxResult
    rx: D.RxResult
    rx_bits: np.ndarray
    tx_symbols: np.ndarray | None      # BPSK symbols sent (AWGN only)
    soft: np.ndarray | None            # noisy values seen by the demodulator (AWGN only)
    bit_errors: int
 
    @property
    def x_hat(self):
        return self.rx.x_out
 
 
def run_link(x, bits, order, ber=0.0, ebn0=None, seed=1, vmax_percentile=100.0, tx=None):
    """Transmit x, pass the bits through the channel, receive.
 
    ebn0 (dB) -> BPSK over AWGN with hard decisions;  ber > 0 -> binary symmetric channel;
    neither -> ideal channel.  A precomputed transmitter result can be passed in as `tx`.
    """
    rng = np.random.default_rng(seed)
    if tx is None:
        tx = D.dpcm_transmit(x, bits=bits, order=order, vmax_percentile=vmax_percentile)
    tx_sym = soft = None
    if ebn0 is not None:
        tx_sym, soft = D.bpsk_awgn_soft(tx.bitstream, ebn0, rng)
        rx_bits = (soft > 0).astype(np.uint8)
    elif ber > 0:
        rx_bits = D.binary_symmetric_channel(tx.bitstream, ber, rng)
    else:
        rx_bits = tx.bitstream.copy()
    rx = D.dpcm_receive_detailed(rx_bits, tx.params)
    return LinkResult(tx, rx, rx_bits, tx_sym, soft, int(np.sum(rx_bits != tx.bitstream)))
 
 
def zoom_window(n, order, fs, zoom_start, zoom_len, is_file):
    """Sample range shown in the waveform plots."""
    zoom_len = int(min(zoom_len, n))
    if zoom_start is not None:
        start = int(zoom_start * fs)
    else:
        start = n // 2 if is_file else order + 400
    start = max(0, min(start, n - zoom_len))
    return start, slice(start, start + zoom_len)
 
 
def _save(fig, outdir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, name), dpi=150)
    plt.close(fig)
 
 
# --------------------------------------------------------------------------- #
# Plot 01 - the whole signal chain
# --------------------------------------------------------------------------- #
def plot_waveforms(x, link, fs, order, outdir, s, noise_label):
    tx, rx = link.tx, link.rx
    t = np.arange(len(x)) / fs
    x_hat = link.x_hat
    n_idx = np.flatnonzero(tx.indices != rx.indices) + order      # samples whose index was corrupted
    n_idx = n_idx[(n_idx >= s.start) & (n_idx < s.stop)]
 
    fig, ax = plt.subplots(5, 1, figsize=(10.5, 12.5), sharex=True)
 
    ax[0].plot(t[s], x[s], color="tab:blue")
    ax[0].set_title("1. Original signal x[n]  (transmitter input)")
 
    ax[1].plot(t[s], tx.error[s], color="0.65", lw=1, label="prediction error e[n] (before quantizer)")
    ax[1].step(t[s], tx.error_q[s], where="mid", color="tab:green", label="quantized error e_q[n] TRANSMITTED")
    ax[1].set_title("2. Quantized prediction error at the transmitter")
    ax[1].legend(loc="upper right", fontsize=8)
 
    ax[2].step(t[s], rx.error_q[s], where="mid", color="tab:purple", label="quantized error e_q'[n] RECEIVED")
    if len(n_idx):
        ax[2].plot(t[n_idx], rx.error_q[n_idx], "rx", ms=9, mew=2,
                   label="corrupted by channel errors")
        ax[2].set_title(f"3. Quantized prediction error at the receiver  ({noise_label})")
    else:
        ax[2].set_title(f"3. Quantized prediction error at the receiver  ({noise_label}: "
                        "identical to the transmitted one in this window)")
    ax[2].legend(loc="upper right", fontsize=8)
 
    ax[3].plot(t[s], x[s], color="0.7", lw=1, label="original x[n]")
    ax[3].step(t[s], x_hat[s], where="mid", color="tab:orange", label="reconstructed x^[n]")
    ax[3].set_title("4. Reconstructed signal at the receiver output")
    ax[3].legend(loc="upper right", fontsize=8)
 
    ax[4].plot(t[s], x[s] - x_hat[s], color="crimson")
    ax[4].set_title("5. Reconstruction error  x[n] - x^[n]")
    ax[4].set_xlabel("time (s)")
 
    for a in ax:
        a.grid(alpha=0.3)
    _save(fig, outdir, "01_waveforms.png")
 
 
# --------------------------------------------------------------------------- #
# Plot 02 - amplitude distributions
# --------------------------------------------------------------------------- #
def plot_histograms(x, tx, order, outdir):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
    ax[0].hist(x[order:], bins=80, color="steelblue")
    ax[0].set_title(f"x[n]   (variance = {np.var(x):.4f})")
    ax[1].hist(tx.error[order:], bins=80, color="darkorange")
    ax[1].set_title(f"e[n]   (variance = {np.var(tx.error[order:]):.5f})")
    L = 2 ** tx.params.bits
    counts = np.bincount(tx.indices, minlength=L)
    ax[2].bar(np.arange(L), counts, color="seagreen")
    ax[2].set_title(f"quantizer levels used ({L} levels)")
    ax[2].set_xlabel("level index")
    ax[0].set_xlabel("amplitude")
    ax[1].set_xlabel("amplitude")
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle("Prediction concentrates the amplitude distribution around zero")
    _save(fig, outdir, "02_histograms.png")
 
 
# --------------------------------------------------------------------------- #
# Plots 03-06 - parameter sweeps
# --------------------------------------------------------------------------- #
def plot_snr_vs_bits(x, order, outdir, max_bits=8):
    bits_list = np.arange(1, max_bits + 1)
    s_dpcm, s_pcm = [], []
    for b in bits_list:
        tx = D.dpcm_transmit(x, bits=int(b), order=order)
        s_dpcm.append(D.snr_db(x, tx.x_rec, skip=order))
        s_pcm.append(D.snr_db(x, D.pcm_roundtrip(x, int(b))))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(bits_list, s_dpcm, "o-", label=f"DPCM (order {order})")
    ax.plot(bits_list, s_pcm, "s--", label="PCM")
    ax.set_xlabel("bits per sample")
    ax.set_ylabel("SQNR (dB)")
    ax.set_title("Quantization SNR vs bits per sample (error-free channel)")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, outdir, "03_snr_vs_bits.png")
    return bits_list, np.array(s_dpcm), np.array(s_pcm)
 
 
def plot_snr_vs_order(x, bits, outdir, max_order=8):
    orders = np.arange(1, max_order + 1)
    gains, snrs = [], []
    for p in orders:
        tx = D.dpcm_transmit(x, bits=bits, order=int(p))
        gains.append(D.prediction_gain_db(x, tx.error, skip=int(p)))
        snrs.append(D.snr_db(x, tx.x_rec, skip=int(p)))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(orders, gains, "o-", label="prediction gain (var x / var e)")
    ax.plot(orders, snrs, "s-", label=f"SQNR of DPCM ({bits} bits)")
    ax.set_xlabel("predictor order p")
    ax.set_ylabel("dB")
    ax.set_title("Effect of predictor order")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, outdir, "04_snr_vs_order.png")
 
 
def plot_snr_vs_ber(x, bits, order, outdir, trials=3):
    """End-to-end SNR vs channel BER for several predictor orders (shows the robustness trade-off)."""
    bers = np.logspace(-5, -1, 7)
    orders = sorted({1, 2, 4, order})
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for p in orders:
        tx = D.dpcm_transmit(x, bits=bits, order=p)            # transmitter does not depend on the channel
        clean = D.snr_db(x, tx.x_rec, skip=p)
        vals = [np.mean([D.snr_db(x, run_link(x, bits, p, ber=b, seed=sd, tx=tx).x_hat, skip=p)
                         for sd in range(trials)]) for b in bers]
        line, = ax.semilogx(bers, vals, "o-", label=f"order {p}" + ("  (selected)" if p == order else ""))
        ax.axhline(clean, color=line.get_color(), ls=":", lw=1)
    ax.set_xlabel("channel bit error rate (BSC)")
    ax.set_ylabel("end-to-end SNR (dB)")
    ax.set_title("Effect of channel errors  (dotted = error-free SNR of that order)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    _save(fig, outdir, "05_snr_vs_ber.png")
 
 
def plot_snr_vs_ebn0(x, bits, order, outdir, trials=3):
    ebn0s = np.arange(0, 11, 1)
    tx = D.dpcm_transmit(x, bits=bits, order=order)
    means, ber_meas, ber_theory = [], [], []
    for e in ebn0s:
        snrs, errs = [], []
        for sd in range(trials):
            lk = run_link(x, bits, order, ebn0=float(e), seed=sd, tx=tx)
            snrs.append(D.snr_db(x, lk.x_hat, skip=order))
            errs.append(lk.bit_errors / len(lk.rx_bits))
        means.append(np.mean(snrs))
        ber_meas.append(np.mean(errs))
        ber_theory.append(D.theoretical_bpsk_ber(float(e)))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    ax[0].semilogy(ebn0s, ber_meas, "o", label="simulated")
    ax[0].semilogy(ebn0s, ber_theory, "-", label="theory: 0.5 erfc(sqrt(Eb/N0))")
    ax[0].set_xlabel("Eb/N0 (dB)")
    ax[0].set_ylabel("BER")
    ax[0].set_title("BPSK over AWGN")
    ax[0].grid(alpha=0.3, which="both")
    ax[0].legend()
    ax[1].plot(ebn0s, means, "o-")
    ax[1].axhline(D.snr_db(x, tx.x_rec, skip=order), color="gray", ls=":", label="error-free")
    ax[1].set_xlabel("Eb/N0 (dB)")
    ax[1].set_ylabel("end-to-end SNR (dB)")
    ax[1].set_title("DPCM link quality vs channel Eb/N0")
    ax[1].grid(alpha=0.3)
    ax[1].legend()
    _save(fig, outdir, "06_link_vs_ebn0.png")
 
 
# --------------------------------------------------------------------------- #
# Plots 07-09 - how the DPCM blocks behave
# --------------------------------------------------------------------------- #
def plot_prediction(x, tx, fs, order, outdir, s):
    t = np.arange(len(x)) / fs
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    ax[0].plot(t[s], x[s], label="actual x[n]")
    ax[0].plot(t[s], tx.prediction[s], "--", label="predicted x_pred[n]")
    ax[0].set_title(f"Predictor output vs actual signal  (order {order})")
    ax[0].legend(loc="upper right")
    ax[1].plot(t[s], tx.error[s], color="darkorange")
    ax[1].set_title("What is left to transmit: prediction error e[n] = x[n] - x_pred[n]")
    ax[1].set_xlabel("time (s)")
    for a in ax:
        a.grid(alpha=0.3)
    _save(fig, outdir, "07_prediction.png")
 
 
def plot_quantizer(tx, order, outdir):
    q = D.UniformQuantizer(tx.params.bits, tx.params.vmax)
    e, eq = tx.error[order:], tx.error_q[order:]
    v = np.linspace(-1.15 * q.vmax, 1.15 * q.vmax, 4000)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    ax[0].plot(v, v, "k:", lw=1, label="ideal (no quantizer)")
    ax[0].step(v, q.decode(q.encode(v)), where="mid", color="tab:green", label="quantizer output")
    sel = np.arange(0, len(e), max(1, len(e) // 400))
    ax[0].plot(e[sel], eq[sel], ".", color="tab:red", ms=3, label="actual samples")
    ax[0].set_xlabel("input: prediction error e[n]")
    ax[0].set_ylabel("output: quantized error e_q[n]")
    ax[0].set_title(f"Quantizer characteristic ({q.bits} bits, {q.levels} levels, step = {q.step:.4f})")
    ax[0].grid(alpha=0.3)
    ax[0].legend()
 
    qerr = e - eq
    ax[1].hist(qerr, bins=60, color="slateblue")
    for edge in (-q.step / 2, q.step / 2):
        ax[1].axvline(edge, color="k", ls="--", lw=1)
    ax[1].set_title(f"Quantization error e - e_q  (dashed: +/- step/2)\n"
                    f"measured variance {np.var(qerr):.2e}   vs   step^2/12 = {q.step ** 2 / 12:.2e}")
    ax[1].set_xlabel("quantization error")
    ax[1].grid(alpha=0.3)
    _save(fig, outdir, "08_quantizer.png")
 
 
def plot_spectrum(x, tx, x_hat, fs, order, outdir):
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for sig, label in ((x[order:], "signal x[n]"),
                       (tx.error[order:], "prediction error e[n]"),
                       ((x - x_hat)[order:], "reconstruction error x - x^")):
        f, p = D.psd_db(sig, fs)
        ax.plot(f, p, label=label)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("power spectral density (dB/Hz)")
    ax.set_title("Spectra: prediction flattens the signal; quantization noise is roughly white")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, outdir, "09_spectrum.png")
 
 
# --------------------------------------------------------------------------- #
# Plots 10-12 - the channel and its consequences
# --------------------------------------------------------------------------- #
def plot_channel(link, s, order, bits, outdir, kind, level, nshow=64):
    tx = link.tx
    first_bit = max(0, (s.start - order) * bits)
    sl = slice(first_bit, first_bit + nshow)
    sent = tx.bitstream[sl].astype(int)
    got = link.rx_bits[sl].astype(int)
    k = np.arange(len(sent))
    wrong = np.flatnonzero(sent != got)
    has_soft = link.soft is not None
 
    fig, ax = plt.subplots(2 if has_soft else 1, 1, figsize=(10.5, 7.5 if has_soft else 3.8))
    ax = np.atleast_1d(ax)
    ax[0].step(k, 2 * sent - 1, where="mid", color="tab:blue", label="transmitted BPSK symbol (+1 / -1)")
    if has_soft:
        ax[0].plot(k, link.soft[sl], ".-", color="tab:orange", lw=0.8, label="received value (signal + noise)")
        ax[0].axhline(0, color="k", lw=0.8)
        ax[0].set_title("BPSK over AWGN: each bit is sent as +1 or -1; the demodulator decides by the sign")
    else:
        ax[0].step(k, 2 * got - 1, where="mid", color="tab:orange", label="received bit (+1 / -1)")
        ax[0].set_title("Binary symmetric channel: bits are flipped at random")
    if len(wrong):
        ax[0].plot(wrong, 2 * sent[wrong] - 1, "rx", ms=11, mew=2, label="bit error")
    ax[0].set_xlabel("bit number")
    ax[0].legend(loc="upper right", fontsize=8)
    ax[0].grid(alpha=0.3)
 
    if has_soft:
        ax[1].hist(link.soft, bins=120, color="tab:orange", alpha=0.85)
        for xv, ls in ((-1, ":"), (1, ":"), (0, "-")):
            ax[1].axvline(xv, color="k", ls=ls, lw=1)
        ber_meas = link.bit_errors / len(link.rx_bits)
        ax[1].set_title(f"Received values: two Gaussian clouds around -1 and +1, decision threshold at 0\n"
                        f"Eb/N0 = {level:g} dB   measured BER = {ber_meas:.2e}   "
                        f"theory = {D.theoretical_bpsk_ber(level):.2e}")
        ax[1].set_xlabel("received value")
        ax[1].grid(alpha=0.3)
    _save(fig, outdir, "10_channel.png")
 
 
def plot_error_propagation(x, link, fs, order, outdir, span=400):
    tx, rx = link.tx, link.rx
    bad = np.flatnonzero(tx.indices != rx.indices) + order
    if not len(bad):
        return False
    n0 = int(bad[0])
    a = max(0, n0 - 40)
    b = min(len(x), a + span)
    t = np.arange(len(x)) / fs
    s = slice(a, b)
    in_win = bad[(bad >= a) & (bad < b)]
 
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    ax[0].plot(t[s], tx.x_rec[s], color="tab:blue", label="transmitter's reconstruction (what the receiver SHOULD output)")
    ax[0].plot(t[s], link.x_hat[s], color="tab:orange", label="receiver output")
    ax[0].set_title("Effect of a channel error on the output")
    ax[0].legend(loc="upper right", fontsize=8)
    ax[1].plot(t[s], link.x_hat[s] - tx.x_rec[s], color="crimson")
    ax[1].set_title("Difference receiver - transmitter: the error spreads over later samples through the predictor")
    ax[1].set_xlabel("time (s)")
    for a_ in ax:
        for n in in_win:
            a_.axvline(t[n], color="k", ls="--", lw=0.8, alpha=0.6)
        a_.grid(alpha=0.3)
    ax[1].text(0.01, 0.95, "dashed lines = samples whose received code word was wrong",
               transform=ax[1].transAxes, va="top", fontsize=8)
    _save(fig, outdir, "11_error_propagation.png")
    return True
 
 
def plot_noise_levels(x, bits, order, fs, outdir, s, ebn0_list=(None, 10, 6, 4, 2), seed=1):
    """The same signal received over channels of decreasing quality."""
    tx = D.dpcm_transmit(x, bits=bits, order=order)
    t = np.arange(len(x)) / fs
    fig, ax = plt.subplots(len(ebn0_list), 1, figsize=(10.5, 2.5 * len(ebn0_list)), sharex=True)
    for a_, e in zip(ax, ebn0_list):
        lk = run_link(x, bits, order, ebn0=e, seed=seed, tx=tx)
        snr = D.snr_db(x, lk.x_hat, skip=order)
        name = "ideal channel" if e is None else f"Eb/N0 = {e} dB"
        a_.plot(t[s], x[s], color="0.7", lw=1)
        a_.step(t[s], lk.x_hat[s], where="mid", color="tab:orange", lw=1)
        a_.set_title(f"{name}:  BER = {lk.bit_errors / len(lk.rx_bits):.1e},  end-to-end SNR = {snr:.1f} dB", fontsize=9)
        a_.grid(alpha=0.3)
    ax[-1].set_xlabel("time (s)")
    fig.suptitle("Received signal (orange) vs original (grey) as the channel gets noisier", y=1.0)
    _save(fig, outdir, "12_noise_levels.png")
 
 
# --------------------------------------------------------------------------- #
# Playback (standard library / system players only)
# --------------------------------------------------------------------------- #
def play_wav(path):
    """Play a WAV file and wait until it finishes. Returns True on success."""
    try:
        if sys.platform.startswith("win"):
            import winsound
            winsound.PlaySound(path, winsound.SND_FILENAME)
            return True
        candidates = (["afplay"] if sys.platform == "darwin"
                      else ["paplay", "aplay", "ffplay"])
        for prog in candidates:
            if shutil.which(prog):
                cmd = [prog, path]
                if prog == "ffplay":
                    cmd = ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path]
                subprocess.run(cmd, check=True)
                return True
    except Exception as exc:
        print(f" [play] failed: {exc}")
        return False
    print(" [play] no audio player found - open the WAV files in the results folder instead.")
    return False
 
 
# --------------------------------------------------------------------------- #
def resolve_noise(args):
    """Turn the --noise / --ebn0 / --ber options into (mode, ber, ebn0, label)."""
    mode = args.noise
    if mode is None:                                   # old-style usage: infer from the level options
        mode = "awgn" if args.ebn0 is not None else "bsc" if args.ber > 0 else "off"
    if mode == "off":
        return "off", 0.0, None, "ideal, noise OFF"
    if mode == "awgn":
        e = args.ebn0 if args.ebn0 is not None else DEFAULT_EBN0_DB
        return "awgn", 0.0, e, f"noise ON: BPSK/AWGN, Eb/N0 = {e:g} dB"
    b = args.ber if args.ber > 0 else DEFAULT_BER
    return "bsc", b, None, f"noise ON: BSC, bit-flip probability = {b:g}"
 
 
def main():
    ap = argparse.ArgumentParser(description="End-to-end DPCM simulation")
    ap.add_argument("--signal", default="speech",
                    choices=["sine", "multitone", "speech", "wav", "mp3"])
    ap.add_argument("--wav", help="path to a 16-bit PCM WAV file (with --signal wav)")
    ap.add_argument("--mp3", help="path to an MP3 file (with --signal mp3)")
    ap.add_argument("--start", type=float, default=0.0,
                    help="where to start in the WAV/MP3 file, in seconds (default 0)")
    ap.add_argument("--seconds", type=float, default=None,
                    help="duration to simulate (default: 1 s synthetic, 10 s for WAV/MP3)")
    ap.add_argument("--fs", type=int, default=8000, help="sampling rate for synthetic signals")
    ap.add_argument("--freq", type=float, default=300.0,
                    help="frequency of the sine wave in Hz (with --signal sine, default 300; "
                         "must be below fs/2)")
    ap.add_argument("--bits", type=int, default=3, help="bits per DPCM sample")
    ap.add_argument("--order", type=int, default=2, help="predictor order")
    ap.add_argument("--vmax-percentile", type=float, default=100.0,
                    help="set quantizer range from this percentile of |error| (default 100 = peak)")
    # ---- channel noise
    ap.add_argument("--noise", choices=["off", "awgn", "bsc"], default=None,
                    help="channel noise: off (ideal), awgn (BPSK over Gaussian noise) or bsc "
                         "(random bit flips). If omitted it is inferred from --ebn0 / --ber.")
    ap.add_argument("--ebn0", type=float, default=None,
                    help=f"noise level for awgn: Eb/N0 in dB, lower = noisier (default {DEFAULT_EBN0_DB:g})")
    ap.add_argument("--ber", type=float, default=0.0,
                    help=f"noise level for bsc: bit-flip probability (default {DEFAULT_BER:g})")
    ap.add_argument("--seed", type=int, default=1, help="random seed of the channel noise")
    # ---- plots / output
    ap.add_argument("--zoom-start", type=float, default=None,
                    help="start time (s) of the window shown in the waveform plots")
    ap.add_argument("--zoom-len", type=int, default=200,
                    help="number of samples shown in the waveform plots (default 200)")
    ap.add_argument("--out", default="results", help="output folder")
    ap.add_argument("--play", action="store_true",
                    help="play the original and then the DPCM output through the speakers")
    ap.add_argument("--no-sweeps", action="store_true", help="skip the parameter sweeps (faster)")
    args = ap.parse_args()
 
    os.makedirs(args.out, exist_ok=True)
    is_file = args.signal in ("wav", "mp3")
    seconds = args.seconds if args.seconds is not None else (10.0 if is_file else 1.0)
    mode, ber, ebn0, noise_label = resolve_noise(args)
 
    # ---- input -------------------------------------------------------------
    source = args.signal
    if args.signal == "wav":
        if not args.wav:
            ap.error("--signal wav needs --wav <file>")
        x, fs = D.load_audio(args.wav, seconds, args.start)
        source = f"WAV file '{os.path.basename(args.wav)}'"
    elif args.signal == "mp3":
        if not args.mp3:
            ap.error("--signal mp3 needs --mp3 <file>")
        try:
            x, fs = D.load_audio(args.mp3, seconds, args.start)
        except (RuntimeError, FileNotFoundError, ValueError) as exc:
            sys.exit(f"\nERROR: {exc}")
        source = f"MP3 file '{os.path.basename(args.mp3)}' (mono mix)"
    else:
        try:
            x, fs = D.make_signal(args.signal, args.fs, seconds, freq=args.freq), args.fs
        except ValueError as exc:
            sys.exit(f"\nERROR: {exc}")
        if args.signal == "sine":
            source = f"sine wave, {args.freq:g} Hz"
 
    # ---- end-to-end run ------------------------------------------------------
    link = run_link(x, args.bits, args.order, ber, ebn0, seed=args.seed,
                    vmax_percentile=args.vmax_percentile)
    tx, rx, x_hat, n_err = link.tx, link.rx, link.x_hat, link.bit_errors
    p = args.order
    snr_dpcm_tx = D.snr_db(x, tx.x_rec, skip=p)
    snr_e2e = D.snr_db(x, x_hat, skip=p)
    snr_pcm = D.snr_db(x, D.pcm_roundtrip(x, args.bits))
    gain = D.prediction_gain_db(x, tx.error, skip=p)
    n_bad_codes = int(np.sum(tx.indices != rx.indices))
 
    print("=" * 62)
    print(" DPCM END-TO-END SIMULATION")
    print("=" * 62)
    print(f" signal            : {source}")
    print(f"                     {len(x)} samples = {len(x) / fs:.2f} s, fs = {fs} Hz")
    print(f" quantizer         : {args.bits} bits/sample  ->  {2 ** args.bits} levels")
    print(f" bit rate          : {args.bits * fs} bit/s")
    print(f" predictor order   : {p}   coefficients = {np.round(tx.params.coeffs, 4)}")
    print(f" quantizer range   : +/- {tx.params.vmax:.4f}   (step = {2 * tx.params.vmax / 2 ** args.bits:.4f})")
    print(f" prediction gain   : {gain:.2f} dB")
    print("-" * 62)
    print(f" channel           : {noise_label}")
    print(f" bits sent / errors: {len(link.rx_bits)} / {n_err}  (BER = {n_err / len(link.rx_bits):.2e})")
    print(f" corrupted samples : {n_bad_codes} of {len(tx.indices)} received code words")
    print("-" * 62)
    print(f" SQNR  DPCM (transmitter local decoder) : {snr_dpcm_tx:6.2f} dB")
    print(f" SNR   DPCM end-to-end (receiver output): {snr_e2e:6.2f} dB")
    print(f" SQNR  PCM, same {args.bits} bits/sample           : {snr_pcm:6.2f} dB")
    print(f" DPCM advantage over PCM (error-free)   : {snr_dpcm_tx - snr_pcm:6.2f} dB")
    print("=" * 62)
 
    if mode == "off":
        assert np.allclose(tx.x_rec, x_hat), "Rx output must match Tx local decoder on a clean channel"
        assert np.allclose(tx.error_q, rx.error_q), "Rx quantized error must match the transmitted one"
        print(" [check] receiver output == transmitter local reconstruction  ->  OK")
 
    # ---- plots & audio files -----------------------------------------------
    start, s = zoom_window(len(x), p, fs, args.zoom_start, args.zoom_len, is_file)
    plot_waveforms(x, link, fs, p, args.out, s, noise_label)
    plot_histograms(x, tx, p, args.out)
    plot_prediction(x, tx, fs, p, args.out, s)
    plot_quantizer(tx, p, args.out)
    plot_spectrum(x, tx, x_hat, fs, p, args.out)
    stale = ["10_channel.png", "11_error_propagation.png"]          # remove results of earlier noisy runs
    for name in stale:
        if os.path.exists(os.path.join(args.out, name)):
            os.remove(os.path.join(args.out, name))
    if mode != "off":
        plot_channel(link, s, p, args.bits, args.out, mode, ebn0)
        if plot_error_propagation(x, link, fs, p, args.out):
            print(" [plots] 10_channel.png and 11_error_propagation.png written (noise is ON)")
        else:
            print(" [plots] 10_channel.png written (no bit errors occurred, so no error-propagation plot)")
 
    orig_path = os.path.join(args.out, "original.wav")
    out_path = os.path.join(args.out, "received.wav")
    D.save_wav(orig_path, x, fs)
    D.save_wav(out_path, x_hat, fs)
 
    if not args.no_sweeps:
        # long recordings: run the sweeps on a short excerpt from the middle
        xs = x
        if len(x) > SWEEP_MAX_SAMPLES:
            mid = len(x) // 2
            xs = x[mid - SWEEP_MAX_SAMPLES // 2: mid + SWEEP_MAX_SAMPLES // 2]
            print(f"\n (parameter sweeps use a {len(xs) / fs:.2f} s excerpt from the middle of the signal)")
        _, s_sweep = zoom_window(len(xs), p, fs, None, args.zoom_len, True)
        bits_list, s_dpcm, s_pcm = plot_snr_vs_bits(xs, p, args.out)
        plot_snr_vs_order(xs, args.bits, args.out)
        plot_snr_vs_ber(xs, args.bits, p, args.out)
        plot_snr_vs_ebn0(xs, args.bits, p, args.out)
        plot_noise_levels(xs, args.bits, p, fs, args.out, s_sweep, seed=args.seed)
        print("\n bits | DPCM SQNR (dB) | PCM SQNR (dB)")
        for b, a, c in zip(bits_list, s_dpcm, s_pcm):
            print(f"  {b:2d}  |    {a:7.2f}     |   {c:7.2f}")
 
    print(f"\n Plots and WAV files saved in: {os.path.abspath(args.out)}/")
    print("   original.wav = input excerpt    received.wav = output of the DPCM link")
 
    if args.play:
        print("\n Playing ORIGINAL ...")
        if play_wav(orig_path):
            print(" Playing DPCM OUTPUT ...")
            play_wav(out_path)
 
 
if __name__ == "__main__":
    main()
 