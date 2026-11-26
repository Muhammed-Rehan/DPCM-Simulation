"""
performance_study.py - Performance parameters of the DPCM link for two test signals,
each with and without channel noise.

    Case A : regular sine wave          (python main.py --signal sine)
    Case B : MP3 audio clip             (python main.py --signal mp3 --mp3 <file>)
    Each case is run on an IDEAL channel and over BPSK/AWGN at a chosen Eb/N0.

Writes (in --out):  fig_case_sine.png, fig_case_mp3.png, fig_summary.png,
                    fig_sine_freq.png, results_perf.json

Usage
-----
    python performance_study.py --mp3 perf_inputs/music_clip.mp3
    python performance_study.py --mp3 mysong.mp3 --seconds 5 --ebn0 6 --freq 300
"""

from __future__ import annotations

import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import dpcm as D
from main import run_link


def metrics(x, link, bits, order):
    """All performance parameters of one link run."""
    tx, x_hat = link.tx, link.x_hat
    err = (x - x_hat)[order:]
    n_bits = len(link.rx_bits)
    n_bad = int(np.sum(tx.indices != link.rx.indices))
    return dict(
        pred_gain_db=D.prediction_gain_db(x, tx.error, skip=order),
        sqnr_tx_db=D.snr_db(x, tx.x_rec, skip=order),
        snr_e2e_db=D.snr_db(x, x_hat, skip=order),
        mse=float(np.mean(err ** 2)),
        rms_err=float(np.sqrt(np.mean(err ** 2))),
        peak_err=float(np.max(np.abs(err))),
        bits_sent=n_bits,
        bit_errors=link.bit_errors,
        ber=link.bit_errors / n_bits,
        bad_codes=n_bad,
        n_codes=len(tx.indices),
        vmax=tx.params.vmax,
        step=2 * tx.params.vmax / 2 ** bits,
        coeffs=[float(c) for c in tx.params.coeffs],
    )


def run_case(x, fs, bits, order, ebn0, seed, ebn0_list, bits_list):
    clean = run_link(x, bits, order)
    noisy = run_link(x, bits, order, ebn0=ebn0, seed=seed)
    res = dict(fs=fs, n=len(x), duration=len(x) / fs, bits=bits, order=order, ebn0=ebn0,
               bit_rate=bits * fs, pcm_sqnr_db=D.snr_db(x, D.pcm_roundtrip(x, bits)),
               ideal=metrics(x, clean, bits, order), noisy=metrics(x, noisy, bits, order))
    res["advantage_db"] = res["ideal"]["sqnr_tx_db"] - res["pcm_sqnr_db"]
    res["degradation_db"] = res["ideal"]["snr_e2e_db"] - res["noisy"]["snr_e2e_db"]
    # Eb/N0 sweep (same transmitter, same seed)
    sweep = []
    for e in ebn0_list:
        lk = run_link(x, bits, order, ebn0=float(e), seed=seed, tx=clean.tx)
        sweep.append(dict(ebn0=e, theory=D.theoretical_bpsk_ber(float(e)),
                          ber=lk.bit_errors / len(lk.rx_bits), bit_errors=lk.bit_errors,
                          bad_codes=int(np.sum(clean.tx.indices != lk.rx.indices)),
                          snr=D.snr_db(x, lk.x_hat, skip=order)))
    res["sweep"] = sweep
    # DPCM / PCM against word length (ideal channel)
    res["bits_sweep"] = [dict(b=int(b),
                              dpcm=D.snr_db(x, D.dpcm_transmit(x, int(b), order).x_rec, skip=order),
                              pcm=D.snr_db(x, D.pcm_roundtrip(x, int(b)))) for b in bits_list]
    return res, clean, noisy


def plot_case(x, fs, clean, noisy, order, name, title, win_len, ebn0, outdir):
    """Ideal channel (left) against noisy channel (right)."""
    bad = np.flatnonzero(noisy.tx.indices != noisy.rx.indices) + order
    start = max(0, int(bad[0]) - win_len // 5) if len(bad) else len(x) // 2
    start = min(start, len(x) - win_len)
    s = slice(start, start + win_len)
    t = np.arange(len(x)) / fs
    fig, ax = plt.subplots(3, 2, figsize=(11, 8.6))
    cols = ((clean, "(a) Ideal channel (noise OFF)"),
            (noisy, f"(b) BPSK over AWGN, Eb/N0 = {ebn0:g} dB (noise ON)"))
    for j, (lk, head) in enumerate(cols):
        e = x - lk.x_hat
        rms = np.sqrt(np.mean(e[order:] ** 2))
        ax[0, j].plot(t[s], x[s], color="0.65", lw=1.2, label="original x[n]")
        ax[0, j].step(t[s], lk.x_hat[s], where="mid", color="tab:orange", lw=1,
                      label="reconstructed x^[n]")
        ax[0, j].set_title(head, fontsize=10)
        ax[0, j].legend(loc="upper right", fontsize=8)
        ax[1, j].plot(t[s], e[s], color="crimson")
        ax[1, j].set_title("reconstruction error x[n] - x^[n]  (same window)", fontsize=9)
        ax[2, j].plot(t, e, color="crimson", lw=0.6)
        ax[2, j].set_title(f"reconstruction error over the whole signal  "
                           f"(RMS = {rms:.2e},  SNR = {D.snr_db(x, lk.x_hat, skip=order):.2f} dB)",
                           fontsize=9)
        ax[2, j].set_xlabel("time (s)")
        ax[1, j].set_xlabel("time (s)")
        if j == 1 and len(bad):
            for n in bad[(bad >= s.start) & (bad < s.stop)]:
                for a in (ax[0, j], ax[1, j]):
                    a.axvline(t[n], color="k", ls="--", lw=0.7, alpha=0.6)
    for a in ax.ravel():
        a.grid(alpha=0.3)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"fig_case_{name}.png"), dpi=150)
    plt.close(fig)


def plot_summary(res, outdir):
    labels = ["Sine wave", "MP3 clip"]
    keys = ["sine", "mp3"]
    vals = {"DPCM, ideal channel": [res[k]["ideal"]["snr_e2e_db"] for k in keys],
            "DPCM, noisy channel": [res[k]["noisy"]["snr_e2e_db"] for k in keys],
            "PCM, ideal channel": [res[k]["pcm_sqnr_db"] for k in keys]}
    colors = ["tab:blue", "tab:orange", "tab:green"]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    w = 0.26
    for i, (lab, v) in enumerate(vals.items()):
        pos = np.arange(2) + (i - 1) * w
        bars = ax.bar(pos, v, w, label=lab, color=colors[i])
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + (1 if val >= 0 else -6), f"{val:.1f}",
                    ha="center", fontsize=8)
    ax.set_xticks(np.arange(2))
    ax.set_xticklabels(labels)
    ax.set_ylabel("SNR (dB)")
    ax.set_title(f"End-to-end SNR of the four cases ({res['sine']['bits']} bits, order "
                 f"{res['sine']['order']}, Eb/N0 = {res['sine']['ebn0']:g} dB)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8, loc="upper right")
    lo = min(min(v) for v in vals.values())
    ax.set_ylim(min(0, lo - 10), max(max(v) for v in vals.values()) * 1.18)
    ax.axhline(0, color="k", lw=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_summary.png"), dpi=150)
    plt.close(fig)


def sine_frequency_study(fs, bits, order, ebn0, seed, outdir):
    freqs = sorted(set(list(range(100, 4000, 200)) + [1900, 1950, 1990, 2000, 2010, 2050, 2100, 3900]))
    rows = []
    for f in freqs:
        s = D.make_signal("sine", fs, 1.0, freq=f)
        c = run_link(s, bits, order)
        n = run_link(s, bits, order, ebn0=ebn0, seed=seed, tx=c.tx)
        rows.append(dict(f=f, a1=float(c.tx.params.coeffs[0]), a2=float(c.tx.params.coeffs[1]),
                         gain=D.prediction_gain_db(s, c.tx.error, skip=order),
                         sqnr=D.snr_db(s, c.tx.x_rec, skip=order),
                         noisy=D.snr_db(s, n.x_hat, skip=order),
                         pcm=D.snr_db(s, D.pcm_roundtrip(s, bits))))
    fig, ax = plt.subplots(figsize=(8, 4.6))
    f = [r["f"] for r in rows]
    ax.plot(f, [r["sqnr"] for r in rows], "o-", ms=3, label="DPCM, ideal channel")
    ax.plot(f, [r["noisy"] for r in rows], "s-", ms=3, label=f"DPCM, Eb/N0 = {ebn0:g} dB")
    ax.plot(f, [r["pcm"] for r in rows], "--", label="PCM, ideal channel")
    ax.axvline(fs / 4, color="k", ls=":", lw=1)
    ax.text(fs / 4 + 40, 33, "fs/4 = %g Hz" % (fs / 4), fontsize=8)
    ax.set_xlabel("sine frequency (Hz)")
    ax.set_ylabel("SNR (dB)")
    ax.set_title("Effect of the sine frequency on DPCM performance (3 bits, order 2)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="center right", bbox_to_anchor=(0.98, 0.45))
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_sine_freq.png"), dpi=150)
    plt.close(fig)
    return rows


def main():
    ap = argparse.ArgumentParser(description="DPCM performance study: sine and MP3, with and without noise")
    ap.add_argument("--mp3", required=True, help="MP3 file for case B")
    ap.add_argument("--seconds", type=float, default=5.0, help="MP3 duration to use (default 5 s)")
    ap.add_argument("--start", type=float, default=0.0, help="start offset in the MP3 (s)")
    ap.add_argument("--freq", type=float, default=300.0, help="sine frequency in Hz (case A)")
    ap.add_argument("--fs", type=int, default=8000, help="sampling rate of the sine wave")
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--order", type=int, default=2)
    ap.add_argument("--ebn0", type=float, default=6.0, help="Eb/N0 (dB) of the noisy case")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="perf_results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ebn0_list = [0, 2, 4, 6, 8, 10]
    bits_list = [2, 3, 4, 5, 6, 8]
    res = {}

    xs = D.make_signal("sine", a.fs, 1.0, freq=a.freq)
    res["sine"], c, n = run_case(xs, a.fs, a.bits, a.order, a.ebn0, a.seed, ebn0_list, bits_list)
    res["sine"]["label"] = f"sine wave, {a.freq:g} Hz"
    plot_case(xs, a.fs, c, n, a.order, "sine", f"Case A: {a.freq:g} Hz sine wave, ideal against noisy channel",
              200, a.ebn0, a.out)

    xm, fm = D.load_audio(a.mp3, a.seconds, a.start)
    res["mp3"], c, n = run_case(xm, fm, a.bits, a.order, a.ebn0, a.seed, ebn0_list, bits_list)
    res["mp3"]["label"] = f"MP3 clip '{os.path.basename(a.mp3)}'"
    plot_case(xm, fm, c, n, a.order, "mp3", f"Case B: MP3 audio clip, ideal against noisy channel",
              400, a.ebn0, a.out)

    plot_summary(res, a.out)
    res["sine_freq"] = sine_frequency_study(a.fs, a.bits, a.order, a.ebn0, a.seed, a.out)
    json.dump(res, open(os.path.join(a.out, "results_perf.json"), "w"), indent=1)

    for k in ("sine", "mp3"):
        r = res[k]
        print(f"\n== {r['label']}  (fs {r['fs']} Hz, {r['n']} samples, {r['bit_rate']} bit/s)")
        print(f"   prediction gain {r['ideal']['pred_gain_db']:.2f} dB | PCM {r['pcm_sqnr_db']:.2f} dB | "
              f"DPCM advantage {r['advantage_db']:.2f} dB")
        for lab in ("ideal", "noisy"):
            m = r[lab]
            print(f"   {lab:5s}: SQNR {m['sqnr_tx_db']:.2f}  SNR e2e {m['snr_e2e_db']:.2f} dB  "
                  f"BER {m['ber']:.2e} ({m['bit_errors']}/{m['bits_sent']})  bad codes {m['bad_codes']}  "
                  f"MSE {m['mse']:.3e}  peak {m['peak_err']:.3e}")
    print(f"\nFigures and results_perf.json written to {os.path.abspath(a.out)}/")


if __name__ == "__main__":
    main()
