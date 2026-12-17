"""Verifikasi implementasi sendiri (sps.py) terhadap SciPy. Hasil -> results/verify_sps.json"""
import json, os, numpy as np
from scipy import signal
import sps

def run():
    rng = np.random.default_rng(2026)
    out = {}
    x = rng.standard_normal(512)
    out["dft_vs_numpy_maxerr"] = float(np.max(np.abs(sps.dft_direct(x) - np.fft.fft(x))))
    h = rng.standard_normal(31)
    out["conv_fft_vs_direct_maxerr"] = float(np.max(np.abs(sps.conv_fft(x, h) - sps.conv_direct(x, h))))
    out["conv_direct_vs_numpy_maxerr"] = float(np.max(np.abs(sps.conv_direct(x, h) - np.convolve(x, h))))
    N, beta = sps.kaiser_design(80, 2.0, 100)
    hk = sps.fir_lowpass(N, 4.0, 100, ("kaiser", beta))
    hs = signal.firwin(N, 4.0, fs=100, window=("kaiser", beta))
    out["fir_vs_firwin_maxerr"] = float(np.max(np.abs(hk - hs)))
    out["kaiser_window_maxerr"] = float(np.max(np.abs(sps.kaiser(N, beta) - signal.windows.kaiser(N, beta))))
    for w, p, d in [(11, 2, 0), (31, 3, 1), (21, 2, 1)]:
        out[f"savgol_coeffs_w{w}_p{p}_d{d}_maxerr"] = float(np.max(np.abs(
            sps.savgol_coeffs(w, p, d) - signal.savgol_coeffs(w, p, d, use="dot"))))
        y1 = sps.savgol(np.cumsum(x), w, p, d)
        y2 = signal.savgol_filter(np.cumsum(x), w, p, d, mode="interp")
        out[f"savgol_filter_w{w}_p{p}_d{d}_maxerr"] = float(np.max(np.abs(y1 - y2)))
    xs = rng.standard_normal((20000, 3))
    f1, P1 = sps.welch(xs, 100, 1024)
    f2, P2 = signal.welch(xs, 100, nperseg=1024, axis=0)
    out["welch_maxrelerr"] = float(np.max(np.abs(P1 - P2) / P2.max()))
    for bt, fc in [("low", 0.01), ("high", 0.07), ("low", 2.0)]:
        s1 = sps.butter_sos(3, fc, 25, bt)
        s2 = signal.butter(3, fc, btype=bt, fs=25, output="sos")
        _, H1 = sps.sos_freqz(s1, 25, 2048)
        _, H2 = signal.sosfreqz(s2, worN=np.linspace(0, 12.5, 2048), fs=25)
        out[f"butter3_{bt}_{fc}_freqresp_maxerr"] = float(np.max(np.abs(H1 - H2)))
        xx = np.cumsum(rng.standard_normal(3000)) * 0.1 + np.sin(np.arange(3000) / 25 * 2 * np.pi * 0.075)
        y1 = sps.sosfilt(s1, xx)
        y2 = signal.sosfilt(s2, xx)
        out[f"sosfilt_{bt}_{fc}_maxerr"] = float(np.max(np.abs(y1 - y2)))
        y1 = sps.sosfiltfilt(s1, xx, padlen=600)
        y2 = signal.sosfiltfilt(s2, xx, padlen=600)
        out[f"sosfiltfilt_{bt}_{fc}_maxerr"] = float(np.max(np.abs(y1 - y2)))
    a, b = rng.standard_normal(1000), None
    b = np.roll(a, 7) + 0.1 * rng.standard_normal(1000)
    lags, r = sps.xcorr(b, a, maxlag=50)
    out["xcorr_lag_found"] = int(lags[np.argmax(r)])
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/verify_sps.json", "w"), indent=2)
    for k, v in out.items():
        print(f"{k:45s} {v}")

if __name__ == "__main__":
    run()
