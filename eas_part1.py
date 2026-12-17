"""
Bagian 1 - Prapemrosesan dan analisis sinyal (semua algoritma dari sps.py).
    python eas_pinn.py --part 1
Keluaran: results/part1_metrics.json, figures/p1_*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import eas_data as ed
import sps

RES = Path(__file__).resolve().parent / "results"
FIG = Path(__file__).resolve().parent / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

CH_OK = [i for i in range(16) if i != 1]  # kanal 2 (indeks 1) rusak
PSD_CH = [0, 3, 4, 8]  # ch1, ch4, ch5, ch9


def _style():
    plt.rcParams.update({"figure.dpi": 130, "font.size": 8, "axes.grid": True,
                         "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})


# ---------------------------------------------------------------------------
def p11_grid(out):
    raw = np.asarray(ed.load_322_raw("CO"))
    st = ed.timestamp_stats(raw[:, 0])
    st_2000 = ed.timestamp_stats(raw[raw[:, 0] < 2000, 0])
    raw2 = np.asarray(ed.load_322_raw("CH4"))
    st2 = ed.timestamp_stats(raw2[:, 0])
    s2 = raw[:, 4]
    tg, Xg = ed.grid_322("CO")
    out["1.1"] = {
        "ethylene_CO": {k: v for k, v in st.items() if k != "step_hist"},
        "ethylene_CO_step_hist_x10ms": {str(k): v for k, v in st["step_hist"].items()},
        "ethylene_CO_first2000s": {k: v for k, v in st_2000.items() if k != "step_hist"},
        "ethylene_CH4": {k: v for k, v in st2.items() if k != "step_hist"},
        "grid100_len": int(len(tg)),
        "ch2_frac_le0": float(np.mean(s2 <= 0)),
        "ch2_max": float(s2.max()),
        "warmup_negative_frac_t_lt_1200": float(np.mean(raw[raw[:, 0] < 1200, 3:] <= 0)),
        "warmup_negative_frac_t_ge_1200_excl_ch2": float(np.mean(raw[raw[:, 0] >= 1200][:, [3] + list(range(5, 19))] <= 0)),
    }
    _style()
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.4))
    m = raw[:, 0] < 900
    for j, c in zip([0, 4, 8, 12], ["C0", "C1", "C2", "C3"]):
        ax[0].plot(raw[m, 0], raw[m, 3 + j] / 1e3, lw=0.6, label=f"ch{j + 1}", color=c)
    ax[0].set_yscale("symlog", linthresh=1)
    ax[0].set_xlabel("t (s)")
    ax[0].set_ylabel("G (x10$^3$)")
    ax[0].set_title("Pemanasan awal (15 menit pertama)")
    ax[0].legend(fontsize=6)
    h = st_2000["step_hist"]
    ks = sorted(h)[:3]
    ax[1].bar([k * 0.01 for k in ks], [h[k] for k in ks], width=0.004)
    for k in ks:
        ax[1].text(k * 0.01, h[k], f"{h[k]:,}", ha="center", va="bottom", fontsize=6)
    ax[1].set_xlabel("selisih cap waktu (s)")
    ax[1].set_ylabel("jumlah (2000 s pertama)")
    ax[1].set_title("Jitter cap waktu")
    fig.tight_layout()
    fig.savefig(FIG / "p1_1_warmup_jitter.png")
    plt.close(fig)
    return tg, Xg


# ---------------------------------------------------------------------------
def p12_psd(out, tg, Xg):
    G = Xg[:, 2:].astype(np.float64)
    m = (tg >= ed.T_WARMUP) & (tg < ed.T_TRAIN_END)
    fs = 100.0
    res = {}
    # PSD 1200 s (resolusi untuk figur) dan PSD panjang (untuk f99)
    seg = (tg >= 14000) & (tg < 15200)
    f_s, P_s = sps.welch(G[seg][:, PSD_CH], fs, nperseg=2 ** 13)
    f_l, P_l = sps.welch(G[m], fs, nperseg=2 ** 16)
    df = f_l[1] - f_l[0]
    for j in range(16):
        P = P_l[:, j]
        cum = np.cumsum(P) * df
        tot = cum[-1]
        f99 = float(f_l[np.searchsorted(cum, 0.99 * tot)])
        frac005 = float(cum[f_l <= 0.05][-1] / tot)
        hi = f_l > 1.0
        k = np.argmax(P[hi])
        floor = np.median(P[hi])
        res[f"ch{j + 1}"] = dict(f99_hz=f99, power_frac_below_0p05hz=frac005,
                                  line_hz=float(f_l[hi][k]), line_snr_db=float(10 * np.log10(P[hi][k] / floor)),
                                  power_frac_above_0p5hz=float(1 - cum[f_l <= 0.5][-1] / tot))
    ok = [res[f"ch{j + 1}"] for j in CH_OK]
    out["1.2"] = {
        "welch": {"nperseg": 2 ** 16, "window": "hann", "overlap": 0.5, "df_hz": float(df),
                  "range_s": [ed.T_WARMUP, ed.T_TRAIN_END], "detrend": "mean"},
        "per_channel": res,
        "frac_below_0p05_range_ok_channels": [min(r["power_frac_below_0p05hz"] for r in ok),
                                               max(r["power_frac_below_0p05hz"] for r in ok)],
    }
    # Dampak desimasi tanpa filter: garis ~40 Hz -> alias
    lines = [r["line_hz"] for r in ok]
    fline = float(np.median(lines))
    alias10 = abs(fline - 10 * round(fline / 10))
    alias1 = abs(fline - round(fline))
    # demonstrasi empiris: downsample langsung 100->1 Hz vs dengan AA
    j = 4
    x = G[m][:, j]
    naive = x[::100]
    _, aa = ed.decimate_two_stage(x)
    diff = naive[: len(aa)] - aa
    out["1.2"]["interference_line_hz_median"] = fline
    out["1.2"]["alias_of_line_after_10hz"] = alias10
    out["1.2"]["alias_of_line_after_1hz"] = alias1
    out["1.2"]["naive_vs_aa_ch5_rms_diff"] = float(np.std(diff))
    out["1.2"]["naive_vs_aa_ch5_rel_rms_diff"] = float(np.std(diff) / np.std(aa))
    _style()
    fig, ax = plt.subplots(1, 1, figsize=(3.5, 2.5))
    for k, j in enumerate(PSD_CH):
        ax.loglog(f_s[1:], P_s[1:, k], lw=0.7, label=f"ch{j + 1}")
    ax.axvline(0.5, color="k", ls=":", lw=0.8)
    ax.axvline(5.0, color="gray", ls=":", lw=0.8)
    ax.text(0.52, ax.get_ylim()[1] * 0.1 if False else 1e6, "Nyquist 1 Hz", fontsize=6)
    ax.set_xlabel("f (Hz)")
    ax.set_ylabel("PSD (S$^2$/Hz)")
    ax.set_title("PSD Welch 100 Hz (1200 s, t=14000 s)")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "p1_2_psd.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def p13_decimation(out, tg, Xg):
    from scipy import signal  # hanya verifikasi
    h1, h2 = ed.aa_filters()
    res = {"stage1": {"fs_in": 100, "fs_out": 10, "taps": len(h1), "cutoff_hz": 4.0, "window": "kaiser 80 dB"},
           "stage2": {"fs_in": 10, "fs_out": 1, "taps": len(h2), "cutoff_hz": 0.4, "window": "kaiser 80 dB"}}
    for name, h, fs, fn in [("stage1", h1, 100.0, 5.0), ("stage2", h2, 10.0, 0.5)]:
        f, H = sps.freqz_fir(h, fs)
        mag = 20 * np.log10(np.abs(H) + 1e-15)
        res[name]["min_atten_above_new_nyquist_db"] = float(-mag[f >= fn].max())
        res[name]["passband_ripple_db"] = float(np.ptp(mag[f <= (3.0 if fs == 100 else 0.3)]))
        res[name]["gain_at_new_nyquist_db"] = float(np.interp(fn, f, mag))
    # bandingkan dengan scipy.signal.decimate (zero_phase FIR bawaannya)
    m = (tg >= 14000) & (tg < 24000)
    errs, rel = [], []
    for j in CH_OK:
        x = Xg[m, 2 + j].astype(np.float64)
        _, mine = ed.decimate_two_stage(x)
        ref = signal.decimate(signal.decimate(x, 10, ftype="fir", zero_phase=True), 10, ftype="fir", zero_phase=True)
        n = min(len(mine), len(ref))
        e = np.abs(mine[:n] - ref[:n])[30:-30]  # abaikan tepi
        errs.append(float(e.max()))
        rel.append(float(e.max() / np.ptp(x)))
        # cek implementasi filter: konvolusi sendiri vs scipy dengan koefisien sama
    x = Xg[m, 2].astype(np.float64)
    y_mine = sps.fir_filter_zerophase(x, h1)
    y_sp = signal.filtfilt(h1, [1.0], x) if False else np.convolve(x, h1, mode="same")
    res["scipy_decimate_maxabs_err_per_channel"] = dict(zip([f"ch{j + 1}" for j in CH_OK], errs))
    res["scipy_decimate_max_rel_err_to_range"] = max(rel)
    res["own_fir_vs_numpy_convolve_same_maxerr_interior"] = float(np.max(np.abs(y_mine - y_sp)[len(h1):-len(h1)]))
    out["1.3"] = res
    # figur respons magnitudo
    _style()
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.4))
    for a, h, fs, fn, ttl in [(ax[0], h1, 100.0, 5.0, f"Tahap 1: 100->10 Hz ({len(h1)} tap)"),
                              (ax[1], h2, 10.0, 0.5, f"Tahap 2: 10->1 Hz ({len(h2)} tap)")]:
        f, H = sps.freqz_fir(h, fs)
        a.plot(f, 20 * np.log10(np.abs(H) + 1e-12), lw=0.8)
        a.axvline(fn, color="r", ls="--", lw=0.8, label="Nyquist baru")
        a.axhline(-80, color="gray", ls=":", lw=0.8)
        a.set_ylim(-140, 5)
        a.set_xlabel("f (Hz)")
        a.set_ylabel("|H| (dB)")
        a.set_title(ttl)
        a.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "p1_3_aa_filters.png")
    plt.close(fig)
    # cache 1 Hz
    for k in ("CO", "CH4"):
        c = ed.cache_322(k)
    res["cache_1hz_len"] = {"CO": int(len(ed.cache_322("CO")["t"])), "CH4": int(len(ed.cache_322("CH4")["t"]))}


# ---------------------------------------------------------------------------
def p14_derivative(out, tg, Xg):
    from scipy import signal
    res = {}
    # 100 Hz, sinyal ln G kanal 5, segmen 600 s; derau = std(turunan - referensi halus)
    m = (tg >= 14000) & (tg < 14600)
    y = np.log(Xg[m, 2 + 4].astype(np.float64))
    fs = 100.0
    ref = sps.savgol(y, 1001, 3, deriv=1, delta=1 / fs)  # referensi sangat halus (10 s)
    fd = sps.finite_diff(y, 1 / fs)
    res["fs100_ch5"] = {"finite_diff_noise_std": float(np.std((fd - ref)[600:-600]))}
    for W in (51, 201):
        d = sps.savgol(y, W, 2, deriv=1, delta=1 / fs)
        dsp = signal.savgol_filter(y, W, 2, deriv=1, delta=1 / fs)
        c = sps.savgol_coeffs(W, 2, 1)
        res["fs100_ch5"][f"sg_W{W}_noise_std"] = float(np.std((d - ref)[600:-600]))
        res["fs100_ch5"][f"sg_W{W}_noise_gain"] = float(np.sqrt(np.sum(c ** 2)))
        res["fs100_ch5"][f"sg_W{W}_vs_scipy_maxerr"] = float(np.max(np.abs(d - dsp)))
    res["fs100_ch5"]["finite_diff_noise_gain"] = float(np.sqrt(0.5))
    # 1 Hz (dipakai di Bagian 3)
    c1 = ed.cache_322("CO")
    m1 = (c1["t"] >= 1200) & (c1["t"] < 24000)
    y1 = np.log(c1["G"][m1, 4])
    ref1 = sps.savgol(y1, 61, 3, deriv=1)
    fd1 = sps.finite_diff(y1)
    res["fs1_ch5"] = {"finite_diff_noise_std": float(np.std(fd1 - ref1))}
    for W in (7, 15):
        d = sps.savgol(y1, W, 2, deriv=1)
        res["fs1_ch5"][f"sg_W{W}_noise_std"] = float(np.std(d - ref1))
    out["1.4"] = res
    _style()
    fig, ax = plt.subplots(1, 1, figsize=(3.5, 2.4))
    tt = tg[m] - 14000
    ax.plot(tt, fd, lw=0.3, color="0.7", label="beda hingga")
    ax.plot(tt, sps.savgol(y, 51, 2, deriv=1, delta=1 / fs), lw=0.7, label="SG W=51")
    ax.plot(tt, sps.savgol(y, 201, 2, deriv=1, delta=1 / fs), lw=0.9, label="SG W=201")
    lim = np.percentile(np.abs(ref), 99.5) * 4
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("t - 14000 (s)")
    ax.set_ylabel("d ln G/dt (1/s)")
    ax.set_title("Turunan ch5 pada 100 Hz")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "p1_4_derivative.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def fit_step(t, y, td_grid, tau_grid):
    """Pencocokan y = y0 + A (1 - exp(-(t-td)/tau)) u(t-td) dengan pencarian grid
    (td, tau) dan kuadrat terkecil linear untuk (y0, A)."""
    best = (np.inf, None)
    for td in td_grid:
        s = np.clip(t - td, 0, None)
        E = 1 - np.exp(-s[None, :] / tau_grid[:, None])  # (ntau, n)
        # LS untuk setiap tau: [1, E] -> y
        n = len(t)
        Se = E.sum(1)
        See = (E ** 2).sum(1)
        Sy = y.sum()
        Sey = E @ y
        det = n * See - Se ** 2
        A = (n * Sey - Se * Sy) / det
        y0 = (Sy - A * Se) / n
        pred = y0[:, None] + A[:, None] * E
        sse = ((pred - y[None, :]) ** 2).sum(1)
        k = np.argmin(sse)
        if sse[k] < best[0]:
            best = (sse[k], (td, tau_grid[k], y0[k], A[k]))
    sst = np.sum((y - y.mean()) ** 2)
    td, tau, y0, A = best[1]
    return dict(td=float(td), tau=float(tau), y0=float(y0), A=float(A), r2=float(1 - best[0] / sst))


def detect_steps(c, min_gap=75):
    cX, cE, t = c["cX"], c["cE"], c["t"]
    ch = np.flatnonzero((np.diff(cX) != 0) | (np.diff(cE) != 0)) + 1
    steps = []
    for i, k in enumerate(ch):
        prev_gap = k - ch[i - 1] if i > 0 else np.inf
        next_gap = ch[i + 1] - k if i + 1 < len(ch) else len(t) - k
        dX = cX[k] - cX[k - 1]
        dE = cE[k] - cE[k - 1]
        steps.append(dict(k=int(k), t=float(t[k]), dX=float(dX), dE=float(dE),
                          prev_gap=float(prev_gap), next_gap=float(next_gap)))
    return ch, steps


def p15_steps(out):
    c = ed.cache_322("CO")
    t = c["t"]
    ch, steps = detect_steps(c)
    iso = [s for s in steps if s["next_gap"] >= 75 and s["prev_gap"] >= 30 and s["t"] >= ed.T_WARMUP
           and (s["dX"] == 0 or s["dE"] == 0)]
    Y = np.log(np.clip(c["G"], 1.0, None))
    td_grid = np.arange(0, 31, 1.0)
    tau_grid = np.exp(np.linspace(np.log(2), np.log(300), 80))
    table = {}
    fits_all = {}
    for j in CH_OK:
        up, dn, tds = [], [], []
        for s in iso:
            k = s["k"]
            n = int(min(s["next_gap"], 150))
            seg = Y[k - 3: k + n, j]
            tt = np.arange(-3, n, dtype=float)
            fr = fit_step(tt, seg, td_grid, tau_grid)
            if fr["r2"] < 0.9 or abs(fr["A"]) < 0.01:
                continue
            fits_all.setdefault(j, []).append((s, fr))
            # naik = konduktansi naik (konsentrasi naik untuk MOX tipe-n)
            (up if fr["A"] > 0 else dn).append(fr["tau"])
            tds.append(fr["td"])
        # korelasi silang: turunan set point (dinormalisasi) vs turunan respons
        m = (t >= ed.T_WARMUP) & (t < ed.T_TRAIN_END)
        dy = sps.savgol(Y[m, j], 5, 2, deriv=1)
        lagsX, rX = sps.xcorr(dy, np.diff(c["cX"][m], prepend=c["cX"][m][0]), maxlag=120)
        lagsE, rE = sps.xcorr(dy, np.diff(c["cE"][m], prepend=c["cE"][m][0]), maxlag=120)
        posX = lagsX >= 0
        table[f"ch{j + 1}"] = dict(
            n_up=len(up), n_down=len(dn),
            tau_up_median_s=float(np.median(up)) if up else None,
            tau_down_median_s=float(np.median(dn)) if dn else None,
            delay_median_s=float(np.median(tds)) if tds else None,
            xcorr_delay_CO_s=int(lagsX[posX][np.argmax(np.abs(rX[posX]))]),
            xcorr_peak_CO=float(np.max(np.abs(rX[posX]))),
            xcorr_delay_C2H4_s=int(lagsE[posX][np.argmax(np.abs(rE[posX]))]),
            xcorr_peak_C2H4=float(np.max(np.abs(rE[posX]))),
        )
    out["1.5"] = {"n_setpoint_changes": int(len(ch)), "n_isolated_single_gas": len(iso),
                  "criteria": "next change >= 75 s, previous >= 30 s, t >= 1200 s, only one gas changes; fit R2 >= 0.9",
                  "tau_c_theory_s": ed.TAU_C, "per_sensor": table}
    # contoh figur respons tangga + model
    _style()
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.4))
    for a, j in zip(ax, [0, 4]):
        s, fr = fits_all[j][len(fits_all[j]) // 3]
        k = s["k"]
        n = int(min(s["next_gap"], 150))
        tt = np.arange(-3, n, dtype=float)
        a.plot(tt, Y[k - 3:k + n, j], ".", ms=2, label="terukur")
        sm = np.clip(tt - fr["td"], 0, None)
        a.plot(tt, fr["y0"] + fr["A"] * (1 - np.exp(-sm / fr["tau"])), "r", lw=1,
               label=f"orde-1: tau={fr['tau']:.1f} s, td={fr['td']:.0f} s")
        a.set_title(f"ch{j + 1}, t={s['t']:.0f} s, dCO={s['dX']:.0f}, dC2H4={s['dE']:.1f}")
        a.set_xlabel("t - t_step (s)")
        a.set_ylabel("ln G")
        a.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "p1_5_step_fit.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def p16_uci308(out):
    d = ed.load_308()
    X, meta, fs = d["X"], d["meta"], d["fs"]
    feats = ed.load_308_features()
    idx = int(np.flatnonzero(meta["lab"].to_numpy() == "eth-1")[0])
    x = X[idx]  # (16, 7500)
    t = np.arange(x.shape[1]) / fs
    m = (t >= 40) & (t < 170)
    seg = x[:, m]
    seg = seg - np.polyval(np.polyfit(t[m], seg.T, 1), t[m][:, None]).T if False else \
        np.stack([s - np.polyval(np.polyfit(t[m], s, 1), t[m]) for s in seg])
    N = seg.shape[1]
    w = sps.hann(N, sym=False)
    nfft = 2 ** 16  # zero-padding -> interpolasi spektrum, bukan resolusi baru
    S = np.abs(sps.rfft(seg * w, n=nfft, axis=1))
    S = (S / S.max(axis=1, keepdims=True)).mean(0)
    f = sps.rfftfreq(nfft, fs)
    band = (f > 0.04) & (f < 0.12)
    fb = float(f[band][np.argmax(S[band])])
    harm = []
    for h in (2, 3, 4):
        b = (f > h * fb - 0.02) & (f < h * fb + 0.02)
        harm.append(float(f[b][np.argmax(S[b])]))
    res = {"sample": meta.iloc[idx]["lab"], "sample_index": idx, "window_s": [40, 170], "N": int(N),
           "window": "hann", "detrend": "linear", "nfft": nfft,
           "resolution_hz_1_over_T": float(fs / N), "bin_spacing_after_zeropad_hz": float(fs / nfft),
           "hann_mainlobe_width_hz": float(4 * fs / N),
           "fb_hz": fb, "harmonics_hz": harm, "harmonic_ratio": [h_ / fb for h_ in harm]}
    # Butterworth orde 3 fasa nol
    sos_lp = sps.butter_sos(3, 0.01, fs, "low")
    sos_hp = sps.butter_sos(3, 0.07, fs, "high")
    xm = x.T
    lf = sps.sosfiltfilt(sos_lp, xm, padlen=1500)
    hf = sps.sosfiltfilt(sos_hp, xm, padlen=1500)
    # rekonstruksi fitur Alf/Ahf 13 siklus: siklus = jendela 1/fb mulai onset paparan
    period = 1 / fb
    onset = float(t[np.argmax(x.mean(0) > 0.02 * x.mean(0).max())])
    cand = {}
    starts = onset + period * np.arange(13)
    for name in ("Alf_end_of_cycle", "Alf_mean_cycle", "Ahf_p2p", "Ahf_half_p2p", "Ahf_max"):
        cand[name] = np.zeros((16, 13))
    for r, s0 in enumerate(starts):
        a, b = int(s0 * fs), int((s0 + period) * fs)
        cand["Alf_end_of_cycle"][:, r] = lf[b - 1]
        cand["Alf_mean_cycle"][:, r] = lf[a:b].mean(0)
        cand["Ahf_p2p"][:, r] = hf[a:b].max(0) - hf[a:b].min(0)
        cand["Ahf_half_p2p"][:, r] = cand["Ahf_p2p"][:, r] / 2
        cand["Ahf_max"][:, r] = hf[a:b].max(0)
    row = feats[feats["exp"] == meta.iloc[idx]["exp"]].iloc[0]
    ref_alf = np.array([[row[f"S{s + 1}_r{r + 1}_Alf"] for r in range(13)] for s in range(16)])
    ref_ahf = np.array([[row[f"S{s + 1}_r{r + 1}_Ahf"] for r in range(13)] for s in range(16)])
    comp = {}
    for name, v in cand.items():
        ref = ref_alf if name.startswith("Alf") else ref_ahf
        rr = np.corrcoef(v.ravel(), ref.ravel())[0, 1]
        comp[name] = {"pearson_r": float(rr), "rmse": float(np.sqrt(np.mean((v - ref) ** 2))),
                      "ls_scale": float(np.sum(v * ref) / np.sum(v * v))}
    res["onset_s"] = onset
    res["feature_reconstruction"] = comp
    res["S1_Alf_ref"] = ref_alf[0].tolist()
    res["S1_Alf_mine_end"] = cand["Alf_end_of_cycle"][0].tolist()
    res["S1_Ahf_ref"] = ref_ahf[0].tolist()
    res["S1_Ahf_mine_p2p"] = cand["Ahf_p2p"][0].tolist()
    out["1.6"] = res
    _style()
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
    for s in range(16):
        ax[0].plot(t, x[s], lw=0.5)
    ax[0].set_xlabel("t (s)")
    ax[0].set_ylabel("(R-R0)/R0")
    ax[0].set_title(f"UCI 308 {res['sample']}")
    ax[1].semilogy(f, S, lw=0.7)
    for k, fh in enumerate([fb] + harm):
        ax[1].axvline(fh, color="r", ls=":", lw=0.7)
    ax[1].set_xlim(0, 0.6)
    ax[1].set_ylim(1e-4, 1.5)
    ax[1].set_xlabel("f (Hz)")
    ax[1].set_title(f"Spektrum 40-170 s, fb={fb:.4f} Hz")
    ax[2].plot(t, x[0], lw=0.6, color="0.6", label="S1")
    ax[2].plot(t, lf[:, 0], lw=0.9, label="LP 0.01 Hz")
    ax[2].plot(t, hf[:, 0] * 10, lw=0.6, label="HP 0.07 Hz (x10)")
    ax[2].legend(fontsize=6)
    ax[2].set_xlabel("t (s)")
    ax[2].set_title("LP/HP fasa nol (S1)")
    fig.tight_layout()
    fig.savefig(FIG / "p1_6_uci308.png")
    plt.close(fig)


def verify_tables(out):
    d270 = ed.load_270()
    gas, b = d270["gas"], d270["batch"]
    counts = {int(g): int(np.sum(gas == g)) for g in range(1, 7)}
    per_batch = {int(k): {int(g): int(np.sum((b == k) & (gas == g))) for g in range(1, 7)} for k in range(1, 11)}
    conc = {ed.GAS_270[g]: [float(d270["conc"][gas == g].min()), float(d270["conc"][gas == g].max())] for g in range(1, 7)}
    d308 = ed.load_308()
    out["dataset_check"] = {
        "uci322_rows": {"CO": int(np.asarray(ed.load_322_raw("CO")).shape[0]),
                        "CH4": int(np.asarray(ed.load_322_raw("CH4")).shape[0])},
        "uci308_shape": list(d308["X"].shape), "uci308_classes": int(d308["meta"]["lab"].nunique()),
        "uci270_shape": list(d270["X"].shape), "uci270_class_counts": counts,
        "uci270_counts_per_batch": per_batch, "uci270_conc_range_ppmv": conc,
        "uci270_mapping": ed.GAS_270,
    }


def part1():
    out = {}
    verify_tables(out)
    tg, Xg = p11_grid(out)
    p12_psd(out, tg, Xg)
    p13_decimation(out, tg, Xg)
    p14_derivative(out, tg, Xg)
    p15_steps(out)
    p16_uci308(out)
    import verify_sps
    verify_sps.run()
    out["sps_vs_scipy"] = json.load(open(RES / "verify_sps.json"))
    json.dump(out, open(RES / "part1_metrics.json", "w"), indent=2, default=str)
    print("Bagian 1 selesai -> results/part1_metrics.json")
    return out


if __name__ == "__main__":
    part1()
