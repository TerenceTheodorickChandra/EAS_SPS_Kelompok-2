"""Dasbor & GUI EAS SPS – Physics-Informed Neural Network untuk sinyal larik sensor gas.
Halaman mengikuti bagian tugas: Ringkasan -> Bagian 1 Sinyal -> Bagian 2 P1 -> Bagian 3 P2
-> Bagian 4 P3 -> Bonus drift -> Jalankan -> Unduh.
Jalankan: streamlit run app.py   (atau: python app.py)
"""
import sys

if __name__ == "__main__":
    from streamlit import runtime
    if not runtime.exists():
        import os
        import socket
        from streamlit.web import cli as stcli

        def _free_port(start=8501, end=8600):
            for p in range(start, end):
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    try:
                        s.bind(("0.0.0.0", p))
                        return p
                    except OSError:
                        continue
            return 0

        port = _free_port()
        if port != 8501:
            print(f"[info] Port 8501 sedang dipakai, dasbor dibuka di port {port}.")
        sys.argv = ["streamlit", "run", os.path.abspath(__file__), "--server.port", str(port)]
        sys.exit(stcli.main())

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import eas_data as ed
import sps

st.set_page_config(page_title="EAS SPS – PINN Sensor Gas", layout="wide", initial_sidebar_state="expanded")
import ui  # noqa: E402
ui.inject()

ROOT = Path(__file__).resolve().parent
RES, FIG = ROOT / "results", ROOT / "figures"
CH_OK = [i for i in range(16) if i != 1]
CH_NAMES = [f"ch{i + 1}" for i in CH_OK]
SCALE = {"CO": 600.0, "CH4": 300.0, "C2H4": 20.0}
P4_DEFAULT = ("eth-1", "ace-1", "ace-0.1-eth-1")


# ---------------------------------------------------------------- data
def _mtime(name):
    p = RES / name
    return p.stat().st_mtime if p.exists() else 0.0


@st.cache_data(show_spinner=False)
def _json(name, mtime):
    p = RES / name
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def J(name):
    return _json(name, _mtime(name))


@st.cache_data(show_spinner="Memuat cache 1 Hz UCI 322...")
def cache1(kind="CO"):
    return ed.cache_322(kind)


@st.cache_resource(show_spinner="Memuat grid 100 Hz UCI 322 (±300 MB)...")
def grid100(kind="CO"):
    return ed.grid_322(kind)


@st.cache_data(show_spinner="Memuat UCI 308...")
def d308():
    d = ed.load_308()
    return d["X"], d["meta"]


@st.cache_resource(show_spinner="Memuat model Bagian 2...")
def p2_model(mix="CO", mtime=0.0):
    import torch
    from eas_physics import MOXArray
    p = RES / ("part2_model.pt" if mix == "CO" else f"part2_model_{mix}.pt")
    if not p.exists():
        return None
    m = MOXArray(len(CH_OK))
    m.load_state_dict(torch.load(p))
    m.eval()
    return m


def need(obj, what):
    if obj is None:
        st.info(f"Hasil {what} belum ada. Jalankan dari halaman **Jalankan**.")
        st.stop()


def axes_style(fig):
    """Sumbu dan grid lebih tebal dan lebih jelas di semua grafik (garis data tidak diubah)."""
    grid = not any(t.type == "heatmap" for t in fig.data)  # grid di atas sel heatmap mengganggu
    fig.update_xaxes(showline=True, linewidth=2, linecolor="#8a96aa", mirror=False, showgrid=grid, gridwidth=1.5,
                     gridcolor="#d5dce6", ticks="outside", tickwidth=2, tickcolor="#8a96aa", ticklen=6)
    fig.update_yaxes(showline=True, linewidth=2, linecolor="#8a96aa", mirror=False, showgrid=grid, gridwidth=1.5,
                     gridcolor="#d5dce6", ticks="outside", tickwidth=2, tickcolor="#8a96aa", ticklen=6)
    return fig


def fig_layout(fig, h=360, b=None, **kw):
    axes_style(fig)
    if b is None:  # legenda horizontal di bawah sumbu -> beri ruang
        lg = fig.layout.legend
        b = 95 if (lg.orientation == "h" and lg.y is not None and lg.y < 0) else 40
    fig.update_layout(height=h, margin=dict(l=50, r=20, t=50, b=b), **kw)
    return fig


# ---------------------------------------------------------------- sidebar
ui.sidebar_brand()
ui.side_label("Dataset")
DATASETS = {
    "Semua dataset": ("all", "CO"),
    "UCI 322 · etilena + CO": ("322", "CO"),
    "UCI 322 · etilena + CH₄": ("322", "CH4"),
    "UCI 308 · flow modulation": ("308", None),
    "UCI 270 · drift 36 bulan": ("270", None),
}
ds_name = st.sidebar.selectbox("Dataset", list(DATASETS), label_visibility="collapsed",
                               help="Halaman, grafik, dan tombol Jalankan menyesuaikan dataset yang dipilih.")
DS, MIX = DATASETS[ds_name]
MIX = MIX or "CO"
SFX = "" if MIX == "CO" else f"_{MIX}"
GAS = {"CO": "CO", "CH4": "CH₄"}[MIX]
ALL_PAGES = {
    "Ringkasan": {"all", "322", "308", "270"},
    "Bagian 1 · Sinyal": {"all", "322", "308"},
    "Bagian 2 · P1 identifikasi": {"all", "322"},
    "Bagian 3 · P2 masalah balik": {"all", "322"},
    "Bagian 4 · P3 PINN kontinu": {"all", "308"},
    "Bonus · drift UCI 270": {"all", "270"},
}
ICON = {"Ringkasan": "◈", "Bagian 1 · Sinyal": "∿", "Bagian 2 · P1 identifikasi": "⌬",
        "Bagian 3 · P2 masalah balik": "ƒ", "Bagian 4 · P3 PINN kontinu": "〜", "Bonus · drift UCI 270": "↗"}
PAGES = [p for p, ok in ALL_PAGES.items() if DS in ok]
if "mode" not in st.session_state:
    st.session_state["mode"] = "nav"


def _to_nav():
    st.session_state["mode"] = "nav"


ui.side_label("Halaman")
nav = st.sidebar.radio("Halaman", PAGES, label_visibility="collapsed", format_func=lambda p: f"{ICON[p]}  {p}",
                       on_change=_to_nav, key=f"nav_{DS}")
ui.side_label("Kontrol")
if st.sidebar.button("▶  Jalankan Analisis", type="primary",
                     key="btn_run"):
    st.session_state["mode"] = "Jalankan"
    st.rerun()
if st.sidebar.button("⤓  Unduh Laporan", type="primary" if st.session_state["mode"] == "Unduh" else "secondary",
                     key="btn_dl"):
    st.session_state["mode"] = "Unduh"
    st.rerun()
page = nav if st.session_state["mode"] == "nav" else st.session_state["mode"]
try:
    import torch as _t
    _dev = f"PyTorch {_t.__version__.split('+')[0]} · {'CUDA' if _t.cuda.is_available() else 'CPU'}"
except Exception:  # noqa
    _dev = "PyTorch tidak terpasang"
ui.sysbox("Data: UCI 322 (dynamic gas), UCI 308 (flow modulation), UCI 270 (drift). Semua angka dibaca dari "
          "results/*.json hasil kode.", _dev)
if st.sidebar.button("↻  Muat Ulang Hasil", key="btn_reload"):
    st.cache_data.clear()
    st.rerun()

P1, P2, P3, P4, PB = (J(n) for n in ("part1_metrics.json", f"part2_metrics{SFX}.json", f"part3_results{SFX}.json",
                                     "part4_results.json", "bonus_results.json"))

# ================================================================= RINGKASAN
if page == "Ringkasan":
    HERO = {
        "all": ("Physics-Informed Neural Network untuk Larik Sensor Gas",
                "Konvolusi, DFT, dan filter digital (implementasi sendiri) menyiapkan sinyal; tiga PINN PyTorch "
                "mengidentifikasi sensor, menaksir konsentrasi, dan memodelkan masukan laten.",
                ["dataset: UCI 322 · 308 · 270", "seed: 2026", "framework: PyTorch CPU"]),
        "322": (f"UCI 322 · Larik Sensor pada Campuran Gas Dinamis (etilena + {GAS})",
                "16 sensor MOX, 100 Hz, ±11,7 jam set point yang berubah acak tiap 80–120 s. Dipakai untuk "
                "prapemrosesan (Bagian 1), identifikasi sistem P1 (Bagian 2), dan masalah balik P2 (Bagian 3).",
                ["fs: 100 → 1 Hz", "sensor: 16 (ch2 rusak)", f"berkas: ethylene_{'CO' if MIX == 'CO' else 'methane'}.txt"]),
        "308": ("UCI 308 · Larik Sensor dengan Modulasi Aliran",
                "58 pengukuran × 16 sensor × 7500 titik (25 Hz). Aliran gas dimodulasi seperti napas; dipakai untuk "
                "analisis f_b (Bagian 1.6) dan PINN waktu-kontinu P3 (Bagian 4).",
                ["fs: 25 Hz", "kelas: 12", "berkas: rawdata.csv.gz"]),
        "270": ("UCI 270 · Drift Larik Sensor Selama 36 Bulan",
                "13.910 sampel × 128 fitur dari 16 sensor, 6 gas, 10 batch. Dipakai untuk bonus: tafsir fitur EMA "
                "dan regresi konsentrasi berpandu hukum pangkat dengan koreksi drift.",
                ["sampel: 13.910", "fitur: 128", "batch: 10", "gas: 6"]),
    }
    h_title, h_sub, h_meta = HERO[DS]
    need_files = {"all": ["part1_metrics.json", "part2_metrics.json", "part3_results.json", "part4_results.json", "bonus_results.json"],
                  "322": ["part1_metrics.json", f"part2_metrics{SFX}.json", f"part3_results{SFX}.json"],
                  "308": ["part1_metrics.json", "part4_results.json"], "270": ["bonus_results.json"]}[DS]
    n_ok = sum((RES / f).exists() for f in need_files)
    h_meta = list(h_meta) + [f"status: {'Selesai' if n_ok == len(need_files) else f'{n_ok}/{len(need_files)} hasil'}"]
    ui.hero("Ringkasan", h_title, h_sub, h_meta)
    if DS == "308":
        P2 = P3 = PB = None
    elif DS == "270":
        P2 = P3 = P4 = None
    elif DS == "322":
        P4 = PB = None
    dc = P1["dataset_check"] if P1 else None
    LM = [0.0, 1e-3, 1e-2, 1e-1, 1.0]

    # ------------------------------------------------ kartu KPI (mini-visual = data asli)
    K = []
    if P1 and DS in ("all", "322"):
        pc = [v["power_frac_below_0p05hz"] for k_, v in P1["1.2"]["per_channel"].items() if k_ != "ch2"]  # ch2 rusak
        K.append(dict(label="Daya < 0,05 Hz (min)", value=f"{min(pc) * 100:.1f} %", color=ui.GREEN,
                      sub=f"<em>{len(pc)} kanal</em> (tanpa ch2)", viz=ui.spark_bars(pc, ui.GREEN)))
    if P1 and DS == "308":
        q = P1["1.6"]
        K.append(dict(label="Frekuensi napas f_b", value=f"{q['fb_hz']:.4f} Hz", color=ui.GREEN,
                      sub=f"<em>{q['fb_hz'] * 60:.1f}</em> napas/menit", viz=ui.spark_bars([1, *q["harmonic_ratio"]], ui.GREEN)))
        K.append(dict(label="Ukuran data", value=" × ".join(map(str, dc["uci308_shape"])), color=ui.VIOLET,
                      sub=f"<em>{dc['uci308_classes']}</em> kelas · 25 Hz"))
    if P2:
        r2m = float(np.median(P2["r2_test"]))
        n85 = int((np.array(P2["r2_test"]) >= 0.85).sum())
        K.append(dict(label=f"Median R² uji (P1, {GAS})", value=f"{r2m:.3f}", color=ui.CYAN,
                      sub=f"<em>{n85}/{len(P2['r2_test'])}</em> kanal ≥ 0,85", viz=ui.ring(r2m, ui.CYAN)))
    if P3:
        sel = P3["lambda_selection"]["0.03"]["lambda_star_by_val"]
        v3 = P3[f"0.03_{sel:g}"]["rmse_ppm"][0]
        curve = [P3[f"0.03_{l:g}"]["rmse_ppm"][0] for l in LM]
        K.append(dict(label=f"RMSE {GAS}, 3 % label", value=f"{v3:.0f} ppm", color=ui.VIOLET,
                      sub=f"<em>{v3 - P3['0.03_0']['rmse_ppm'][0]:+.0f}</em> vs λ=0 (λ*={sel:g})",
                      viz=ui.spark_line(curve, ui.VIOLET, dots=True)))
    if P4:
        cv = P4["tau_stability"]["cv"]
        K.append(dict(label="CV τ median (P3)", value=f"{P4['tau_stability']['cv_median']:.2f}", color=ui.CYAN,
                      sub="variabilitas τ antar-sampel", viz=ui.spark_bars(sorted(cv), ui.CYAN)))
    if PB:
        rows = PB["B2_B3"]
        pairs = [(int(b), v["rmse_lnc_data_only"], v["rmse_lnc_physics"]) for g in rows.values()
                 for b, v in g["per_batch"].items() if int(b) > 2 and v["rmse_lnc_physics"] is not None]
        better = sum(1 for _, d_, p_ in pairs if p_ < d_)
        if DS == "270":
            bs = sorted({b for b, _, _ in pairs})
            md = [np.median([d_ for b, d_, _ in pairs if b == k]) for k in bs]
            mp = [np.median([p_ for b, _, p_ in pairs if b == k]) for k in bs]
            K.append(dict(label="Sampel", value=f"{dc['uci270_shape'][0]:,}".replace(",", ".") if dc else "13.910",
                          color=ui.VIOLET, sub="<em>128</em> fitur · 10 batch · 6 gas"))
            tau = PB["B1"]["tau_s"]
            K.append(dict(label="τ EMA (α = 0,001)", value=f"{tau['0.001']:.2f} s", color=ui.GREEN,
                          sub=f"r ln ΔR = <em>{PB['B1']['ema_rise_vs_dR']['0.001']['median_corr_logdR_logEMA']:.2f}</em>",
                          viz=ui.spark_bars([PB["B1"]["ema_rise_vs_dR"][a]["median_corr_logdR_logEMA"] for a in ("0.1", "0.01", "0.001")], ui.GREEN)))
            K.append(dict(label="Median RMSE ln c data-saja", value=f"{np.median([d_ for _, d_, _ in pairs]):.2f}",
                          color=ui.PINK, sub="batch 3–10", viz=ui.spark_line(md, ui.PINK)))
            K.append(dict(label="Median RMSE ln c fisika", value=f"{np.median([p_ for _, _, p_ in pairs]):.2f}",
                          color=ui.CYAN, sub="batch 3–10", viz=ui.spark_line(mp, ui.CYAN)))
        K.append(dict(label="Bonus: fisika lebih baik", value=f"{better}/{len(pairs)}", color=ui.ACCENT,
                      bar=better / max(1, len(pairs)), sub="pasangan gas × batch"))
    if K:
        ui.kpi_row(K)

    # ------------------------------------------------ temuan utama (teks dari JSON)
    F = []
    if P1 and DS in ("all", "322"):
        a_ = P1["1.1"]["ethylene_CO" if MIX == "CO" else "ethylene_CH4"]
        F.append(("◉", ui.MUTED, "Data UCI 322:", f"{a_['dup_stamps']:,} cap waktu duplikat dan {a_['skipped_intervals']:,} interval "
                  f"terlewat; kanal 2 ≤ 0 pada {P1['1.1']['ch2_frac_le0'] * 100:.1f} % sampel; garis "
                  f"{P1['1.2']['interference_line_hz_median']:.2f} Hz tanpa filter teralias ke {P1['1.2']['alias_of_line_after_1hz'] * 1e3:.0f} mHz."))
    if P1 and DS in ("all", "308"):
        q = P1["1.6"]
        rs = ", ".join(f"r = {v['pearson_r']:.2f}" for v in list(q["feature_reconstruction"].values())[:2])
        F.append(("✲", ui.VIOLET, "Data UCI 308:", f"f_b = {q['fb_hz']:.4f} Hz dengan harmonik rasio "
                  f"{', '.join(f'{x:.2f}' for x in q['harmonic_ratio'])}; rekonstruksi Alf/Ahf mendekati features.csv ({rs})."))
    if P2:
        r = np.array(P2["r2_test"])
        F.append(("⌬", ui.CYAN, "P1:", f"{int((r >= 0.85).sum())}/{len(r)} kanal R² uji ≥ 0,85. Kanal terburuk "
                  f"{P2['channels'][int(np.argmin(r))]} (R² {r.min():.2f}): drift baseline."))
    if P3:
        F.append(("ϟ", ui.ACCENT, f"P2 ({GAS}):", f"label penuh RMSE {P3['1_0']['rmse_ppm'][0]:.0f} ppm pada λ=0 dan "
                  f"{P3['1_1']['rmse_ppm'][0]:.0f} ppm pada λ=1; label 3 % RMSE {P3['0.03_0']['rmse_ppm'][0]:.0f} ppm pada λ=0 "
                  f"dan {P3['0.03_0.01']['rmse_ppm'][0]:.0f} ppm pada λ=0,01."))
    if P4:
        F.append(("〜", ui.GREEN, "P3:", f"R² kecocokan median {np.median([np.median(P4[l]['r2_fit']) for l in P4 if not l.startswith('tau_')]):.3f}; "
                  "rasio amplitudo di f_b tidak mengikuti 1/√(1+(2πf_bτ)²), jadi modulasi aliran bekerja di luar jalur konsentrasi."))
    if PB:
        tau = PB["B1"]["tau_s"]
        F.append(("★", "#facc15", "Bonus B.1:", f"τ(α) = {tau['0.001']:.2f} / {tau['0.01']:.3f} / {tau['0.1']:.3f} s untuk "
                  f"α = 0,001 / 0,01 / 0,1 (Ts = {PB['B1']['Ts_assumed_s']} s). EMA lambat paling dekat dengan ΔR tunak."))
        F.append(("♛", ui.ACCENT, "Bonus B.2–B.3:", f"decoder fisika lebih baik pada {better}/{len(pairs)} pasangan gas × batch; "
                  "menang pada batch 7–9 (drift lambat), kalah pada batch 3 dan 10 (setelah lompatan drift)."))

    # ------------------------------------------------ panel sinyal (data asli) + temuan
    def panel_322():
        tg, Xg = grid100(MIX)
        j = 4  # ch5
        i0, L = 14000 * 100, 600 * 100
        raw = np.asarray(Xg[i0:i0 + L, 2 + j], dtype=float)
        tr = np.arange(L) / 100 + 14000
        c1 = cache1(MIX)
        m1 = (c1["t"] >= 14000) & (c1["t"] < 14600)
        f, Pw = sps.welch(raw, 100.0, nperseg=2 ** 13)
        fig = go.Figure()
        fig.add_trace(go.Scattergl(x=tr, y=raw, name="mentah 100 Hz", line=dict(color="rgba(125,107,209,.35)", width=1)))
        # sama-sama WebGL agar urutan lapisan dihormati: garis 1 Hz di atas sinyal mentah
        fig.add_trace(go.Scattergl(x=c1["t"][m1], y=c1["G"][m1, j], name="AA + desimasi 1 Hz", mode="lines",
                                   line=dict(color=ui.ACCENT, width=3)))
        fig.add_trace(go.Scatter(x=f[1:], y=Pw[1:], name="PSD Welch", xaxis="x2", yaxis="y2", showlegend=False,
                                 line=dict(color=ui.CYAN, width=1.3), fill="tozeroy", fillcolor="rgba(42,143,176,.12)"))
        fig.add_vline(x=0.5, line_dash="dot", line_color="#9aa5b8", xref="x2")
        fig.update_layout(title=f"Sinyal UCI 322 ch5 ({GAS}) · mentah vs terfilter, 600 s",
                          xaxis=dict(title="t (s)", domain=[0, 0.68]), yaxis=dict(title="konduktansi"),
                          xaxis2=dict(domain=[0.78, 1], anchor="y2", type="log", title=dict(text="f (Hz)", font=dict(size=11)),
                                      tickfont=dict(size=9)),
                          yaxis2=dict(domain=[0, 1], anchor="x2", type="log", tickfont=dict(size=9),
                                      title=dict(text="PSD Welch (100 Hz)", font=dict(size=11))),
                          legend=dict(orientation="h", y=-0.42, x=0, yanchor="top"))
        st.plotly_chart(fig_layout(fig, 330))
        model = p2_model(MIX, (RES / f"part2_model{SFX}.pt").stat().st_mtime if (RES / f"part2_model{SFX}.pt").exists() else 0.0)
        if model is not None and P2:
            import torch
            y = torch.tensor(np.log(np.clip(c1["G"][:, CH_OK], 1, None)), dtype=torch.float32)
            cinX = torch.tensor(c1["cX"] / SCALE[MIX], dtype=torch.float32)
            cinE = torch.tensor(c1["cE"] / SCALE["C2H4"], dtype=torch.float32)
            s0 = 30000
            jj = int(np.argmax(P2["r2_test"]))
            with torch.no_grad():
                cX, cE = model.chamber(cinX, cinE)
                ys = model.simulate(y[s0:s0 + 1], cX[None, s0:s0 + 1000], cE[None, s0:s0 + 1000])[0].numpy()
            tt = c1["t"][s0:s0 + 1000]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=tt, y=y[s0:s0 + 1000, jj].numpy(), name="terukur", line=dict(color=ui.ACCENT, width=2.2)))
            fig.add_trace(go.Scatter(x=tt, y=ys[:, jj], name="simulasi model fisika P1", line=dict(color=ui.CYAN, width=2.2)))
            fig.update_layout(title=f"Simulasi P1 vs terukur · {CH_NAMES[jj]}, rentang uji (R² = {P2['r2_test'][jj]:.3f})",
                              xaxis_title="t (s)", yaxis_title="ln G", legend=dict(orientation="h", y=-0.42, x=0, yanchor="top"))
            st.plotly_chart(fig_layout(fig, 300))

    def panel_308():
        X, meta = d308()
        idx = int(meta.index[meta["lab"] == "eth-1"][0])
        x = X[idx, 0]
        t = np.arange(x.size) / 25.0
        lf = sps.sosfiltfilt(sps.butter_sos(3, 0.01, 25.0, "low"), x, padlen=1500)
        hf = sps.sosfiltfilt(sps.butter_sos(3, 0.07, 25.0, "high"), x, padlen=1500)
        m = (t >= 40) & (t < 170)
        seg = x[m] - np.polyval(np.polyfit(t[m], x[m], 1), t[m])
        Sx = np.abs(sps.rfft(seg * sps.hann(m.sum(), sym=False), n=2 ** 15))
        fr = sps.rfftfreq(2 ** 15, 25.0)
        k = fr < 0.6
        fig = go.Figure()
        fig.add_trace(go.Scattergl(x=t, y=x, name="S1 mentah 25 Hz", line=dict(color="rgba(125,107,209,.35)", width=1)))
        fig.add_trace(go.Scattergl(x=t, y=lf, name="LP 0,01 Hz", mode="lines", line=dict(color=ui.ACCENT, width=3)))
        fig.add_trace(go.Scattergl(x=t, y=hf * 10 + float(np.median(x)), name="HP 0,07 Hz ×10", mode="lines",
                                   line=dict(color=ui.GREEN, width=1.6)))
        fig.add_trace(go.Scatter(x=fr[k], y=Sx[k] / Sx[k].max(), xaxis="x2", yaxis="y2", showlegend=False,
                                 line=dict(color=ui.CYAN, width=1.3), fill="tozeroy", fillcolor="rgba(42,143,176,.12)"))
        fig.update_layout(title="Sinyal UCI 308 eth-1 · S1 mentah vs Butterworth fasa nol",
                          xaxis=dict(title="t (s)", domain=[0, 0.68]),
                          xaxis2=dict(domain=[0.78, 1], anchor="y2", tickfont=dict(size=9), title=dict(text="f (Hz)", font=dict(size=11))),
                          yaxis2=dict(domain=[0, 1], anchor="x2", type="log", tickfont=dict(size=9),
                                      title=dict(text="|DFT| 40–170 s", font=dict(size=11))),
                          legend=dict(orientation="h", y=-0.42, x=0, yanchor="top"))
        st.plotly_chart(fig_layout(fig, 360))

    def panel_270():
        names = dc["uci270_mapping"]
        cpb = dc["uci270_counts_per_batch"]
        fig = go.Figure()
        for k_, nm in names.items():
            fig.add_bar(x=[int(b_) for b_ in cpb], y=[cpb[b_].get(k_, 0) for b_ in cpb], name=nm)
        fig.update_layout(barmode="stack", title="Jumlah sampel per batch dan gas", legend=dict(orientation="h", y=-0.42, x=0, yanchor="top"))
        fig.update_xaxes(title="batch", dtick=1)
        fig.update_yaxes(title="sampel")
        st.plotly_chart(fig_layout(fig, 330))
        rng = dc["uci270_conc_range_ppmv"]
        st.dataframe(pd.DataFrame([[int(k_), nm, dc["uci270_class_counts"][k_], f"{rng[nm][0]:g}–{rng[nm][1]:g}"]
                                   for k_, nm in names.items()],
                                  columns=["kode", "gas", "sampel", "konsentrasi (ppmv)"]), hide_index=True, width="stretch")

    left, right = st.columns([1.15, 1], gap="medium")
    with left:
        with st.container(border=True):
            if DS in ("all", "322") and P1:
                ui.panel_title("Pemrosesan & Visualisasi Sinyal (DSP)")
                panel_322()
            elif DS == "308" and P1:
                ui.panel_title("Pemrosesan & Visualisasi Sinyal (DSP)")
                panel_308()
            elif DS == "270" and dc:
                ui.panel_title("Profil Dataset UCI 270")
                panel_270()
            else:
                st.info("Belum ada hasil untuk dataset ini. Buka **Jalankan Analisis**.")
    with right:
        with st.container(border=True):
            ui.panel_title("Temuan Utama")
            if F:
                ui.findings(F)
            else:
                st.info("Belum ada hasil untuk dataset ini.")

    # ------------------------------------------------ verifikasi dataset
    if dc and DS in ("all", "322", "308"):
        rows_ = []
        if DS in ("all", "322"):
            rows_ += [("UCI 322 etilena–CO", dc["uci322_rows"]["CO"], 4208261, "baris"),
                      ("UCI 322 etilena–CH₄", dc["uci322_rows"]["CH4"], 4178504, "baris")]
        if DS in ("all", "308"):
            rows_ += [("UCI 308", " × ".join(map(str, dc["uci308_shape"])) + f", {dc['uci308_classes']} kelas",
                       "58 × 16 × 7500, 12 kelas", "")]
        if DS == "all":
            rows_ += [("UCI 270", " × ".join(map(str, dc["uci270_shape"])), "13910 × 128", "")]
        def fmt(v, unit):
            return (f"{v:,}".replace(",", ".") + f" {unit}").strip() if isinstance(v, int) else str(v).replace("13910", "13.910")
        trs = []
        for nm, got, ref, unit in rows_:
            ok = (got == ref) if isinstance(ref, int) else (str(got).replace(" ", "") == str(ref).replace(" ", ""))
            pill = '<span class="okpill">✓ COCOK</span>' if ok else '<span class="okpill badpill">✕ BEDA</span>'
            trs.append(f"<tr><td>{nm}</td><td>{fmt(got, unit)}</td><td>{fmt(ref, unit)}</td><td>{pill}</td></tr>")
        with st.container(border=True):
            ui.panel_title("Verifikasi Dataset (Tabel 1 Soal)")
            st.markdown('<table class="vt"><tr><th>Dataset</th><th>Hasil kode</th><th>Tabel 1 soal</th><th>Status</th></tr>'
                        + "".join(trs) + "</table>", unsafe_allow_html=True)

# ================================================================= BAGIAN 1
elif page == "Bagian 1 · Sinyal":
    need(P1, "Bagian 1")
    ui.hero("Bagian 1", "Prapemrosesan dan Analisis Sinyal",
            "Grid seragam, PSD Welch, desimasi ber-anti-aliasing, turunan Savitzky–Golay, respons tangga, dan UCI 308.",
            ["fs: 100 → 10 → 1 Hz", "FIR: Kaiser 80 dB", "SciPy: hanya verifikasi"])
    TAB_NAMES = {1: "Sinyal & set point", 2: "Spektrum & desimasi", 3: "Turunan SG", 4: "Respons tangga", 5: "UCI 308"}
    SHOW = [1, 2, 3, 4, 5] if DS == "all" else ([1, 2, 3, 4] if DS == "322" else [5])
    KIND = MIX if DS == "322" else "CO"
    TAB = dict(zip(SHOW, st.tabs([TAB_NAMES[k] for k in SHOW])))
    if 1 in TAB:
        with TAB[1]:
            c = cache1(KIND)
            cc = st.columns([2, 1])
            chs = cc[0].multiselect("Kanal", [f"ch{i + 1}" for i in range(16)], default=["ch1", "ch5", "ch9"])
            t0, t1_ = cc[1].slider("Rentang waktu (s)", 0, int(c["t"][-1]), (14000, 15200), step=100)
            m = (c["t"] >= t0) & (c["t"] <= t1_)
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.4, 0.6])
            fig.add_trace(go.Scatter(x=c["t"][m], y=c["cX"][m], name=f"{KIND} set point (ppm)", line_shape="hv"), 1, 1)
            fig.add_trace(go.Scatter(x=c["t"][m], y=c["cE"][m] * 25, name="etilena ×25 (ppm)", line_shape="hv"), 1, 1)
            for ch in chs:
                j = int(ch[2:]) - 1
                fig.add_trace(go.Scatter(x=c["t"][m], y=c["G"][m, j], name=ch), 2, 1)
            fig.update_yaxes(title_text="ppm", row=1, col=1)
            fig.update_yaxes(title_text="konduktansi (cache 1 Hz)", row=2, col=1)
            fig.update_xaxes(title_text="t (s)", row=2, col=1)
            st.plotly_chart(fig_layout(fig, 520))
            a = P1["1.1"]["ethylene_CO"]
            k = st.columns(4)
            if KIND != "CO":
                a = P1["1.1"]["ethylene_CH4"]
            k[0].metric("Baris", f"{a['n_rows']:,}")
            k[1].metric("Cap duplikat", f"{a['dup_stamps']:,}")
            k[2].metric("Interval terlewat", f"{a['skipped_intervals']:,}")
            k[3].metric("Kanal 2 ≤ 0", f"{P1['1.1']['ch2_frac_le0'] * 100:.1f} %")
    if 2 in TAB:
        with TAB[2]:
            cc = st.columns([1, 1, 1])
            ch = cc[0].selectbox("Kanal PSD", [f"ch{i + 1}" for i in CH_OK], index=3)
            start = cc[1].number_input("Mulai segmen (s)", 1200, 40000, 14000, step=100)
            L = cc[2].select_slider("Panjang segmen (s)", [300, 600, 1200, 2400], value=1200)
            tg, Xg = grid100(KIND)
            i0 = int(start * 100)
            x = np.asarray(Xg[i0:i0 + L * 100, 2 + int(ch[2:]) - 1], dtype=float)
            f, P = sps.welch(x, 100.0, nperseg=2 ** 13)
            fig = go.Figure(go.Scatter(x=f[1:], y=P[1:], name=ch))
            fig.add_vline(x=0.5, line_dash="dot", annotation_text="Nyquist 1 Hz")
            fig.add_vline(x=5.0, line_dash="dot", annotation_text="Nyquist 10 Hz")
            fig.update_xaxes(type="log", title="f (Hz)")
            fig.update_yaxes(type="log", title="PSD")
            fig.update_layout(title=f"PSD Welch {ch}, {L} s @100 Hz (implementasi sendiri)")
            cA, cB = st.columns(2)
            cA.plotly_chart(fig_layout(fig, 380))
            h1, h2 = ed.aa_filters()
            fig = make_subplots(rows=1, cols=2, subplot_titles=[f"Tahap 1 100→10 Hz ({len(h1)} tap)", f"Tahap 2 10→1 Hz ({len(h2)} tap)"])
            for col, (h, fs, fn) in enumerate([(h1, 100.0, 5.0), (h2, 10.0, 0.5)], 1):
                ff, H = sps.freqz_fir(h, fs)
                fig.add_trace(go.Scatter(x=ff, y=20 * np.log10(np.abs(H) + 1e-12), showlegend=False), 1, col)
                fig.add_vline(x=fn, line_dash="dash", line_color="#fb7185", row=1, col=col)
                fig.update_yaxes(range=[-140, 5], title_text="|H| (dB)", row=1, col=col)
                fig.update_xaxes(title_text="f (Hz)", row=1, col=col)
            cB.plotly_chart(fig_layout(fig, 380))
            rows = [[k, v["f99_hz"] * 1e3, v["power_frac_below_0p05hz"] * 100, v["line_hz"], v["line_snr_db"]]
                    for k, v in P1["1.2"]["per_channel"].items()]
            st.dataframe(pd.DataFrame(rows, columns=["Kanal", "f99 (mHz)", "Daya < 0,05 Hz (%)", "Garis (Hz)", "SNR garis (dB)"]).round(3),
                         hide_index=True, width="stretch")
            d3 = P1["1.3"]
            st.caption(f"Redaman minimum di atas Nyquist baru: {d3['stage1']['min_atten_above_new_nyquist_db']:.1f} dB. "
                       f"Galat maks. vs scipy.signal.decimate: {d3['scipy_decimate_max_rel_err_to_range'] * 100:.2f} % rentang kanal. "
                       f"Desimasi tanpa filter: selisih RMS {P1['1.2']['naive_vs_aa_ch5_rel_rms_diff'] * 100:.1f} % (ch5).")
    if 3 in TAB:
        with TAB[3]:
            cc = st.columns(3)
            W1 = cc[0].slider("Jendela SG 1 (sampel @100 Hz)", 11, 301, 51, step=10)
            W2 = cc[1].slider("Jendela SG 2", 11, 601, 201, step=10)
            po = cc[2].selectbox("Orde polinomial", [2, 3, 4], index=0)
            tg, Xg = grid100(KIND)
            i0 = 1400000
            y = np.log(np.asarray(Xg[i0:i0 + 60000, 2 + 4], dtype=float))
            tt = np.arange(len(y)) / 100
            fd = sps.finite_diff(y, 0.01)
            d1 = sps.savgol(y, W1 if W1 % 2 else W1 + 1, po, 1, 0.01)
            d2 = sps.savgol(y, W2 if W2 % 2 else W2 + 1, po, 1, 0.01)
            ref = sps.savgol(y, 1001, 3, 1, 0.01)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=tt[::5], y=fd[::5], name="beda hingga", line=dict(color="rgba(148,163,184,.55)", width=1)))
            fig.add_trace(go.Scatter(x=tt[::5], y=d1[::5], name=f"SG W={W1}"))
            fig.add_trace(go.Scatter(x=tt[::5], y=d2[::5], name=f"SG W={W2}"))
            lim = float(np.percentile(np.abs(ref), 99.5) * 4)
            fig.update_yaxes(range=[-lim, lim], title="d ln G / dt (1/s)")
            fig.update_xaxes(title="t − 14000 (s)")
            fig.update_layout(title="Turunan ln G ch5 pada 100 Hz")
            st.plotly_chart(fig_layout(fig, 380))
            s = slice(600, -600)
            k = st.columns(3)
            k[0].metric("Derau beda hingga", f"{np.std((fd - ref)[s]):.4f} 1/s")
            k[1].metric(f"Derau SG W={W1}", f"{np.std((d1 - ref)[s]):.4f} 1/s")
            k[2].metric(f"Derau SG W={W2}", f"{np.std((d2 - ref)[s]):.4f} 1/s")
    if 4 in TAB:
        with TAB[4]:
            ps = P1["1.5"]["per_sensor"]
            df = pd.DataFrame([[k, v["tau_up_median_s"], v["tau_down_median_s"], v["delay_median_s"],
                                v["xcorr_delay_CO_s"], v["xcorr_delay_C2H4_s"], v["n_up"], v["n_down"]] for k, v in ps.items()],
                              columns=["Kanal", "τ⁺ (s)", "τ⁻ (s)", "tunda fit (s)", "tunda xcorr CO (s)", "tunda xcorr C₂H₄ (s)", "n naik", "n turun"])
            fig = go.Figure()
            fig.add_bar(x=df["Kanal"], y=df["τ⁺ (s)"], name="τ⁺")
            fig.add_bar(x=df["Kanal"], y=df["τ⁻ (s)"], name="τ⁻")
            fig.add_hline(y=12, line_dash="dash", annotation_text="τc = V/Q = 12 s")
            fig.update_layout(title=f"Median τ dari {P1['1.5']['n_isolated_single_gas']} transisi terisolasi", barmode="group")
            st.plotly_chart(fig_layout(fig, 360))
            st.dataframe(df.round(1), hide_index=True, width="stretch")
    if 5 in TAB:
        with TAB[5]:
            X, meta = d308()
            cc = st.columns([1, 1, 1, 1])
            lab = cc[0].selectbox("Sampel", meta["lab"].tolist(), index=2)
            idx = int(meta.index[meta["lab"] == lab][0])
            sens = cc[1].selectbox("Sensor", [f"S{i + 1}" for i in range(16)])
            flp = cc[2].number_input("LP (Hz)", 0.002, 0.05, 0.01, step=0.002, format="%.3f")
            fhp = cc[3].number_input("HP (Hz)", 0.02, 0.2, 0.07, step=0.01, format="%.2f")
            x = X[idx]
            t = np.arange(x.shape[1]) / 25.0
            m = (t >= 40) & (t < 170)
            seg = np.stack([s - np.polyval(np.polyfit(t[m], s, 1), t[m]) for s in x[:, m]])
            Sx = np.abs(sps.rfft(seg * sps.hann(m.sum(), sym=False), n=2 ** 16, axis=1))
            Sx = (Sx / Sx.max(1, keepdims=True)).mean(0)
            fr = sps.rfftfreq(2 ** 16, 25.0)
            b = (fr > 0.04) & (fr < 0.12)
            fb = fr[b][np.argmax(Sx[b])]
            j = int(sens[1:]) - 1
            lf = sps.sosfiltfilt(sps.butter_sos(3, flp, 25.0, "low"), x[j], padlen=1500)
            hf = sps.sosfiltfilt(sps.butter_sos(3, fhp, 25.0, "high"), x[j], padlen=1500)
            cA, cB = st.columns(2)
            fig = go.Figure(go.Scatter(x=fr, y=Sx, name="spektrum"))
            for h in range(1, 5):
                fig.add_vline(x=h * fb, line_dash="dot", line_color="#fb7185")
            fig.update_xaxes(range=[0, 0.6], title="f (Hz)")
            fig.update_yaxes(type="log", range=[-4, 0.1])
            fig.update_layout(title=f"Spektrum 40–170 s (Hann, detrend) · f_b = {fb:.4f} Hz")
            cA.plotly_chart(fig_layout(fig, 380))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=t, y=x[j], name=f"{sens} mentah", line=dict(color="rgba(148,163,184,.55)")))
            fig.add_trace(go.Scatter(x=t, y=lf, name=f"LP {flp:g} Hz"))
            fig.add_trace(go.Scatter(x=t, y=hf * 10, name=f"HP {fhp:g} Hz ×10"))
            fig.update_layout(title="Butterworth orde 3 fasa nol (implementasi sendiri)")
            fig.update_xaxes(title="t (s)")
            cB.plotly_chart(fig_layout(fig, 380))
            fr_ = P1["1.6"]["feature_reconstruction"]
            st.dataframe(pd.DataFrame([[k, v["pearson_r"], v["rmse"], v["ls_scale"]] for k, v in fr_.items()],
                                      columns=["Definisi kandidat", "r Pearson", "RMSE", "skala LS"]).round(3),
                         hide_index=True, width="stretch")
            st.caption("Rekonstruksi Alf/Ahf dibandingkan dengan features.csv untuk sampel eth-1.")

# ================================================================= BAGIAN 2
elif page == "Bagian 2 · P1 identifikasi":
    need(P2, "Bagian 2")
    ui.hero("Bagian 2", f"P1 · Identifikasi Sistem dengan Simulasi Terdiferensiasi ({GAS})",
            "Parameter {g0, kX, kE, β, τ⁺, τ⁻} per sensor dilatih dengan multiple shooting (Euler di PyTorch).",
            [f"td: {P2['td_s']:.1f} s", f"W: {P2['W']} s", "latih: 1200–24000 s", "uji: 24000 s–akhir"])
    r2t = np.array(P2["r2_test"])
    k = st.columns(4)
    k[0].metric("Median R² uji", f"{np.median(r2t):.3f}")
    k[1].metric("Rerata R² latih", f"{np.mean(P2['r2_train']):.3f}")
    k[2].metric("Kanal R² uji ≥ 0,85", f"{int((r2t >= 0.85).sum())}/{len(r2t)}")
    k[3].metric("Waktu latih", f"{P2['train_time_s']:.0f} s")
    t1, t2, t3 = st.tabs(["Simulasi vs terukur", "R² & parameter", "Ablasi"])
    with t1:
        model = p2_model(MIX, (RES / f"part2_model{SFX}.pt").stat().st_mtime if (RES / f"part2_model{SFX}.pt").exists() else 0.0)
        if model is None:
            st.warning("results/part2_model.pt tidak ada.")
        else:
            import torch
            c = cache1(MIX)
            cc = st.columns([1, 2])
            ch = cc[0].selectbox("Kanal", CH_NAMES, index=int(np.argmin(r2t)))
            s0 = cc[1].slider("Mulai potongan (s)", 1200, int(c["t"][-1]) - 1000, 30000, step=100)
            j = CH_NAMES.index(ch)
            y = torch.tensor(np.log(np.clip(c["G"][:, CH_OK], 1, None)), dtype=torch.float32)
            cinX = torch.tensor(c["cX"] / SCALE[MIX], dtype=torch.float32)
            cinE = torch.tensor(c["cE"] / SCALE["C2H4"], dtype=torch.float32)
            with torch.no_grad():
                cX, cE = model.chamber(cinX, cinE)
                ys = model.simulate(y[s0:s0 + 1], cX[None, s0:s0 + 1000], cE[None, s0:s0 + 1000])[0].numpy()
            tt = c["t"][s0:s0 + 1000]
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(go.Scatter(x=tt, y=y[s0:s0 + 1000, j].numpy(), name="terukur"))
            fig.add_trace(go.Scatter(x=tt, y=ys[:, j], name="simulasi free run", line=dict(dash="dash")))
            fig.add_trace(go.Scatter(x=tt, y=c["cX"][s0:s0 + 1000], name=f"{GAS} set point", line=dict(color="rgba(148,163,184,.55)", shape="hv")), secondary_y=True)
            fig.add_trace(go.Scatter(x=tt, y=cX[s0:s0 + 1000].numpy() * SCALE[MIX], name=f"{GAS} chamber", line=dict(color="#a78bfa", width=1)), secondary_y=True)
            fig.update_yaxes(title_text="ln G", secondary_y=False)
            fig.update_yaxes(title_text="ppm", secondary_y=True, showgrid=False)
            fig.update_layout(title=f"{ch} · R² uji = {r2t[j]:.3f} {'(rentang uji)' if s0 >= 24000 else '(rentang latih)'}")
            st.plotly_chart(fig_layout(fig, 430))
    with t2:
        fig = go.Figure()
        fig.add_bar(x=P2["channels"], y=P2["r2_train"], name="latih")
        fig.add_bar(x=P2["channels"], y=np.clip(r2t, -1, None), name="uji",
                    marker_color=["#22d3ee" if v >= 0.85 else "#fb7185" for v in r2t])
        fig.update_yaxes(range=[-1, 1.05], title="R²")
        fig.update_layout(barmode="group", title="R² free run (inisialisasi ulang tiap 1000 s)")
        st.plotly_chart(fig_layout(fig, 340))
        df = pd.DataFrame({"Kanal": P2["channels"], "R² latih": P2["r2_train"], "R² uji": P2["r2_test"],
                           "τ⁺ (s)": P2["tau_up"], "τ⁻ (s)": P2["tau_down"], "τ⁺ B1.5": P2.get("tau_part1_up"),
                           "τ⁻ B1.5": P2.get("tau_part1_down"), "β": P2["beta"],
                           "Δg0 uji−latih": P2["baseline_shift_test_minus_train"], "bias uji": P2["test_bias"]})
        st.dataframe(df.round(3), hide_index=True, width="stretch")
    with t3:
        A = P2["ablation"]
        rows = [["Asimetris + chamber, W=200 (utama)", A["asymmetric_main"]], ["τ simetris", A["symmetric"]],
                ["Tanpa chamber (hanya tunda)", A["no_chamber"]], ["W = 100 s", A["W"]["100"]], ["W = 400 s", A["W"]["400"]]]
        st.dataframe(pd.DataFrame([[n, v["r2_train_mean"], v["r2_test_mean"], v["r2_test_median"], v["td_s"], v["final_loss"] * 1e3]
                                   for n, v in rows],
                                  columns=["Konfigurasi", "R² latih rerata", "R² uji rerata", "R² uji median", "td (s)", "MSE ×10³"]).round(3),
                     hide_index=True, width="stretch")
        fig = go.Figure()
        for n, v in rows:
            fig.add_trace(go.Scatter(x=P2["channels"], y=np.clip(v["r2_test"], -1, None), mode="lines+markers", name=n))
        fig.update_layout(title="R² uji per kanal untuk tiap ablasi")
        st.plotly_chart(fig_layout(fig, 360))

# ================================================================= BAGIAN 3
elif page == "Bagian 3 · P2 masalah balik":
    need(P3, "Bagian 3")
    fr, lm = [1.0, 0.1, 0.03], [0.0, 1e-3, 1e-2, 1e-1, 1.0]
    S = P3["setup"]
    ui.hero("Bagian 3", f"P2 · Masalah Balik: Menaksir Konsentrasi ({GAS} + C₂H₄)",
            "Estimator jendela 81 s + residual ODE (parameter P1 dibekukan) sebagai regularisasi.",
            [f"jendela: {S['window_s']} s", "label: blok 200 s", "seed: 2026–2028", "kolokasi: rentang latih"])
    gas = st.radio("Gas", [GAS, "C₂H₄"], horizontal=True)
    g = 0 if gas == GAS else 1
    sel = P3["lambda_selection"]
    k = st.columns(4)
    for i, f_ in enumerate(fr):
        ls = sel[f"{f_:g}"]["lambda_star_by_val"]
        k[i].metric(f"Label {f_:g}: λ* (validasi)", f"{ls:g}",
                    f"RMSE uji {P3[f'{f_:g}_{ls:g}']['rmse_ppm'][g]:.2f} ppm", delta_color="off")
    k[3].metric("Inversi fisika (a)", f"{P3['physics_only']['rmse_ppm'][g]:.2f} ppm")
    t1, t2, t3, t4 = st.tabs(["Grid fraksi × λ", "Kompromi λ", "Diagnostik", "Plot 1200 s"])
    with t1:
        M = np.array([[P3[f"{f_:g}_{l:g}"]["rmse_ppm"][g] for l in lm] for f_ in fr])
        Sd = np.array([[P3[f"{f_:g}_{l:g}"]["rmse_ppm_std"][g] for l in lm] for f_ in fr])
        fig = go.Figure(go.Heatmap(z=M, x=[f"{l:g}" for l in lm], y=[f"{f_:g}" for f_ in fr], colorscale="Viridis",
                                   reversescale=True, text=[[f"{M[i, j]:.2f}<br>±{Sd[i, j]:.2f}" for j in range(5)] for i in range(3)],
                                   texttemplate="%{text}", colorbar=dict(title="ppm")))
        fig.update_xaxes(title="λ", type="category")
        fig.update_yaxes(title="fraksi label", type="category")
        fig.update_layout(title=f"RMSE uji {gas} (rerata ± sb 3 seed)")
        st.plotly_chart(fig_layout(fig, 360))
        rows = []
        for f_ in fr:
            for l in lm:
                v = P3[f"{f_:g}_{l:g}"]
                rows.append([f_, l, v["rmse_ppm"][g], v["rmse_ppm_std"][g], v["r2"][g], v["lag_s"][g], v["val_rmse_ppm"][g]])
        st.dataframe(pd.DataFrame(rows, columns=["fraksi", "λ", "RMSE uji", "± sb", "R²", "tunda efektif (s)", "RMSE validasi"]).round(3),
                     hide_index=True, width="stretch")
    with t2:
        fig = go.Figure()
        xs = [f"{l:g}" for l in lm]
        for f_ in fr:
            fig.add_trace(go.Scatter(x=xs, y=[P3[f"{f_:g}_{l:g}"]["rmse_ppm"][g] for l in lm], name=f"label {f_:g}",
                                     error_y=dict(array=[P3[f"{f_:g}_{l:g}"]["rmse_ppm_std"][g] for l in lm]), mode="lines+markers"))
        fig.add_hline(y=P3["physics_only"]["rmse_ppm"][g], line_dash="dash", line_color="#fb7185", annotation_text="inversi fisika")
        fig.update_xaxes(type="category", title="λ")
        fig.update_yaxes(title=f"RMSE uji {gas} (ppm)")
        fig.update_layout(title="Memperbesar λ menarik semua kurva ke solusi inversi fisika")
        st.plotly_chart(fig_layout(fig, 420))
    with t3:
        ex = P3.get("residual_good_sensors_only")
        tr = P3.get("transductive_colloc_on_test_inputs", {})
        rows = []
        for key in ["0.1_0.01", "0.1_0.1", "0.1_1", "0.03_0.01", "0.03_0.1", "0.03_1"]:
            base = P3[key]["rmse_ppm"][g]
            sub = ex[key]["rmse_ppm"][g] if ex and key in ex else None
            trv = tr[key]["rmse_ppm"][g] if key in tr else None
            rows.append([key.replace("_", " · λ="), base, sub, trv])
        rows.append(["inversi fisika", P3["physics_only"]["rmse_ppm"][g], ex["physics_only"]["rmse_ppm"][g] if ex else None, None])
        st.dataframe(pd.DataFrame(rows, columns=["konfigurasi", "residual 15 sensor", "residual sensor R²latih≥0,9",
                                                 "+ kolokasi pada masukan uji"]).round(2),
                     hide_index=True, width="stretch")
        if ex:
            st.caption("Sensor dengan R² latih ≥ 0,9 (dipilih dari data latih Bagian 2): " + ", ".join(ex["sensors"]))
    with t4:
        p = FIG / f"p3_estimate_vs_true{SFX}.png"
        if p.exists():
            st.image(str(p), width="stretch")

# ================================================================= BAGIAN 4
elif page == "Bagian 4 · P3 PINN kontinu":
    sets = sorted(p.name for p in RES.glob("part4_results*.json"))
    if sets:
        pick4 = st.selectbox("Hasil sampel UCI 308", sets, format_func=lambda n: "baku: eth-1, ace-1, ace-0.1-eth-1"
                             if n == "part4_results.json" else n[len("part4_results_"):-5].replace("+", ", "))
        P4 = J(pick4)
        SFX4 = pick4[len("part4_results"):-5]
    need(P4, "Bagian 4")
    labs = [k for k in P4 if not k.startswith("tau_")]
    ui.hero("Bagian 4", "P3 · PINN Waktu-Kontinu dengan Autograd",
            "FourierNet t ↦ [ŷ₁..ŷ₁₆, u]; residual τᵢ dŷᵢ/dt − (Kᵢu − ŷᵢ) dari torch.autograd.grad pada titik kolokasi acak.",
            ["fs: 25 → 5 Hz", f"τmin: {P4[labs[0]]['tau_min']} s", "max u = 1", "u = softplus ≥ 0"])
    k = st.columns(len(labs) + 1)
    for i, l in enumerate(labs):
        k[i].metric(l, f"τ median {np.median(P4[l]['tau']):.2f} s", f"R² median {np.median(P4[l]['r2_fit']):.3f}", delta_color="off")
    k[-1].metric("CV τ median", f"{P4['tau_stability']['cv_median']:.2f}")
    t1, t2, t3, t4 = st.tabs(["τ antar-sampel", "Validasi frekuensi", "Pengaruh τmin", "u(t) & kecocokan"])
    with t1:
        fig = go.Figure()
        for l in labs:
            fig.add_bar(x=[f"S{i + 1}" for i in range(16)], y=P4[l]["tau"], name=l)
        fig.add_hline(y=P4[labs[0]]["tau_min"], line_dash="dot", annotation_text="τmin")
        fig.update_yaxes(type="log", title="τᵢ (s)")
        fig.update_layout(barmode="group", title="Konstanta waktu per sensor")
        st.plotly_chart(fig_layout(fig, 380))
        st_ = P4["tau_stability"]
        df = pd.DataFrame({"Sensor": [f"S{i + 1}" for i in range(16)], **{f"τ {l}": P4[l]["tau"] for l in labs},
                           "rerata": st_["mean"], "sb": st_["std"], "CV": st_["cv"]})
        st.dataframe(df.round(3), hide_index=True, width="stretch")
    with t2:
        l = st.selectbox("Sampel", labs)
        o = P4[l]
        fig = make_subplots(rows=1, cols=2, subplot_titles=["Rasio amplitudo di f_b", "Fasa di f_b"])
        tt = np.logspace(-0.5, 1.7, 100)
        fig.add_trace(go.Scatter(x=o["tau"], y=o["ratio_measured"], mode="markers", name="terukur",
                                 text=[f"S{i + 1}" for i in range(16)]), 1, 1)
        fig.add_trace(go.Scatter(x=tt, y=1 / np.sqrt(1 + (2 * np.pi * o["fb"] * tt) ** 2), name="1/√(1+(2πf_bτ)²)"), 1, 1)
        fig.add_trace(go.Scatter(x=o["tau"], y=o["phase_measured_rad"], mode="markers", name="fasa terukur",
                                 text=[f"S{i + 1}" for i in range(16)]), 1, 2)
        fig.add_trace(go.Scatter(x=tt, y=-np.arctan(2 * np.pi * o["fb"] * tt), name="−atan(2πf_bτ)"), 1, 2)
        fig.update_xaxes(type="log", title_text="τᵢ (s)")
        fig.update_yaxes(type="log", title_text="|Y(f_b)|/(K|U(f_b)|)", row=1, col=1)
        fig.update_yaxes(title_text="rad", row=1, col=2)
        st.plotly_chart(fig_layout(fig, 400))
        st.caption(f"f_b = {o['fb']:.4f} Hz. Untuk 2πf_bτ ≫ 1 fasa teori jenuh di −π/2, sehingga uji fasa hampir tidak "
                   "membedakan nilai τ yang besar; rasio amplitudo masih turun ∝ 1/τ.")
    with t3:
        sw = P4.get(f"tau_min_sweep_{labs[0]}", {})
        if sw:
            fig = go.Figure()
            for tm, v in sw.items():
                fig.add_trace(go.Scatter(x=[f"S{i + 1}" for i in range(16)], y=v["tau"], mode="lines+markers", name=f"τmin = {tm} s"))
            fig.add_trace(go.Scatter(x=[f"S{i + 1}" for i in range(16)], y=P4[labs[0]]["tau"], mode="lines+markers",
                                     name=f"τmin = {P4[labs[0]]['tau_min']} s (utama)", line=dict(dash="dash")))
            fig.update_yaxes(type="log", title="τᵢ (s)")
            fig.update_layout(title=f"Sapuan τmin pada sampel {labs[0]}")
            st.plotly_chart(fig_layout(fig, 400))
            st.dataframe(pd.DataFrame([[tm, v["n_at_bound"], v["tau_min_sensor"], v["final_L_data"], v["final_L_phys"]] for tm, v in sw.items()],
                                      columns=["τmin", "sensor di batas", "τ terkecil", "L_data akhir", "L_fisika akhir"]),
                         hide_index=True, width="stretch")
    with t4:
        p = FIG / f"p4_u_and_fit{SFX4}.png"
        if p.exists():
            st.image(str(p), width="stretch")

# ================================================================= BONUS
elif page == "Bonus · drift UCI 270":
    need(PB, "Bonus")
    ui.hero("Bagian Bonus", "Drift 36 Bulan: Regresi Berpandu Hukum Pangkat",
            "Decoder fisika ln ΔR_s = α_s + δ_s(b) + β_s ln ĉ dengan offset drift yang halus antar-batch; label hanya batch 1–2.",
            ["Ts EMA: 0,01 s", "acuan: batch 1"])
    k = st.columns(3)
    for i, (a, t) in enumerate(PB["B1"]["tau_s"].items()):
        cr = PB["B1"]["ema_rise_vs_dR"][a]["median_corr_logdR_logEMA"]
        k[i].metric(f"α = {a}", f"τ = {t:.3f} s", f"r(ln ΔR, ln EMA) = {cr:.2f}", delta_color="off")
    gname = st.selectbox("Gas", list(PB["B2_B3"]))
    r = PB["B2_B3"][gname]
    bs = sorted(int(b) for b in r["per_batch"])
    rows = [[b, r["per_batch"][str(b)]["n"], r["per_batch"][str(b)]["rmse_lnc_data_only"], r["per_batch"][str(b)]["rmse_lnc_physics"],
             r["per_batch"][str(b)]["mean_bias_lnc_physics"], ", ".join(f"{c:g}" for c in r["per_batch"][str(b)]["conc_levels"][:6])]
            for b in bs]
    df = pd.DataFrame(rows, columns=["batch", "n", "RMSE ln c data-saja", "RMSE ln c fisika", "bias ln c fisika", "level konsentrasi (ppmv)"])
    fig = go.Figure()
    fig.add_bar(x=df["batch"], y=df["RMSE ln c data-saja"], name="data-saja (ridge)")
    fig.add_bar(x=df["batch"], y=df["RMSE ln c fisika"], name="decoder fisika")
    fig.add_vrect(x0=0.5, x1=2.5, fillcolor="#f28c28", opacity=0.08, annotation_text="berlabel")
    fig.update_layout(barmode="group", title=f"RMSE ln c per batch · {gname}")
    fig.update_xaxes(title="batch", dtick=1)
    st.plotly_chart(fig_layout(fig, 380))
    st.dataframe(df.round(3), hide_index=True, width="stretch")
    st.caption("Batch dengan satu level konsentrasi membuat pergeseran δ_s(b) dan pergeseran ln c seluruh batch tak terbedakan "
               "(δ_s → δ_s − β_s κ, ln c → ln c + κ); hanya prior kehalusan yang memisahkannya.")

# ================================================================= JALANKAN
elif page == "Jalankan":
    ui.hero("Jalankan", "Jalankan Ulang Tiap Bagian",
            "Pilih dataset di sidebar; proses berjalan di latar belakang dan log ditulis ke results/log_ui_*.txt. Bagian 3 butuh hasil Bagian 2 untuk campuran yang sama.",
            [f"python: {Path(sys.executable).name}"])
    TASKS = {}
    if DS in ("all", "322"):
        if MIX == "CO":
            TASKS["Bagian 1 (~20 s)"] = ["eas_pinn.py", "--part", "1"]
        TASKS[f"Bagian 2 · {GAS} (~5 menit)"] = ["eas_pinn.py", "--part", "2", "--mix", MIX]
        TASKS[f"Bagian 3 · {GAS} (~25 menit)"] = ["eas_pinn.py", "--part", "3", "--mix", MIX]
    if DS in ("all", "308"):
        labs308 = sorted(d308()[1]["lab"].tolist())
        cc = st.columns([3, 1])
        smp = cc[0].multiselect("Sampel UCI 308 untuk Bagian 4", labs308, default=list(P4_DEFAULT),
                                help="Pilihan selain eth-1, ace-1, ace-0.1-eth-1 disimpan ke part4_results_<sampel>.json "
                                     "sehingga hasil laporan tidak tertimpa.")
        nosweep = cc[1].checkbox("Tanpa sapuan τmin", value=tuple(smp) != P4_DEFAULT, help="Lebih cepat ±3 kali.")
        args4 = ["eas_pinn.py", "--part", "4"] + (["--samples", ",".join(smp)] if tuple(smp) != P4_DEFAULT else [])
        args4 += ["--no-sweep"] if nosweep else []
        if smp:
            TASKS[f"Bagian 4 · {len(smp)} sampel (~{5 * len(smp) + (0 if nosweep else 6)} menit)"] = args4
    if DS in ("all", "270"):
        TASKS["Bonus (< 1 menit)"] = ["eas_pinn.py", "--part", "bonus"]
    TASKS["Verifikasi SPS vs SciPy"] = ["verify_sps.py"]
    TASKS["Buat tabel laporan"] = ["make_tables.py"]
    st.caption(f"Dataset: **{ds_name}**. Ganti dataset di sidebar untuk tombol lain.")
    running = st.session_state.get("proc")
    alive = running is not None and running["p"].poll() is None
    cols = st.columns(4)
    for i, (name, args) in enumerate(TASKS.items()):
        if cols[i % 4].button(name, disabled=alive, width="stretch"):
            log = RES / f"log_ui_{'part' + args[2] if args[0] == 'eas_pinn.py' else Path(args[0]).stem}.txt"
            fh = open(log, "w", encoding="utf-8")
            p = subprocess.Popen([sys.executable, "-u", *args], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            st.session_state["proc"] = {"p": p, "name": name, "log": log}
            st.rerun()
    if running:
        p = running["p"]
        rc = p.poll()
        state = "berjalan" if rc is None else ("selesai" if rc == 0 else f"gagal (kode {rc})")
        st.markdown(f"### {running['name']} · {state}")
        c1, c2 = st.columns([1, 1])
        if c1.button("Perbarui log", width="stretch"):
            st.rerun()
        if rc is None and c2.button("Hentikan", width="stretch"):
            p.terminate()
            st.rerun()
        txt = running["log"].read_text(encoding="utf-8", errors="replace") if running["log"].exists() else ""
        txt = "\n".join(l for l in txt.splitlines() if "UserWarning" not in l and "detach()" not in l)
        st.code(txt[-6000:] or "(belum ada keluaran)", language="text")
        if rc is not None:
            st.cache_data.clear()

# ================================================================= UNDUH
elif page == "Unduh":
    ui.hero("Unduh", "Berkas Hasil dan Laporan", "JSON sesuai skema Lampiran A, figur, dan sumber LaTeX laporan.")
    st.markdown("### Berkas hasil (JSON)")
    cols = st.columns(3)
    for i, p in enumerate(sorted(RES.glob("*.json"))):
        cols[i % 3].download_button(p.name, p.read_bytes(), file_name=p.name, mime="application/json", width="stretch")
    st.markdown("### Figur")
    figs = sorted(FIG.glob("*.png"))
    pick = st.selectbox("Figur", [f.name for f in figs])
    if pick:
        st.image(str(FIG / pick), width="stretch")
        st.download_button("Unduh figur", (FIG / pick).read_bytes(), file_name=pick, mime="image/png")
    tex = ROOT / "laporan" / "laporan_eas.tex"
    if tex.exists():
        st.markdown("### Laporan")
        st.download_button("laporan_eas.tex", tex.read_bytes(), file_name="laporan_eas.tex")

ui.footer()
