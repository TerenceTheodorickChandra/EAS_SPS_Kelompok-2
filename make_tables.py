"""Membuat tabel LaTeX laporan langsung dari results/*.json (agar semua angka berasal dari kode).
    python make_tables.py  ->  laporan/tables/*.tex
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OUT = ROOT / "laporan" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def w(name, s):
    (OUT / name).write_text(s, encoding="utf-8")


def f(x, d=1):
    return "--" if x is None else f"{x:.{d}f}"


def t_part1():
    o = json.load(open(RES / "part1_metrics.json"))
    p15 = o["1.5"]["per_sensor"]
    p12 = o["1.2"]["per_channel"]
    rows = []
    for c, v in p15.items():
        rows.append(f"{c} & {f(v['tau_up_median_s'])} & {f(v['tau_down_median_s'])} & {f(v['delay_median_s'], 0)} & "
                    f"{v['xcorr_delay_CO_s']} & {v['xcorr_delay_C2H4_s']} & {p12[c]['f99_hz'] * 1e3:.1f} \\\\")
    w("t1_steps.tex", "\\begin{tabular}{lrrrrrr}\\toprule\n"
      "Kanal & $\\tau^+$ & $\\tau^-$ & $t_d$ & $\\ell_{CO}$ & $\\ell_{E}$ & $f_{99}$ \\\\\n"
      " & (s) & (s) & (s) & (s) & (s) & (mHz) \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")
    a = o["1.1"]["ethylene_CO"]
    b = o["1.1"]["ethylene_CH4"]
    d3 = o["1.3"]
    w("t1_grid.tex", "\\begin{tabular}{lrr}\\toprule\n & et.--CO & et.--CH$_4$ \\\\\\midrule\n"
      f"Baris & {a['n_rows']:,} & {b['n_rows']:,} \\\\\n"
      f"Cap duplikat ($\\Delta t=0$) & {a['dup_stamps']:,} & {b['dup_stamps']:,} \\\\\n"
      f"Interval terlewat ($\\Delta t\\ge 0{{,}}02$ s) & {a['skipped_intervals']:,} & {b['skipped_intervals']:,} \\\\\n"
      f"Sampel terlewat & {a['skipped_samples']:,} & {b['skipped_samples']:,} \\\\\n"
      "\\bottomrule\\end{tabular}\n")
    return o


def t_part2():
    o = json.load(open(RES / "part2_metrics.json"))
    rows = []
    for i, c in enumerate(o["channels"]):
        rows.append(f"{c} & {o['r2_train'][i]:.3f} & {o['r2_test'][i]:.3f} & {o['tau_up'][i]:.1f} & {o['tau_down'][i]:.1f} & "
                    f"{o['tau_part1_up'][i]:.1f}/{o['tau_part1_down'][i]:.1f} & {o['beta'][i]:.2f} & "
                    f"{o['baseline_shift_test_minus_train'][i]:+.2f} \\\\")
    w("t2_r2.tex", "\\begin{tabular}{lrrrrrrr}\\toprule\n"
      "Kanal & $R^2_{\\rm latih}$ & $R^2_{\\rm uji}$ & $\\tau^+$ & $\\tau^-$ & B1.5 & $\\beta$ & $\\Delta g_0$ \\\\\\midrule\n"
      + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")
    A = o["ablation"]
    rows = []
    for name, v in [("Asimetris, chamber, $W$=200 (utama)", A["asymmetric_main"]), ("$\\tau$ simetris", A["symmetric"]),
                    ("Tanpa chamber (hanya tunda)", A["no_chamber"]), ("$W$ = 100 s", A["W"]["100"]),
                    ("$W$ = 400 s", A["W"]["400"])]:
        rows.append(f"{name} & {v['r2_train_mean']:.3f} & {v['r2_test_mean']:.3f} & {v['r2_test_median']:.3f} & "
                    f"{v['td_s']:.1f} & {v['final_loss'] * 1e3:.2f} \\\\")
    w("t2_ablation.tex", "\\begin{tabular}{lrrrrr}\\toprule\n"
      "Konfigurasi & $\\bar R^2_{\\rm latih}$ & $\\bar R^2_{\\rm uji}$ & med. $R^2_{\\rm uji}$ & $t_d$ (s) & MSE$\\times10^3$ \\\\\\midrule\n"
      + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")
    return o


def t_part3():
    o = json.load(open(RES / "part3_results.json"))
    fracs = [1.0, 0.1, 0.03]
    lams = [0.0, 1e-3, 1e-2, 1e-1, 1.0]
    rows = []
    for fr in fracs:
        for lam in lams:
            v = o[f"{fr:g}_{lam:g}"]
            rows.append(f"{fr:g} & {lam:g} & {v['rmse_ppm'][0]:.1f}$\\pm${v['rmse_ppm_std'][0]:.1f} & "
                        f"{v['rmse_ppm'][1]:.2f}$\\pm${v['rmse_ppm_std'][1]:.2f} & {v['r2'][0]:.2f} & {v['r2'][1]:.2f} & "
                        f"{v['lag_s'][0]:.1f} & {v['lag_s'][1]:.1f} & {v['val_rmse_ppm'][0]:.1f} \\\\")
        rows.append("\\midrule")
    p = o["physics_only"]
    rows.append(f"\\multicolumn{{2}}{{l}}{{Inversi fisika (a)}} & {p['rmse_ppm'][0]:.1f} & {p['rmse_ppm'][1]:.2f} & "
                f"{p['r2'][0]:.2f} & {p['r2'][1]:.2f} & {p['lag_s'][0]} & {p['lag_s'][1]} & {p['val']['rmse_ppm'][0]:.1f} \\\\")
    w("t3_grid.tex", "\\begin{tabular}{llrrrrrrr}\\toprule\n"
      "Fraksi & $\\lambda$ & RMSE CO & RMSE C$_2$H$_4$ & $R^2_{CO}$ & $R^2_{E}$ & lag$_{CO}$ & lag$_E$ & val CO \\\\\n"
      " & & (ppm) & (ppm) & & & (s) & (s) & (ppm) \\\\\\midrule\n" + "\n".join(rows) +
      "\n\\bottomrule\\end{tabular}\n")
    tr = o.get("transductive_colloc_on_test_inputs", {})
    rows = []
    for k, v in tr.items():
        fr, lam = k.split("_")
        base = o[k]
        rows.append(f"{fr} & {lam} & {base['rmse_ppm'][0]:.1f} & {v['rmse_ppm'][0]:.1f}$\\pm${v['rmse_ppm_std'][0]:.1f} & "
                    f"{base['rmse_ppm'][1]:.2f} & {v['rmse_ppm'][1]:.2f}$\\pm${v['rmse_ppm_std'][1]:.2f} \\\\")
    if rows:
        w("t3_transductive.tex", "\\begin{tabular}{llrrrr}\\toprule\n"
          "Fraksi & $\\lambda$ & CO latih & CO +uji & C$_2$H$_4$ latih & C$_2$H$_4$ +uji \\\\\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")
    return o


def t_part4():
    o = json.load(open(RES / "part4_results.json"))
    labs = [k for k in o if not k.startswith("tau_")]
    st = o["tau_stability"]
    rows = []
    for i in range(16):
        rows.append(f"S{i + 1} & " + " & ".join(f"{o[l]['tau'][i]:.2f}" for l in labs) +
                    f" & {st['cv'][i]:.2f} & " + " & ".join(f"{o[l]['ratio_measured'][i]:.2f}/{o[l]['ratio_theory'][i]:.2f}"
                                                             for l in labs[:1]) + " \\\\")
    w("t4_tau.tex", "\\begin{tabular}{l" + "r" * (len(labs) + 2) + "}\\toprule\n"
      "Sensor & " + " & ".join(labs) + " & CV & rasio ukur/teori (" + labs[0] + ") \\\\\\midrule\n"
      + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")
    return o


def t_bonus():
    o = json.load(open(RES / "bonus_results.json"))
    rows = []
    gases = list(o["B2_B3"].keys())
    for b in range(3, 11):
        cells = []
        for g in gases:
            pb = o["B2_B3"][g]["per_batch"].get(str(b))
            cells.append("--" if pb is None else f"{pb['rmse_lnc_data_only']:.2f}/{pb['rmse_lnc_physics']:.2f}")
        rows.append(f"{b} & " + " & ".join(cells) + " \\\\")
    w("tb_drift.tex", "\\begin{tabular}{l" + "r" * len(gases) + "}\\toprule\n"
      "Batch & " + " & ".join(gases) + " \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")
    return o


if __name__ == "__main__":
    for fn in (t_part1, t_part2, t_part3, t_part4, t_bonus):
        try:
            fn()
            print("ok", fn.__name__)
        except FileNotFoundError as e:
            print("lewati", fn.__name__, e)
