"""
eas_pinn.py - Pelatihan Bagian 2-4 dan bonus.

    python eas_pinn.py --part 1      # prapemrosesan (eas_part1.py)
    python eas_pinn.py --part 2      # P1: identifikasi sistem
    python eas_pinn.py --part 3      # P2: masalah balik
    python eas_pinn.py --part 4      # P3: PINN waktu-kontinu
    python eas_pinn.py --part bonus  # drift UCI 270
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import eas_data as ed
import sps
from eas_physics import CONC_SCALE, MOXArray, chamber_response, ema_tau

SEED = 2026
ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
CH_OK = [i for i in range(16) if i != 1]
CH_NAMES = [f"ch{i + 1}" for i in CH_OK]
torch.set_num_threads(min(8, torch.get_num_threads()))

# Pilihan dataset (diatur dari CLI): campuran UCI 322 untuk Bagian 2-3 dan sampel UCI 308 untuk Bagian 4.
MIX = "CO"                     # "CO" -> ethylene_CO.txt, "CH4" -> ethylene_methane.txt
P4_DEFAULT = ("eth-1", "ace-1", "ace-0.1-eth-1")


def tag(name, suffix=None):
    """part2_metrics.json -> part2_metrics_CH4.json bila MIX bukan CO (hasil CO tetap utuh)."""
    suffix = ("" if MIX == "CO" else f"_{MIX}") if suffix is None else suffix
    if not suffix:
        return name
    stem, dot, ext = name.rpartition(".")
    return f"{stem}{suffix}.{ext}"


def gas_label(g):
    return [MIX, "C2H4"][g]


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)


def _style():
    plt.rcParams.update({"figure.dpi": 130, "font.size": 8, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False})


def r2_score(y, p, axis=0):
    y, p = np.asarray(y), np.asarray(p)
    return 1 - np.sum((y - p) ** 2, axis=axis) / np.sum((y - y.mean(axis=axis)) ** 2, axis=axis)


# ===========================================================================
# Data UCI 322 (1 Hz)
# ===========================================================================

def prepare_322(kind="CO"):
    c = ed.cache_322(kind)
    t = c["t"]
    G = np.clip(c["G"][:, CH_OK], 1.0, None)
    y = np.log(G)
    sx = CONC_SCALE[kind]
    return dict(t=t, y=torch.tensor(y, dtype=torch.float32),
                cinX=torch.tensor(c["cX"] / sx, dtype=torch.float32),
                cinE=torch.tensor(c["cE"] / CONC_SCALE["C2H4"], dtype=torch.float32),
                i_lo=int(np.searchsorted(t, ed.T_WARMUP)), i_tr=int(np.searchsorted(t, ed.T_TRAIN_END)),
                i_val=int(np.searchsorted(t, ed.T_WARMUP + 0.8 * (ed.T_TRAIN_END - ed.T_WARMUP))),
                kind=kind, scaleX=sx)


# ===========================================================================
# BAGIAN 2 - identifikasi sistem dengan simulasi terdiferensiasi
# ===========================================================================

def free_run(model, d, lo, hi, seg=1000):
    """Simulasi bebas diinisialisasi ulang dengan keadaan terukur setiap `seg` detik."""
    with torch.no_grad():
        cX, cE = model.chamber(d["cinX"], d["cinE"])
        out = []
        for s in range(lo, hi, seg):
            e = min(s + seg, hi)
            ys = model.simulate(d["y"][s:s + 1], cX[None, s:e], cE[None, s:e])[0]
            out.append(ys)
        return torch.cat(out).numpy()


def train_p1(d, W=200, symmetric=False, use_chamber=True, iters=1500, B=64, seed=SEED, lr=0.03, verbose=True):
    set_seed(seed)
    y, lo, hi = d["y"], d["i_lo"], d["i_tr"]
    # inisialisasi g0 dari baseline (kedua gas nol) di rentang latih
    zero = ((d["cinX"] == 0) & (d["cinE"] == 0)).numpy()
    zero[:lo] = False
    zero[hi:] = False
    g0 = torch.tensor(np.median(y.numpy()[zero], axis=0))
    model = MOXArray(len(CH_OK), g0_init=g0, symmetric=symmetric, use_chamber=use_chamber, td_init=5.0)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr * 0.05)
    rng = np.random.default_rng(seed)
    hist = []
    t0 = time.time()
    for it in range(iters):
        cX, cE = model.chamber(d["cinX"], d["cinE"])
        st = rng.integers(lo, hi - W, size=B)
        idx = torch.as_tensor(st[:, None] + np.arange(W))
        ysim = model.simulate(y[st], cX[idx], cE[idx])
        loss = F.mse_loss(ysim, y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        hist.append(loss.item())
        if verbose and (it % 300 == 0 or it == iters - 1):
            print(f"  it {it:5d} loss {loss.item():.5f} td {model.td.item():.2f} ({time.time() - t0:.0f} s)")
    return model, hist


def eval_p1(model, d):
    lo, hi = d["i_lo"], d["i_tr"]
    T = len(d["t"])
    ytr = free_run(model, d, lo, hi)
    yte = free_run(model, d, hi, T)
    Y = d["y"].numpy()
    return dict(r2_train=r2_score(Y[lo:hi], ytr).tolist(), r2_test=r2_score(Y[hi:T], yte).tolist(),
                pred_test=yte)


def part2(iters=1500):
    d = prepare_322(MIX)
    out = {"channels": CH_NAMES}
    runs = {}
    configs = {"main": dict(W=200), "symmetric": dict(W=200, symmetric=True),
               "no_chamber": dict(W=200, use_chamber=False), "W100": dict(W=100), "W400": dict(W=400)}
    for name, cfg in configs.items():
        print(f"[Bagian 2] konfigurasi {name} {cfg}")
        t0 = time.time()
        model, hist = train_p1(d, iters=iters, **cfg)
        ev = eval_p1(model, d)
        runs[name] = dict(model=model, ev=ev, hist=hist, time_s=time.time() - t0)
        print(f"   R2 uji median {np.median(ev['r2_test']):.3f}, waktu {time.time() - t0:.0f} s")
    m = runs["main"]
    P = m["model"].params_dict()
    out["mixture"] = MIX
    out.update(r2_train=m["ev"]["r2_train"], r2_test=m["ev"]["r2_test"], tau_up=P["tau_up"],
               tau_down=P["tau_down"], beta=P["beta"], g0=P["g0"], kX_per_600ppm=P["kX"],
               kE_per_20ppm=P["kE"], td_s=P["td"], train_time_s=m["time_s"], W=200, iters=iters)

    def summ(r):
        P_ = r["model"].params_dict()
        return dict(r2_train_mean=float(np.mean(r["ev"]["r2_train"])), r2_test_mean=float(np.mean(r["ev"]["r2_test"])),
                    r2_test_median=float(np.median(r["ev"]["r2_test"])), r2_test=r["ev"]["r2_test"],
                    r2_train=r["ev"]["r2_train"], final_loss=float(np.mean(r["hist"][-50:])), td_s=P_["td"],
                    tau_up_median=float(np.median(P_["tau_up"])), tau_down_median=float(np.median(P_["tau_down"])))
    out["ablation"] = {"asymmetric_main": summ(runs["main"]), "symmetric": summ(runs["symmetric"]),
                       "no_chamber": summ(runs["no_chamber"]),
                       "W": {"100": summ(runs["W100"]), "200": summ(runs["main"]), "400": summ(runs["W400"])}}
    # bandingkan dengan Bagian 1.5
    try:
        if MIX != "CO":
            raise RuntimeError("Bagian 1.5 dihitung pada berkas etilena-CO")
        p1 = json.load(open(RES / "part1_metrics.json"))["1.5"]["per_sensor"]
        out["tau_part1_up"] = [p1[c]["tau_up_median_s"] for c in CH_NAMES]
        out["tau_part1_down"] = [p1[c]["tau_down_median_s"] for c in CH_NAMES]
        out["delay_part1"] = [p1[c]["delay_median_s"] for c in CH_NAMES]
    except Exception as e:  # noqa
        print("part1_metrics tidak ada:", e)
    # diagnosa sensor R2 rendah: drift baseline (y saat gas nol) latih vs uji
    Y = d["y"].numpy()
    zero = ((d["cinX"] == 0) & (d["cinE"] == 0)).numpy()
    lo, hi = d["i_lo"], d["i_tr"]
    zl = zero.copy(); zl[:lo] = False; zl[hi:] = False
    zt = zero.copy(); zt[:hi] = False
    out["baseline_shift_test_minus_train"] = (np.median(Y[zt], 0) - np.median(Y[zl], 0)).tolist()
    out["response_span_train"] = (np.percentile(Y[lo:hi], 99, 0) - np.percentile(Y[lo:hi], 1, 0)).tolist()
    pred = m["ev"]["pred_test"]
    res = Y[hi:] - pred
    out["test_bias"] = res.mean(0).tolist()
    out["test_resid_std"] = res.std(0).tolist()
    torch.save(m["model"].state_dict(), RES / tag("part2_model.pt"))
    json.dump(out, open(RES / "part2_metrics.json", "w"), indent=2)
    # figur
    _style()
    fig, ax = plt.subplots(2, 1, figsize=(7, 4), sharex=True)
    t = d["t"]
    s0 = int(np.searchsorted(t, 30000))
    sl = slice(s0, s0 + 1000)
    r2t = np.array(m["ev"]["r2_test"])
    best, worst = int(np.argmax(r2t)), int(np.argmin(r2t))
    with torch.no_grad():
        cX, cE = m["model"].chamber(d["cinX"], d["cinE"])
        ys = m["model"].simulate(d["y"][s0:s0 + 1], cX[None, sl], cE[None, sl])[0].numpy()
    for a, j in zip(ax, [best, worst]):
        a.plot(t[sl], Y[sl, j], lw=1, label="terukur")
        a.plot(t[sl], ys[:, j], lw=1, ls="--", label="simulasi (free run)")
        a.set_ylabel("ln G")
        a.set_title(f"{CH_NAMES[j]}: R$^2_{{uji}}$ = {r2t[j]:.3f}")
        a.legend(fontsize=6)
    ax2 = ax[0].twinx()
    ax2.step(t[sl], d["cinX"].numpy()[sl] * CONC_SCALE[MIX], color="0.7", lw=0.6, where="post")
    ax2.set_ylabel(f"{MIX} set point (ppm)", color="0.5")
    ax2.grid(False)
    ax[1].set_xlabel("t (s)")
    fig.tight_layout()
    fig.savefig(FIG / tag("p2_sim_vs_measured.png"))
    plt.close(fig)
    fig, ax = plt.subplots(1, 1, figsize=(3.5, 2.3))
    for name, r in runs.items():
        h = np.convolve(r["hist"], np.ones(25) / 25, mode="valid")
        ax.semilogy(h, lw=0.8, label=name)
    ax.set_xlabel("iterasi")
    ax.set_ylabel("MSE (ln G)$^2$")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / tag("p2_loss.png"))
    plt.close(fig)
    print(f"Bagian 2 selesai -> results/{tag('part2_metrics.json')}")
    return out


def load_p1_model(d=None):
    sd = torch.load(RES / tag("part2_model.pt"))
    model = MOXArray(len(CH_OK))
    model.load_state_dict(sd)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ===========================================================================
# BAGIAN 3 - masalah balik: menaksir konsentrasi
# ===========================================================================

class Estimator(nn.Module):
    """c_hat = f_phi(jendela 2H+1 detik dari semua sensor) -> (cX, cE) >= 0 (ternormalisasi)."""

    def __init__(self, S, H, hidden=(256, 128), p_drop=0.1):
        super().__init__()
        L = []
        n_in = S * (2 * H + 1)
        for h in hidden:
            L += [nn.Linear(n_in, h), nn.GELU(), nn.Dropout(p_drop)]
            n_in = h
        L += [nn.Linear(n_in, 2)]
        self.net = nn.Sequential(*L)

    def forward(self, xw):
        return F.softplus(self.net(xw.flatten(1)))


def prepare_p3(H=40, sg_window=11):
    d = prepare_322(MIX)
    phys = load_p1_model()
    with torch.no_grad():
        cX, cE = phys.chamber(d["cinX"], d["cinE"])
    C = torch.stack([cX, cE], 1)  # konsentrasi chamber "sebenarnya" (ternormalisasi)
    Y = d["y"]
    lo, iv, hi = d["i_lo"], d["i_val"], d["i_tr"]
    T = Y.shape[0]
    mu, sd = Y[lo:iv].mean(0), Y[lo:iv].std(0)
    Yn = (Y - mu) / sd
    ydot = torch.tensor(sps.savgol(Y.numpy().astype(np.float64), sg_window, 2, deriv=1, axis=0), dtype=torch.float32)
    sig_r = ydot[lo:iv].std(0)  # normalisasi residual per sensor
    Xw = Yn.unfold(0, 2 * H + 1, 1)  # (T-2H, S, 2H+1); jendela berpusat di n -> indeks n-H
    return dict(d=d, phys=phys, C=C, Y=Y, ydot=ydot, sig_r=sig_r, Xw=Xw, H=H, lo=lo, iv=iv, hi=hi, T=T,
                tr_idx=np.arange(max(lo, H), iv), val_idx=np.arange(iv, hi), te_idx=np.arange(hi, T - H))


def label_blocks(P, frac, seed, block=200):
    """Label sebagai blok 200 s berurutan dari rentang latih (tanpa validasi)."""
    tr = P["tr_idx"]
    nb = len(tr) // block
    k = max(1, int(round(frac * nb)))
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(nb, size=k, replace=False))
    return np.concatenate([tr[b * block:(b + 1) * block] for b in chosen]), chosen


def physics_residual(P, idx, c_hat):
    r = P["phys"].residual(P["Y"][idx], P["ydot"][idx], c_hat[:, 0], c_hat[:, 1])
    r = r / P["sig_r"]
    if P.get("sensor_mask") is not None:  # residual hanya pada sensor terpilih
        r = r[:, P["sensor_mask"]]
    return r


def part3_extra(r2_train_min=0.9, fracs=(0.1, 0.03), lams=(1e-2, 1e-1, 1.0), seeds=(2026, 2027, 2028), steps=2000):
    """Varian diagnostik: residual hanya pada sensor yang dimodelkan baik oleh P1, dipilih dari
    R2 LATIH Bagian 2 (bukan uji), lalu baseline inversi fisika pada subset yang sama."""
    P = prepare_p3()
    p2 = json.load(open(RES / tag("part2_metrics.json")))
    mask = np.array(p2["r2_train"]) >= r2_train_min
    P["sensor_mask"] = torch.tensor(mask)
    res = {"sensors": [c for c, m in zip(CH_NAMES, mask) if m], "r2_train_min": r2_train_min}
    for frac in fracs:
        for lam in lams:
            per = []
            for s in seeds:
                net, _ = train_p2(P, frac, lam, s, steps=steps)
                per.append(dict(test=metrics_conc(P, predict(net, P, P["te_idx"]), P["te_idx"]),
                                val=metrics_conc(P, predict(net, P, P["val_idx"]), P["val_idx"])))
            k = f"{frac:g}_{lam:g}"
            res[k] = {"rmse_ppm": np.mean([p["test"]["rmse_ppm"] for p in per], 0).tolist(),
                      "rmse_ppm_std": np.std([p["test"]["rmse_ppm"] for p in per], 0).tolist(),
                      "r2": np.mean([p["test"]["r2"] for p in per], 0).tolist(),
                      "lag_s": np.mean([p["test"]["lag_s"] for p in per], 0).tolist(),
                      "val_rmse_ppm": np.mean([p["val"]["rmse_ppm"] for p in per], 0).tolist()}
            print(f"[Bagian 3 ekstra] {k}: {res[k]}")
    pp = physics_only_inversion(P, P["te_idx"])
    res["physics_only"] = metrics_conc(P, pp, P["te_idx"])
    print("[Bagian 3 ekstra] physics_only subset", res["physics_only"])
    out = json.load(open(RES / tag("part3_results.json")))
    out["residual_good_sensors_only"] = res
    json.dump(out, open(RES / "part3_results.json", "w"), indent=2)
    return res


def metrics_conc(P, c_hat, idx):
    """RMSE (ppm), R2 per gas dan tunda efektif dari puncak korelasi silang."""
    c_true = P["C"][idx].numpy()
    scale = np.array([CONC_SCALE[MIX], CONC_SCALE["C2H4"]])
    ch, ct = c_hat * scale, c_true * scale
    rmse = np.sqrt(np.mean((ch - ct) ** 2, 0))
    r2 = r2_score(ct, ch)
    lag = []
    for g in range(2):
        lags, r = sps.xcorr(ch[:, g], ct[:, g], maxlag=60)
        lag.append(int(lags[np.argmax(r)]))  # >0: estimasi tertinggal
    return dict(rmse_ppm=rmse.tolist(), r2=r2.tolist(), lag_s=lag)


def predict(net, P, idx, bs=4096):
    net.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            out.append(net(P["Xw"][idx[s:s + bs] - P["H"]]))
    net.train()
    return torch.cat(out).numpy()


def train_p2(P, frac, lam, seed, steps=2000, bl=256, bc=512, lr=1e-3, colloc="train", verbose=False):
    set_seed(seed)
    lab_idx, _ = label_blocks(P, frac, seed)
    col_idx = P["tr_idx"] if colloc == "train" else np.concatenate([P["tr_idx"], P["te_idx"]])
    net = Estimator(P["Y"].shape[1], P["H"])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.05)
    rng = np.random.default_rng(seed + 100)
    H = P["H"]
    l0 = None
    for it in range(steps):
        li = rng.choice(lab_idx, size=bl)
        c_hat = net(P["Xw"][li - H])
        L_data = F.mse_loss(c_hat, P["C"][li])
        loss = L_data
        if lam > 0:
            ci = rng.choice(col_idx, size=bc)
            r = physics_residual(P, ci, net(P["Xw"][ci - H]))
            L_phys = (r ** 2).mean()
            loss = L_data + lam * L_phys
        if it == 0:
            with torch.no_grad():
                ci = rng.choice(col_idx, size=bc)
                l0 = (float(L_data), float((physics_residual(P, ci, net(P["Xw"][ci - H])) ** 2).mean()))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return net, l0


def physics_only_inversion(P, idx, steps=1500, lr=0.05):
    """Baseline (a): min_c>=0 sum_i r_i^2 titik demi titik, tanpa jaringan."""
    z = torch.full((len(idx), 2), -2.0, requires_grad=True)
    opt = torch.optim.Adam([z], lr=lr)
    for it in range(steps):
        c = F.softplus(z)
        loss = (physics_residual(P, idx, c) ** 2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return F.softplus(z).detach().numpy()


def part3(fracs=(1.0, 0.1, 0.03), lams=(0.0, 1e-3, 1e-2, 1e-1, 1.0), seeds=(2026, 2027, 2028), steps=2000,
          transductive=True):
    P = prepare_p3()
    results = {}
    raw = {}
    preds = {}
    t_all = time.time()
    for frac in fracs:
        for lam in lams:
            key = f"{frac:g}_{lam:g}"
            per = []
            for s in seeds:
                t0 = time.time()
                net, l0 = train_p2(P, frac, lam, s, steps=steps)
                pte = predict(net, P, P["te_idx"])
                pva = predict(net, P, P["val_idx"])
                mt = metrics_conc(P, pte, P["te_idx"])
                mv = metrics_conc(P, pva, P["val_idx"])
                per.append(dict(test=mt, val=mv, L0=l0, time_s=time.time() - t0))
                if s == seeds[0]:
                    preds[key] = pte
            raw[key] = per
            agg = lambda f, k: np.array([p[f][k] for p in per])  # noqa
            results[key] = {
                "rmse_ppm": agg("test", "rmse_ppm").mean(0).tolist(), "rmse_ppm_std": agg("test", "rmse_ppm").std(0).tolist(),
                "r2": agg("test", "r2").mean(0).tolist(), "r2_std": agg("test", "r2").std(0).tolist(),
                "lag_s": agg("test", "lag_s").mean(0).tolist(), "lag_s_std": agg("test", "lag_s").std(0).tolist(),
                "val_rmse_ppm": agg("val", "rmse_ppm").mean(0).tolist(),
                "seeds": list(seeds), "frac": frac, "lambda": lam,
                "L0_data_phys": [p["L0"] for p in per], "time_s_per_run": float(np.mean([p["time_s"] for p in per])),
            }
            r = results[key]
            print(f"[Bagian 3] frac={frac:<5g} lam={lam:<6g} RMSE {MIX} {r['rmse_ppm'][0]:6.1f}+-{r['rmse_ppm_std'][0]:4.1f} "
                  f"C2H4 {r['rmse_ppm'][1]:5.2f}+-{r['rmse_ppm_std'][1]:4.2f}  R2 {np.round(r['r2'], 3)} "
                  f"lag {np.round(r['lag_s'], 1)}  val {np.round(r['val_rmse_ppm'], 2)} ({r['time_s_per_run']:.0f} s/run)")
    # baseline (a): inversi fisika
    t0 = time.time()
    pphys = physics_only_inversion(P, P["te_idx"])
    results["physics_only"] = metrics_conc(P, pphys, P["te_idx"])
    results["physics_only"]["time_s"] = time.time() - t0
    pphys_val = physics_only_inversion(P, P["val_idx"])
    results["physics_only"]["val"] = metrics_conc(P, pphys_val, P["val_idx"])
    print("[Bagian 3] physics_only", results["physics_only"])
    # pemilihan lambda dengan validasi (bukan uji)
    sel = {}
    for frac in fracs:
        cands = [(np.mean(np.array(results[f"{frac:g}_{l:g}"]["val_rmse_ppm"]) /
                          np.array([CONC_SCALE[MIX], CONC_SCALE["C2H4"]])), l) for l in lams]
        best = min(cands)[1]
        sel[f"{frac:g}"] = {"lambda_star_by_val": best, "test_at_lambda_star": results[f"{frac:g}_{best:g}"]["rmse_ppm"]}
    results["lambda_selection"] = sel
    # varian transduktif: residual juga dievaluasi pada masukan uji (tanpa label)
    if transductive:
        tr = {}
        for frac in (0.03,):
            for lam in (1e-2, 1e-1, 1.0):
                per = []
                for s in seeds:
                    net, _ = train_p2(P, frac, lam, s, steps=steps, colloc="train+test")
                    per.append(metrics_conc(P, predict(net, P, P["te_idx"]), P["te_idx"]))
                tr[f"{frac:g}_{lam:g}"] = {"rmse_ppm": np.mean([p["rmse_ppm"] for p in per], 0).tolist(),
                                           "rmse_ppm_std": np.std([p["rmse_ppm"] for p in per], 0).tolist(),
                                           "r2": np.mean([p["r2"] for p in per], 0).tolist(),
                                           "lag_s": np.mean([p["lag_s"] for p in per], 0).tolist()}
                print(f"[Bagian 3] transduktif {frac} {lam}: {tr[f'{frac:g}_{lam:g}']}")
        results["transductive_colloc_on_test_inputs"] = tr
    results["setup"] = {
        "H_s": P["H"], "window_s": 2 * P["H"] + 1, "label_block_s": 200, "steps": steps,
        "target": "konsentrasi chamber c_ch = chamber_response(set point) dengan td Bagian 2",
        "residual_normalization": f"r_i / std(ydot_i) pada rentang latih; L_data pada konsentrasi / skala gas ({MIX}/{CONC_SCALE[MIX]:g}, C2H4/20)",
        "colloc_main": "seluruh titik rentang latih [1200, 19440) s (berlabel maupun tidak); TIDAK memakai masukan uji",
        "train_range_s": [1200, 19440], "val_range_s": [19440, 24000], "test_range_s": [24000, int(P["d"]["t"][-1])],
        "mixture": MIX,
        "total_time_s": time.time() - t_all,
    }
    json.dump(results, open(RES / "part3_results.json", "w"), indent=2)
    json.dump(raw, open(RES / "part3_raw_per_seed.json", "w"), indent=2)
    # figur heatmap
    _style()
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.4))
    for g, (a, nm) in enumerate(zip(ax, [f"{MIX} (ppm)", "C$_2$H$_4$ (ppm)"])):
        M = np.array([[results[f"{f:g}_{l:g}"]["rmse_ppm"][g] for l in lams] for f in fracs])
        im = a.imshow(M, cmap="viridis_r", aspect="auto")
        for i in range(len(fracs)):
            for j in range(len(lams)):
                a.text(j, i, f"{M[i, j]:.1f}" if g == 0 else f"{M[i, j]:.2f}", ha="center", va="center",
                       fontsize=6, color="w" if M[i, j] > M.mean() else "k")
        a.set_xticks(range(len(lams)), [f"{l:g}" for l in lams])
        a.set_yticks(range(len(fracs)), [f"{f:g}" for f in fracs])
        a.set_xlabel("$\\lambda$")
        a.set_ylabel("fraksi label")
        a.set_title(f"RMSE uji {nm}, rerata 3 seed")
        a.grid(False)
        fig.colorbar(im, ax=a, fraction=0.04)
    fig.tight_layout()
    fig.savefig(FIG / tag("p3_rmse_heatmap.png"))
    plt.close(fig)
    # figur 1200 s
    te = P["te_idx"]
    t = P["d"]["t"]
    s0 = int(np.searchsorted(t[te], 30000))
    sl = slice(s0, s0 + 1200)
    lam_b = sel["0.03"]["lambda_star_by_val"]
    fig, ax = plt.subplots(2, 1, figsize=(7, 3.8), sharex=True)
    scale = [CONC_SCALE[MIX], CONC_SCALE["C2H4"]]
    for g, a in enumerate(ax):
        a.plot(t[te][sl], P["C"][te][sl, g] * scale[g], "k", lw=1.2, label="sebenarnya (chamber)")
        a.plot(t[te][sl], P["d"]["cinX" if g == 0 else "cinE"].numpy()[te][sl] * scale[g], color="0.75", lw=0.6, label="set point")
        a.plot(t[te][sl], preds["0.03_0"][sl, g] * scale[g], lw=0.8, label="data saja, 3% label")
        a.plot(t[te][sl], preds[f"0.03_{lam_b:g}"][sl, g] * scale[g], lw=0.8, label=f"PINN $\\lambda$={lam_b:g}, 3% label")
        a.plot(t[te][sl], preds["1_0"][sl, g] * scale[g], lw=0.8, ls="--", label="data saja, 100% label")
        a.plot(t[te][sl], pphys[sl, g] * scale[g], lw=0.6, alpha=0.7, label="inversi fisika")
        a.set_ylabel([f"{MIX} (ppm)", "C$_2$H$_4$ (ppm)"][g])
    ax[0].legend(fontsize=5.5, ncol=3)
    ax[1].set_xlabel("t (s)")
    fig.tight_layout()
    fig.savefig(FIG / tag("p3_estimate_vs_true.png"))
    plt.close(fig)
    print(f"Bagian 3 selesai -> results/{tag('part3_results.json')}")
    return results


# ===========================================================================
# BAGIAN 4 - PINN waktu-kontinu (UCI 308)
# ===========================================================================

class FourierNet(nn.Module):
    """t (detik) -> [y_1..y_S, u]. Embedding Fourier: harmonik fb (tetap) + frekuensi acak."""

    def __init__(self, S, fb, n_harm=6, n_rand=48, sigma_hz=0.15, width=128, depth=3, T=300.0, seed=SEED):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        fr = torch.cat([fb * torch.arange(1, n_harm + 1, dtype=torch.float32),
                        torch.randn(n_rand, generator=g).abs() * sigma_hz])
        self.register_buffer("freqs", fr)
        self.T = T
        n_in = 2 * len(fr) + 1
        L = []
        for _ in range(depth):
            L += [nn.Linear(n_in, width), nn.Tanh()]
            n_in = width
        self.body = nn.Sequential(*L)
        self.head = nn.Linear(width, S + 1)

    def forward(self, t):
        ph = 2 * math.pi * t * self.freqs  # (N, F)
        z = torch.cat([torch.sin(ph), torch.cos(ph), t / self.T * 2 - 1], dim=1)
        o = self.head(self.body(z))
        return o[:, :-1], F.softplus(o[:, -1])


class LatentPINN(nn.Module):
    """Persamaan (4): tau_i dy_i/dt = K_i u(t) - y_i, u >= 0, max u = 1, tau_i >= tau_min."""

    def __init__(self, S, fb, tau_min=0.5, tau_init=5.0, T=300.0, seed=SEED):
        super().__init__()
        self.net = FourierNet(S, fb, T=T, seed=seed)
        self.tau_min = tau_min
        self.th_tau = nn.Parameter(torch.full((S,), math.log(max(tau_init, tau_min + 2.0) - tau_min)))
        self.kappa = nn.Parameter(torch.zeros(S))
        self.register_buffer("t_grid", torch.linspace(0, T, 1501)[:, None])

    @property
    def tau(self):
        return self.tau_min + self.th_tau.exp()

    @property
    def K(self):
        return F.softplus(self.kappa) + 1e-3

    def u_scale(self):
        _, u = self.net(self.t_grid)
        return u.max()

    def forward(self, t):
        y, u = self.net(t)
        return y, u / self.u_scale()

    def residual(self, t):
        """Residual dihitung dengan torch.autograd.grad pada titik kolokasi t."""
        t = t.clone().requires_grad_(True)
        y, u = self.forward(t)
        S = y.shape[1]
        eye = torch.eye(S).unsqueeze(1).expand(S, y.shape[0], S)
        dy = torch.autograd.grad(y, t, grad_outputs=eye, create_graph=True, is_grads_batched=True)[0]  # (S, N, 1)
        dy = dy[..., 0].T  # (N, S)  dy_i/dt
        return self.tau * dy - (self.K * u[:, None] - y), y, u


def prep_308_sample(idx, fs_out=5.0):
    d = ed.load_308()
    x = d["X"][idx].T  # (7500, 16) pada 25 Hz
    fs = d["fs"]
    q = int(fs / fs_out)
    N, beta = sps.kaiser_design(80, 1.0, fs)  # lolos <= 1.5 Hz, henti >= 2.5 Hz (Nyquist baru)
    h = sps.fir_lowpass(N, 2.0, fs, ("kaiser", beta))
    xd = sps.decimate_fir(x, q, h, axis=0)
    t = np.arange(len(xd)) / fs_out
    scale = np.abs(xd).max(0)
    return dict(t=t, y=xd / scale, scale=scale, lab=str(d["meta"].iloc[idx]["lab"]), fs=fs_out,
                h_taps=N, raw=x)


def estimate_fb(y, t, fs, lo=40, hi=170):
    m = (t >= lo) & (t < hi)
    seg = y[m] - y[m].mean(0)
    seg = np.stack([s - np.polyval(np.polyfit(t[m], s, 1), t[m]) for s in seg.T], 1)
    w = sps.hann(len(seg), sym=False)
    nfft = 2 ** 15
    S = np.abs(sps.rfft(seg * w[:, None], n=nfft, axis=0))
    S = (S / S.max(0)).mean(1)
    f = sps.rfftfreq(nfft, fs)
    b = (f > 0.04) & (f < 0.12)
    return float(f[b][np.argmax(S[b])])


def dtft_at(x, f0, fs, w=None):
    n = np.arange(len(x))
    if w is None:
        w = sps.hann(len(x), sym=False)
    return np.sum((x * w[:, None] if x.ndim > 1 else x * w) * np.exp(-2j * np.pi * f0 * n / fs)[:, None]
                  if x.ndim > 1 else x * w * np.exp(-2j * np.pi * f0 * n / fs), axis=0)


def train_p3(sample, tau_min=0.5, iters=4000, lam=1.0, n_col=1024, seed=SEED, lr=2e-3, verbose=True):
    set_seed(seed)
    t = torch.tensor(sample["t"], dtype=torch.float32)[:, None]
    Y = torch.tensor(sample["y"], dtype=torch.float32)
    T = float(sample["t"][-1])
    fb = estimate_fb(sample["y"], sample["t"], sample["fs"])
    model = LatentPINN(Y.shape[1], fb, tau_min=tau_min, T=T, seed=seed)
    opt = torch.optim.Adam([{"params": model.net.parameters(), "lr": lr},
                            {"params": [model.th_tau, model.kappa], "lr": 10 * lr}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr * 0.05)
    hist = []
    t0 = time.time()
    for it in range(iters):
        yhat, _ = model(t)
        L_data = F.mse_loss(yhat, Y)
        tc = torch.rand(n_col, 1) * T  # titik kolokasi acak baru tiap iterasi
        r, _, _ = model.residual(tc)
        L_phys = (r ** 2).mean()
        w = min(1.0, it / (0.2 * iters))  # pemanasan bobot fisika
        loss = L_data + lam * w * L_phys
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        hist.append((L_data.item(), L_phys.item()))
        if verbose and (it % 1000 == 0 or it == iters - 1):
            print(f"   it {it:5d} Ldata {L_data.item():.2e} Lphys {L_phys.item():.2e} ({time.time() - t0:.0f} s)")
    return model, fb, hist, time.time() - t0


def freq_validation(model, sample, fb, lo=40, hi=170):
    """Rasio |Y_i(fb)| / (K_i |U(fb)|) dari komponen lolos-tinggi pada jendela paparan."""
    fs = sample["fs"]
    t = torch.tensor(sample["t"], dtype=torch.float32)[:, None]
    with torch.no_grad():
        _, u = model(t)
    u = u.numpy()
    sos = sps.butter_sos(3, 0.07, fs, "high")
    yh = sps.sosfiltfilt(sos, sample["y"], padlen=300)
    uh = sps.sosfiltfilt(sos, u, padlen=300)
    m = (sample["t"] >= lo) & (sample["t"] < hi)
    n = np.arange(m.sum())
    w = sps.hann(m.sum(), sym=False)
    E = np.exp(-2j * np.pi * fb * n / fs) * w
    Yf = (yh[m] * E[:, None]).sum(0)
    Uf = (uh[m] * E).sum()
    K = model.K.detach().numpy()
    tau = model.tau.detach().numpy()
    ratio = np.abs(Yf) / (K * np.abs(Uf))
    theory = 1 / np.sqrt(1 + (2 * np.pi * fb * tau) ** 2)
    phase_meas = np.angle(Yf / Uf)
    phase_th = -np.arctan(2 * np.pi * fb * tau)
    return dict(ratio_measured=ratio.tolist(), ratio_theory=theory.tolist(),
                phase_measured_rad=phase_meas.tolist(), phase_theory_rad=phase_th.tolist(), u=u)


def part4(labels=P4_DEFAULT, iters=4000, tau_min=0.5, tau_min_sweep=(0.1, 2.0, 5.0)):
    labels = tuple(labels)
    d = ed.load_308()
    labs = d["meta"]["lab"].to_numpy()
    bad = [l for l in labels if l not in set(labs)]
    if bad:
        raise SystemExit(f"Sampel tidak dikenal: {bad}. Pilihan: {sorted(set(labs))}")
    # pilihan sampel non-baku disimpan terpisah agar hasil laporan tidak tertimpa
    sfx = "" if labels == P4_DEFAULT else "_" + "+".join(labels)
    out = {}
    models = {}
    for lab in labels:
        idx = int(np.flatnonzero(labs == lab)[0])
        smp = prep_308_sample(idx)
        print(f"[Bagian 4] sampel {lab} (indeks {idx})")
        model, fb, hist, dt = train_p3(smp, tau_min=tau_min, iters=iters)
        fv = freq_validation(model, smp, fb)
        t = torch.tensor(smp["t"], dtype=torch.float32)[:, None]
        with torch.no_grad():
            yhat, u = model(t)
        r2 = r2_score(smp["y"], yhat.numpy())
        out[lab] = {"tau": model.tau.tolist(), "K": model.K.tolist(), "fb": fb,
                    "ratio_measured": fv["ratio_measured"], "ratio_theory": fv["ratio_theory"],
                    "phase_measured_rad": fv["phase_measured_rad"], "phase_theory_rad": fv["phase_theory_rad"],
                    "r2_fit": r2.tolist(), "final_L_data": hist[-1][0], "final_L_phys": hist[-1][1],
                    "train_time_s": dt, "sample_index": idx, "fs_hz": 5.0, "aa_fir_taps": smp["h_taps"],
                    "tau_min": tau_min}
        models[lab] = (model, smp, fv, hist)
        print(f"   tau median {np.median(out[lab]['tau']):.2f} s, R2 median {np.median(r2):.3f}, fb {fb:.4f}")
    # stabilitas tau antar-sampel
    taus = np.array([out[l]["tau"] for l in labels])
    if len(labels) < 2:
        taus = np.vstack([taus, taus])  # satu sampel: CV tidak terdefinisi -> 0
    out["tau_stability"] = {"mean": taus.mean(0).tolist(), "std": taus.std(0, ddof=1).tolist(),
                            "cv": (taus.std(0, ddof=1) / taus.mean(0)).tolist(),
                            "cv_median": float(np.median(taus.std(0, ddof=1) / taus.mean(0)))}
    # pengaruh tau_min (sampel pertama, iterasi lebih sedikit)
    sweep = {}
    idx0 = int(np.flatnonzero(labs == labels[0])[0])
    smp0 = prep_308_sample(idx0)
    for tm in tau_min_sweep:
        print(f"[Bagian 4] sapuan tau_min={tm}")
        mdl, fb, hist, _ = train_p3(smp0, tau_min=tm, iters=iters // 2, verbose=False)
        tt = mdl.tau.detach().numpy()
        sweep[f"{tm:g}"] = {"tau": tt.tolist(), "n_at_bound": int(np.sum(tt < tm + 0.05)),
                            "tau_min_sensor": float(tt.min()), "final_L_data": hist[-1][0], "final_L_phys": hist[-1][1]}
    out["tau_min_sweep_" + labels[0]] = sweep
    json.dump(out, open(RES / tag("part4_results.json", sfx), "w"), indent=2)
    # figur u(t) dan kecocokan
    _style()
    fig, ax = plt.subplots(2, len(labels), figsize=(2.4 * len(labels) + 0.2, 4), squeeze=False)
    for k, lab in enumerate(labels):
        model, smp, fv, _ = models[lab]
        t = torch.tensor(smp["t"], dtype=torch.float32)[:, None]
        with torch.no_grad():
            yhat, u = model(t)
        a = ax[0, k]
        a.plot(smp["t"], u.numpy(), "k", lw=0.8)
        a.set_title(f"u(t) - {lab}")
        a.set_xlabel("t (s)")
        a = ax[1, k]
        tau = model.tau.detach().numpy()
        for j, c in zip([int(np.argmin(tau)), int(np.argsort(tau)[len(tau) // 2]), int(np.argmax(tau))], ["C0", "C1", "C2"]):
            a.plot(smp["t"], smp["y"][:, j], ".", ms=1, color=c)
            a.plot(smp["t"], yhat[:, j].numpy(), color=c, lw=0.8, label=f"S{j + 1} tau={tau[j]:.1f} s")
        a.legend(fontsize=5.5)
        a.set_xlabel("t (s)")
        a.set_ylabel("y ternormalisasi")
    fig.tight_layout()
    fig.savefig(FIG / tag("p4_u_and_fit.png", sfx))
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
    for k, lab in enumerate(labels):
        o = out[lab]
        ax[0].loglog(o["tau"], o["ratio_measured"], "o", ms=3, label=lab)
        ax[1].plot(o["tau"], np.unwrap(o["phase_measured_rad"]), "o", ms=3, label=lab)
    tt = np.logspace(-0.5, 2, 100)
    fb = out[labels[0]]["fb"]
    ax[0].loglog(tt, 1 / np.sqrt(1 + (2 * np.pi * fb * tt) ** 2), "k", lw=1, label="1/sqrt(1+(2 pi fb tau)^2)")
    ax[0].set_xlabel("tau_i (s)")
    ax[0].set_ylabel("|Y(fb)|/(K|U(fb)|)")
    ax[0].legend(fontsize=6)
    ax[1].plot(tt, -np.arctan(2 * np.pi * fb * tt), "k", lw=1, label="-atan(2 pi fb tau)")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("tau_i (s)")
    ax[1].set_ylabel("fasa (rad)")
    ax[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / tag("p4_freq_validation.png", sfx))
    plt.close(fig)
    print(f"Bagian 4 selesai -> results/{tag('part4_results.json', sfx)}")
    return out


# ===========================================================================
# BONUS - drift UCI 270
# ===========================================================================

def bonus(Ts=0.01):
    d = ed.load_270()
    X, gas, conc, batch = d["X"], d["gas"], d["conc"], d["batch"]
    out = {"B1": {}}
    # B.1 tau(alpha) dan fitur EMA yang paling dekat dengan nilai tunak
    alphas = [0.001, 0.01, 0.1]
    out["B1"]["tau_s"] = {f"{a:g}": ema_tau(a, Ts) for a in alphas}
    out["B1"]["Ts_assumed_s"] = Ts
    dR = X[:, 0::8]
    corr = {}
    for k, a in enumerate(alphas):
        ema_up = X[:, 2 + k::8]
        cs = []
        for s in range(16):
            m = (dR[:, s] > 0) & (ema_up[:, s] > 0)
            cs.append(np.corrcoef(np.log(dR[m, s]), np.log(ema_up[m, s]))[0, 1])
        corr[f"{a:g}"] = {"median_corr_logdR_logEMA": float(np.median(cs)),
                          "median_ratio_EMA_over_dR": float(np.nanmedian(ema_up / np.where(dR <= 0, np.nan, dR)))}
    out["B1"]["ema_rise_vs_dR"] = corr
    # B.2 regresi ln c per gas dengan decoder fisika
    res = {}
    for g in range(1, 7):
        name = ed.GAS_270[g]
        mg = gas == g
        valid = np.all(dR[mg] > 0, axis=1)  # buang sampel pencilan dengan dR <= 0
        Xg, cg, bg = dR[mg][valid], conc[mg][valid], batch[mg][valid]
        okS = list(range(16))
        n_drop = int((~valid).sum())
        L = np.log(Xg[:, okS])
        lc = np.log(cg)
        lab = np.isin(bg, [1, 2])
        if lab.sum() < 10 or len(np.unique(bg)) < 3:
            continue
        # data saja: ridge ln c ~ ln dR (batch 1-2)
        A = np.c_[np.ones(lab.sum()), L[lab]]
        w = np.linalg.solve(A.T @ A + 1e-2 * np.eye(A.shape[1]), A.T @ lc[lab])
        pred_data = np.c_[np.ones(len(L)), L] @ w
        # PINN-ish: decoder ln dR_s = a_s + delta_s(b) + beta_s ln c
        torch.manual_seed(SEED)
        Lt = torch.tensor(L, dtype=torch.float32)
        lct = torch.tensor(lc, dtype=torch.float32)
        bt = torch.tensor(bg - 1)
        S = len(okS)
        a_s = nn.Parameter(Lt[lab].mean(0).clone())
        beta_s = nn.Parameter(torch.full((S,), 0.5))
        delta = nn.Parameter(torch.zeros(10, S))  # batch 1 = acuan (dipaksa nol)
        unl = ~lab
        z = nn.Parameter(torch.tensor(pred_data[unl], dtype=torch.float32))  # ln c laten utk tak berlabel
        opt = torch.optim.Adam([a_s, beta_s, delta, z], lr=0.02)
        mu_s = 1.0
        for it in range(3000):
            dl = torch.cat([torch.zeros(1, S), delta[1:]])
            lc_all = torch.empty_like(lct)
            lc_all[torch.tensor(lab)] = lct[torch.tensor(lab)]
            lc_all[torch.tensor(unl)] = z
            pred = a_s + dl[bt] + beta_s * lc_all[:, None]
            L_dec = ((pred - Lt) ** 2).mean()
            L_smooth = ((dl[1:] - dl[:-1]) ** 2).mean()
            loss = L_dec + mu_s * L_smooth
            opt.zero_grad()
            loss.backward()
            opt.step()
        pred_phys = lct.clone().numpy()
        pred_phys[unl] = z.detach().numpy()
        # batch yang tidak berlabel dievaluasi; batch 1-2 dilaporkan sebagai latih
        per_b = {}
        for b in range(1, 11):
            mb = bg == b
            if mb.sum() == 0:
                continue
            per_b[b] = {"n": int(mb.sum()),
                        "rmse_lnc_data_only": float(np.sqrt(np.mean((pred_data[mb] - lc[mb]) ** 2))),
                        "rmse_lnc_physics": float(np.sqrt(np.mean((pred_phys[mb] - lc[mb]) ** 2))) if b > 2 else None,
                        "rel_rmse_data_only": float(np.sqrt(np.mean((np.exp(pred_data[mb] - lc[mb]) - 1) ** 2))),
                        "rel_rmse_physics": float(np.sqrt(np.mean((np.exp(pred_phys[mb] - lc[mb]) - 1) ** 2))) if b > 2 else None,
                        "mean_bias_lnc_physics": float(np.mean(pred_phys[mb] - lc[mb])) if b > 2 else None,
                        "conc_levels": sorted(set(np.round(cg[mb], 1).tolist()))[:12]}
        res[name] = {"sensors_used": [s + 1 for s in okS], "n_dropped_nonpositive": n_drop, "per_batch": per_b,
                     "beta_s": beta_s.detach().tolist(),
                     "delta_mean_per_batch": torch.cat([torch.zeros(1, S), delta[1:]]).mean(1).detach().tolist()}
        print(f"[Bonus] {name}: " + ", ".join(
            f"b{b}: {v['rmse_lnc_data_only']:.2f}/{(v['rmse_lnc_physics'] or 0):.2f}" for b, v in per_b.items()))
    out["B2_B3"] = res
    out["note"] = ("rmse_lnc = RMSE pada ln c (~ galat relatif); batch 1-2 = latih (berlabel). "
                   "Model fisika: konsentrasi laten per sampel + offset drift delta_s(b) yang dihaluskan antar-batch.")
    json.dump(out, open(RES / "bonus_results.json", "w"), indent=2, default=str)
    _style()
    fig, ax = plt.subplots(1, 1, figsize=(3.6, 2.5))
    for name, r in res.items():
        bs = [b for b in r["per_batch"] if b > 2]
        ax.plot(bs, [r["per_batch"][b]["rmse_lnc_physics"] / r["per_batch"][b]["rmse_lnc_data_only"] for b in bs],
                "o-", ms=3, lw=0.8, label=name)
    ax.axhline(1, color="k", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("batch")
    ax.set_ylabel("RMSE fisika / RMSE data-saja")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "bonus_ratio.png")
    plt.close(fig)
    print("Bonus selesai -> results/bonus_results.json")
    return out


# ===========================================================================
# main
# ===========================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--mix", default="CO", choices=["CO", "CH4"],
                    help="UCI 322 untuk Bagian 2-3: CO = ethylene_CO.txt, CH4 = ethylene_methane.txt")
    ap.add_argument("--samples", default=None,
                    help="UCI 308 untuk Bagian 4, dipisah koma (mis. eth-1,ace-1). Baku: eth-1,ace-1,ace-0.1-eth-1")
    ap.add_argument("--no-sweep", action="store_true", help="Bagian 4 tanpa sapuan tau_min (lebih cepat)")
    a = ap.parse_args()
    global MIX
    MIX = a.mix
    if a.part == "1":
        import eas_part1
        eas_part1.part1()
    elif a.part == "2":
        part2()
    elif a.part == "3":
        part3()
        part3_extra()
    elif a.part == "4":
        labels = tuple(x.strip() for x in a.samples.split(",") if x.strip()) if a.samples else P4_DEFAULT
        part4(labels, tau_min_sweep=() if a.no_sweep else (0.1, 2.0, 5.0))
    elif a.part == "bonus":
        bonus()
    else:
        raise SystemExit("part harus 1,2,3,4,bonus")


if __name__ == "__main__":
    main()
