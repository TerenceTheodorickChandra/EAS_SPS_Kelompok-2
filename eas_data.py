"""
eas_data.py - Pembaca tiga dataset UCI dan pembangun cache.

Lokasi data: variabel lingkungan EAS_DATA (berisi uci308/, uci270/, uci322/).
Bila tidak diset, dipakai folder induk proyek dengan nama folder bawaan UCI.

    python eas_data.py      # mencetak ukuran ketiga dataset
"""
from __future__ import annotations

import gzip
import os
import time
from pathlib import Path

import numpy as np

import sps

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
CACHE.mkdir(exist_ok=True)

_DEFAULT_NAMES = {
    "uci322": "gas+sensor+array+under+dynamic+gas+mixtures",
    "uci308": "gas+sensor+array+under+flow+modulation",
    "uci270": "gas+sensor+array+drift+dataset+at+different+concentrations",
}

FS_RAW = 100.0
T_WARMUP = 1200.0
T_TRAIN_END = 24000.0
CHAMBER_V_ML = 60.0
CHAMBER_Q_MLMIN = 300.0
TAU_C = CHAMBER_V_ML / (CHAMBER_Q_MLMIN / 60.0)  # 12 s

FILES_322 = {"CO": "ethylene_CO.txt", "CH4": "ethylene_methane.txt"}


def data_dir(name: str) -> Path:
    base = os.environ.get("EAS_DATA")
    if base:
        p = Path(base) / name
        if p.exists():
            return p
    p = ROOT.parent / _DEFAULT_NAMES[name]
    if p.exists():
        return p
    raise FileNotFoundError(f"Data {name} tidak ditemukan (set EAS_DATA)")


# ---------------------------------------------------------------------------
# UCI 322
# ---------------------------------------------------------------------------

def load_322_raw(kind: str = "CO"):
    """Baca berkas teks UCI 322 (cache .npy). Kolom: t, cX, cE, S1..S16."""
    npy = CACHE / f"uci322_{kind}_raw.npy"
    if npy.exists():
        return np.load(npy, mmap_mode="r")
    import pandas as pd
    path = data_dir("uci322") / FILES_322[kind]
    t0 = time.time()
    df = pd.read_csv(path, sep=r"\s+", skiprows=1, header=None, dtype=np.float64, engine="c")
    arr = df.to_numpy()
    np.save(npy, arr)
    print(f"[322] {path.name}: {arr.shape} dibaca dalam {time.time() - t0:.1f} s")
    return arr


def timestamp_stats(t, fs=FS_RAW):
    """Hitung cap waktu duplikat (selisih 0) dan sampel terlewat (selisih > 1.5/fs)."""
    d = np.diff(t)
    k = np.round(d * fs).astype(np.int64)
    dup = int(np.sum(k == 0))
    skipped_intervals = int(np.sum(k >= 2))
    skipped_samples = int(np.sum(np.clip(k - 1, 0, None)))
    neg = int(np.sum(k < 0))
    hist = {int(v): int(c) for v, c in zip(*np.unique(k, return_counts=True))}
    return dict(n_rows=int(len(t)), dup_stamps=dup, skipped_intervals=skipped_intervals,
                skipped_samples=skipped_samples, negative_steps=neg, step_hist=hist,
                t_start=float(t[0]), t_end=float(t[-1]))


def uniform_grid(t, X, fs=FS_RAW):
    """Interpolasi linear ke grid seragam fs. Nilai dengan cap waktu sama dirata-rata
    lebih dulu agar absis naik tegas."""
    t = np.asarray(t, float)
    X = np.asarray(X, float)
    tu, inv, cnt = np.unique(t, return_inverse=True, return_counts=True)
    Xu = np.zeros((len(tu), X.shape[1]))
    np.add.at(Xu, inv, X)
    Xu /= cnt[:, None]
    tg = np.arange(0.0, tu[-1] + 1e-9, 1.0 / fs)
    Xg = np.empty((len(tg), X.shape[1]), dtype=np.float64)
    for j in range(X.shape[1]):
        Xg[:, j] = np.interp(tg, tu, Xu[:, j])
    return tg, Xg


def grid_322(kind="CO"):
    """Rekaman UCI 322 di grid 100 Hz (cache .npy)."""
    f = CACHE / f"uci322_{kind}_grid100.npz"
    if f.exists():
        z = np.load(f)
        return z["t"], z["X"]
    raw = np.asarray(load_322_raw(kind))
    tg, Xg = uniform_grid(raw[:, 0], raw[:, 1:])
    np.savez(f, t=tg, X=Xg.astype(np.float32))
    return tg, Xg.astype(np.float32)


def aa_filters():
    """FIR anti-aliasing dua tahap (Kaiser, 80 dB).
    Tahap 1 (fs=100 -> 10): lolos <= 3 Hz, henti >= 5 Hz (Nyquist baru).
    Tahap 2 (fs=10  -> 1) : lolos <= 0.3 Hz, henti >= 0.5 Hz."""
    N1, b1 = sps.kaiser_design(80, 2.0, 100.0)
    h1 = sps.fir_lowpass(N1, 4.0, 100.0, ("kaiser", b1))
    N2, b2 = sps.kaiser_design(80, 0.2, 10.0)
    h2 = sps.fir_lowpass(N2, 0.4, 10.0, ("kaiser", b2))
    return h1, h2


def decimate_two_stage(X, h1=None, h2=None):
    if h1 is None:
        h1, h2 = aa_filters()
    X = np.asarray(X, float)
    if X.ndim == 1:
        Y = sps.decimate_fir(X, 10, h1)
        return Y, sps.decimate_fir(Y, 10, h2)
    # kolom per kolom agar hemat memori (FFT panjang 2^23)
    Y = np.stack([sps.decimate_fir(X[:, j], 10, h1) for j in range(X.shape[1])], axis=1)
    Z = np.stack([sps.decimate_fir(Y[:, j], 10, h2) for j in range(Y.shape[1])], axis=1)
    return Y, Z


def cache_322(kind: str = "CO", force: bool = False):
    """Bangun cache 1 Hz UCI 322: t, cX, cE (set point disampel tanpa filter
    karena berupa tangga), G (16 kanal, desimasi 100->10->1 Hz dengan AA FIR)."""
    f = CACHE / f"uci322_{kind}_1hz.npz"
    if f.exists() and not force:
        return dict(np.load(f))
    tg, Xg = grid_322(kind)
    sp = Xg[:, :2]
    G = Xg[:, 2:].astype(np.float64)
    _, G1 = decimate_two_stage(G)
    t1 = tg[::100][: len(G1)]
    sp1 = sp[::100][: len(G1)]
    # kolom berkas: CO/CH4 dulu, lalu etilena
    out = dict(t=t1, cX=sp1[:, 0].astype(np.float64), cE=sp1[:, 1].astype(np.float64),
               G=G1, kind=np.array(kind))
    np.savez(f, **out)
    return out


# ---------------------------------------------------------------------------
# UCI 308
# ---------------------------------------------------------------------------

def load_308():
    """rawdata.csv.gz (format panjang: satu baris per sensor x sampel).
    Mengembalikan dict: meta (DataFrame 58 baris), X (58, 16, 7500), fs=25."""
    f = CACHE / "uci308.npz"
    import pandas as pd
    d = data_dir("uci308")
    if f.exists():
        z = np.load(f, allow_pickle=True)
        meta = pd.read_pickle(CACHE / "uci308_meta.pkl")
        return dict(X=z["X"], meta=meta, fs=25.0)
    df = pd.read_csv(d / "rawdata.csv.gz")
    tcols = [c for c in df.columns if c.startswith("dR_t")]
    samples = sorted(df["sample"].unique())
    X = np.zeros((len(samples), 16, len(tcols)))
    rows = []
    for i, s in enumerate(samples):
        sub = df[df["sample"] == s].sort_values("sensor")
        X[i] = sub[tcols].to_numpy()
        rows.append(sub.iloc[0][["sample", "exp", "batch", "ace_conc", "eth_conc", "gas", "lab", "col"]])
    meta = pd.DataFrame(rows).reset_index(drop=True)
    np.savez(f, X=X)
    meta.to_pickle(CACHE / "uci308_meta.pkl")
    return dict(X=X, meta=meta, fs=25.0)


def load_308_features():
    import pandas as pd
    return pd.read_csv(data_dir("uci308") / "features.csv")


# ---------------------------------------------------------------------------
# UCI 270
# ---------------------------------------------------------------------------

GAS_270 = {1: "ethanol", 2: "ethylene", 3: "ammonia", 4: "acetaldehyde", 5: "acetone", 6: "toluene"}


def load_270():
    """10 berkas batchK.dat format libsvm: 'kelas;konsentrasi idx:val ...'.
    Mengembalikan X (N,128), gas (N,), conc (N,), batch (N,)."""
    f = CACHE / "uci270.npz"
    if f.exists():
        return dict(np.load(f))
    d = data_dir("uci270")
    Xs, gs, cs, bs = [], [], [], []
    for b in range(1, 11):
        for line in open(d / f"batch{b}.dat"):
            parts = line.split()
            if not parts:
                continue
            g, c = parts[0].split(";")
            x = np.zeros(128)
            for p in parts[1:]:
                i, v = p.split(":")
                x[int(i) - 1] = float(v)
            Xs.append(x)
            gs.append(int(g))
            cs.append(float(c))
            bs.append(b)
    out = dict(X=np.array(Xs), gas=np.array(gs), conc=np.array(cs), batch=np.array(bs))
    np.savez(f, **out)
    return out


if __name__ == "__main__":
    for kind in ("CO", "CH4"):
        raw = load_322_raw(kind)
        print(f"UCI 322 {kind}: {raw.shape[0]:,} baris x {raw.shape[1]} kolom, "
              f"t = {raw[0, 0]:.2f} .. {raw[-1, 0]:.2f} s")
    d308 = load_308()
    print(f"UCI 308: X {d308['X'].shape} (pengukuran x sensor x titik), fs = {d308['fs']} Hz")
    d270 = load_270()
    print(f"UCI 270: {d270['X'].shape[0]:,} sampel x {d270['X'].shape[1]} fitur, "
          f"batch {np.unique(d270['batch'])}")
