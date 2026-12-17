"""
sps.py - Implementasi sendiri algoritma Materi 1-3 SPS.

Isi:
  * DFT langsung (matriks) dan FFT (numpy.fft dipakai sebagai mesin FFT,
    diverifikasi terhadap dft_direct)
  * konvolusi (langsung dan via FFT), korelasi silang ternormalisasi
  * FIR lolos-rendah metode jendela (Kaiser), filter fasa nol FIR, desimasi
  * Savitzky-Golay (penghalusan dan turunan), beda hingga
  * PSD Welch
  * Butterworth digital (transformasi bilinear) dalam bentuk SOS,
    sosfilt (DF-II transposed), filtfilt fasa nol dengan keadaan awal tunak
    dan perpanjangan ganjil (odd extension)

SciPy TIDAK dipakai di berkas ini. SciPy hanya dipakai di skrip verifikasi.
"""
from __future__ import annotations

import math
import numpy as np

# ---------------------------------------------------------------------------
# DFT / FFT
# ---------------------------------------------------------------------------

def dft_direct(x):
    """DFT langsung X[k] = sum_n x[n] exp(-j 2 pi k n / N) (O(N^2))."""
    x = np.asarray(x, dtype=complex)
    N = x.shape[-1]
    n = np.arange(N)
    W = np.exp(-2j * np.pi * np.outer(n, n) / N)
    return x @ W.T


def fft(x, n=None, axis=-1):
    """FFT (numpy sebagai mesin FFT; identik dengan dft_direct, lihat verify)."""
    return np.fft.fft(x, n=n, axis=axis)


def rfft(x, n=None, axis=-1):
    return np.fft.rfft(x, n=n, axis=axis)


def rfftfreq(n, fs):
    return np.arange(n // 2 + 1) * fs / n


# ---------------------------------------------------------------------------
# Jendela
# ---------------------------------------------------------------------------

def hann(N, sym=True):
    """Jendela Hann. sym=False -> periodik (untuk analisis spektrum)."""
    if N == 1:
        return np.ones(1)
    M = N if not sym else N - 1
    n = np.arange(N)
    return 0.5 - 0.5 * np.cos(2 * np.pi * n / M)


def _bessel_i0(x):
    """Fungsi Bessel termodifikasi orde nol, deret pangkat."""
    x = np.asarray(x, dtype=float)
    s = np.ones_like(x)
    term = np.ones_like(x)
    k = 1
    while True:
        term = term * (x / (2 * k)) ** 2
        s = s + term
        if np.all(term < 1e-17 * s):
            break
        k += 1
    return s


def kaiser(N, beta):
    n = np.arange(N)
    alpha = (N - 1) / 2.0
    r = (n - alpha) / alpha if alpha > 0 else np.zeros(N)
    return _bessel_i0(beta * np.sqrt(np.clip(1 - r ** 2, 0, None))) / _bessel_i0(np.array(beta))


def kaiser_design(atten_db, transition_hz, fs):
    """Rumus Kaiser: panjang (ganjil) dan beta untuk redaman & lebar transisi."""
    dw = 2 * np.pi * transition_hz / fs
    N = int(math.ceil((atten_db - 7.95) / (2.285 * dw))) + 1
    if N % 2 == 0:
        N += 1
    if atten_db > 50:
        beta = 0.1102 * (atten_db - 8.7)
    elif atten_db >= 21:
        beta = 0.5842 * (atten_db - 21) ** 0.4 + 0.07886 * (atten_db - 21)
    else:
        beta = 0.0
    return N, beta


# ---------------------------------------------------------------------------
# FIR metode jendela
# ---------------------------------------------------------------------------

def fir_lowpass(numtaps, cutoff_hz, fs, window=("kaiser", 8.0)):
    """FIR lolos-rendah fasa linear: sinc ideal x jendela, penguatan DC = 1."""
    if numtaps % 2 == 0:
        raise ValueError("numtaps harus ganjil (tipe I)")
    fc = cutoff_hz / fs  # siklus/sampel
    m = np.arange(numtaps) - (numtaps - 1) / 2
    h = 2 * fc * np.sinc(2 * fc * m)
    if isinstance(window, tuple) and window[0] == "kaiser":
        w = kaiser(numtaps, window[1])
    elif window == "hann":
        w = hann(numtaps)
    elif window == "hamming":
        w = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(numtaps) / (numtaps - 1))
    else:
        w = np.ones(numtaps)
    h = h * w
    return h / h.sum()


def freqz_fir(h, fs, n=8192):
    """Respons frekuensi FIR: H(f) = sum h[k] e^{-j2pi f k/fs}."""
    H = rfft(h, n=2 * n)
    f = rfftfreq(2 * n, fs)
    return f, H


# ---------------------------------------------------------------------------
# Konvolusi
# ---------------------------------------------------------------------------

def conv_direct(x, h):
    """Konvolusi langsung y[n] = sum_k h[k] x[n-k] (mode 'full')."""
    x = np.asarray(x, float)
    h = np.asarray(h, float)
    y = np.zeros(len(x) + len(h) - 1)
    for k, hk in enumerate(h):
        y[k:k + len(x)] += hk * x
    return y


def _next_pow2(n):
    return 1 << (int(n) - 1).bit_length()


def conv_fft(x, h, axis=0):
    """Konvolusi linear via DFT (zero-padding ke panjang >= N+M-1), mode 'full'."""
    x = np.asarray(x, float)
    h = np.asarray(h, float)
    N = x.shape[axis]
    L = N + len(h) - 1
    nfft = _next_pow2(L)
    X = np.fft.rfft(x, n=nfft, axis=axis)
    Hf = np.fft.rfft(h, n=nfft)
    shape = [1] * x.ndim
    shape[axis] = -1
    y = np.fft.irfft(X * Hf.reshape(shape), n=nfft, axis=axis)
    return np.take(y, np.arange(L), axis=axis)


def fir_filter_zerophase(x, h, axis=0):
    """Filter FIR simetris (fasa linear) lalu kompensasi tunda (N-1)/2 -> fasa nol.
    Tepi ditangani dengan perpanjangan ganjil (odd reflection)."""
    x = np.asarray(x, float)
    M = len(h)
    D = (M - 1) // 2
    xe = odd_ext(x, D + 1, axis=axis)
    y = conv_fft(xe, h, axis=axis)
    # keluaran 'full' tertunda D; buang padding
    idx = np.arange(D + (D + 1), D + (D + 1) + x.shape[axis])
    return np.take(y, idx, axis=axis)


def decimate_fir(x, q, h, axis=0, offset=0):
    """Desimasi: filter anti-aliasing fasa nol lalu ambil tiap sampel ke-q."""
    y = fir_filter_zerophase(x, h, axis=axis)
    return np.take(y, np.arange(offset, y.shape[axis], q), axis=axis)


def xcorr(x, y, maxlag=None, normalize=True):
    """Korelasi silang r_xy[l] = sum_n x[n+l] y[n]  (puncak di l>0 -> x tertinggal dari y).
    Dihitung via FFT. Mengembalikan (lags, r)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if normalize:
        x = x - x.mean()
        y = y - y.mean()
    N = len(x)
    nfft = _next_pow2(2 * N)
    r = np.fft.irfft(np.fft.rfft(x, nfft) * np.conj(np.fft.rfft(y, nfft)), nfft)
    r = np.concatenate([r[-(N - 1):], r[:N]])
    lags = np.arange(-(N - 1), N)
    if normalize:
        r = r / (np.sqrt(np.sum(x ** 2) * np.sum(y ** 2)) + 1e-300)
    if maxlag is not None:
        m = (lags >= -maxlag) & (lags <= maxlag)
        lags, r = lags[m], r[m]
    return lags, r


# ---------------------------------------------------------------------------
# Savitzky-Golay
# ---------------------------------------------------------------------------

def savgol_coeffs(window, polyorder, deriv=0, delta=1.0):
    """Koefisien SG: baris ke-deriv dari pseudo-inverse matriks Vandermonde.
    Dipakai sebagai y[n] = sum_{k=-m}^{m} c[k+m] x[n+k]."""
    if window % 2 == 0:
        raise ValueError("window harus ganjil")
    m = window // 2
    k = np.arange(-m, m + 1, dtype=float)
    A = np.vander(k, polyorder + 1, increasing=True)  # (W, p+1)
    P = np.linalg.pinv(A)  # (p+1, W)
    return P[deriv] * math.factorial(deriv) / delta ** deriv


def savgol(x, window, polyorder, deriv=0, delta=1.0, axis=0):
    """Filter SG di sepanjang axis. Tepi: polinomial dicocokkan ke jendela tepi
    (setara mode 'interp')."""
    x = np.moveaxis(np.asarray(x, float), axis, 0)
    N = x.shape[0]
    m = window // 2
    c = savgol_coeffs(window, polyorder, deriv, delta)
    # korelasi = konvolusi dengan koefisien dibalik
    full = conv_fft(x, c[::-1], axis=0)
    y = full[2 * m: 2 * m + N - 2 * m]  # titik dalam (n = m .. N-m-1)
    out = np.empty_like(x)
    out[m:N - m] = y
    # tepi: cocokkan polinomial ke W sampel pertama/terakhir
    k = np.arange(window, dtype=float)
    A = np.vander(k, polyorder + 1, increasing=True)
    P = np.linalg.pinv(A)
    # turunan ke-d dari polinomial di posisi k
    def deriv_matrix(pos):
        D = np.zeros((len(pos), polyorder + 1))
        for j in range(deriv, polyorder + 1):
            D[:, j] = math.factorial(j) / math.factorial(j - deriv) * pos ** (j - deriv)
        return D
    Ml = deriv_matrix(np.arange(m, dtype=float)) @ P
    Mr = deriv_matrix(np.arange(window - m, window, dtype=float)) @ P
    xl = x[:window].reshape(window, -1)
    xr = x[N - window:].reshape(window, -1)
    out[:m] = (Ml @ xl).reshape((m,) + x.shape[1:]) / delta ** deriv
    out[N - m:] = (Mr @ xr).reshape((m,) + x.shape[1:]) / delta ** deriv
    return np.moveaxis(out, 0, axis)


def finite_diff(x, delta=1.0, axis=0):
    """Beda hingga pusat (tepi: maju/mundur)."""
    return np.gradient(np.asarray(x, float), delta, axis=axis)


# ---------------------------------------------------------------------------
# Welch PSD
# ---------------------------------------------------------------------------

def welch(x, fs, nperseg=1024, noverlap=None, window="hann", detrend="constant"):
    """PSD Welch satu sisi (densitas, satuan^2/Hz). x: (N,) atau (N, C)."""
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
        squeeze = True
    else:
        squeeze = False
    N = x.shape[0]
    nperseg = min(nperseg, N)
    if noverlap is None:
        noverlap = nperseg // 2
    step = nperseg - noverlap
    w = hann(nperseg, sym=False) if window == "hann" else np.ones(nperseg)
    U = np.sum(w ** 2)
    nseg = 1 + (N - nperseg) // step
    P = np.zeros((nperseg // 2 + 1, x.shape[1]))
    for s in range(nseg):
        seg = x[s * step: s * step + nperseg]
        if detrend == "constant":
            seg = seg - seg.mean(axis=0)
        X = np.fft.rfft(seg * w[:, None], axis=0)
        P += np.abs(X) ** 2
    P /= nseg * fs * U
    if nperseg % 2 == 0:
        P[1:-1] *= 2
    else:
        P[1:] *= 2
    f = rfftfreq(nperseg, fs)
    return f, (P[:, 0] if squeeze else P)


# ---------------------------------------------------------------------------
# Butterworth IIR (bilinear) + SOS + filtfilt
# ---------------------------------------------------------------------------

def butter_sos(order, fc, fs, btype="low"):
    """Rancang Butterworth digital dengan transformasi bilinear + prewarping.
    Mengembalikan array SOS (n_sec, 6) = [b0 b1 b2 1 a1 a2]."""
    N = order
    k = np.arange(1, N + 1)
    p_proto = np.exp(1j * np.pi * (2 * k + N - 1) / (2 * N))  # kutub analog, Wc=1
    fs2 = 2.0 * fs
    Wa = fs2 * np.tan(np.pi * fc / fs)  # prewarping
    if btype == "low":
        pa = Wa * p_proto
        za = np.array([], dtype=complex)
        ka = Wa ** N
    elif btype == "high":
        pa = Wa / p_proto
        za = np.zeros(N, dtype=complex)
        ka = 1.0
    else:
        raise ValueError(btype)
    # bilinear: s -> 2fs (z-1)/(z+1)
    zd = (fs2 + za) / (fs2 - za)
    pd = (fs2 + pa) / (fs2 - pa)
    kd = ka * np.real(np.prod(fs2 - za) / np.prod(fs2 - pa))
    zd = np.concatenate([zd, -np.ones(N - len(za))])  # nol di tak hingga -> z=-1
    sos = _zpk2sos(zd, pd, kd)
    # normalisasi penguatan pita lolos tepat 1
    zref = 1.0 if btype == "low" else -1.0
    g = _sos_gain_at(sos, zref)
    sos[0, :3] /= g
    return sos


def _zpk2sos(z, p, k):
    z = list(np.asarray(z, complex))
    p = list(np.asarray(p, complex))

    def pop_pairs(r):
        r = sorted(r, key=lambda v: (abs(v.imag) < 1e-12, -abs(v)))
        pairs = []
        used = [False] * len(r)
        for i, v in enumerate(r):
            if used[i]:
                continue
            used[i] = True
            if abs(v.imag) > 1e-12:
                # cari konjugat
                j = min((jj for jj in range(len(r)) if not used[jj]),
                        key=lambda jj: abs(r[jj] - np.conj(v)))
                used[j] = True
                pairs.append((v, r[j]))
            else:
                # pasangkan dengan real berikutnya jika ada
                js = [jj for jj in range(len(r)) if not used[jj] and abs(r[jj].imag) < 1e-12]
                if js:
                    used[js[0]] = True
                    pairs.append((v, r[js[0]]))
                else:
                    pairs.append((v,))
        return pairs

    pp = pop_pairs(p)
    zz = pop_pairs(z)
    n_sec = len(pp)
    while len(zz) < n_sec:
        zz.append(())
    sos = np.zeros((n_sec, 6))
    for s in range(n_sec):
        b = np.real(np.poly(np.array(zz[s], complex))) if len(zz[s]) else np.array([1.0])
        a = np.real(np.poly(np.array(pp[s], complex)))
        b = np.concatenate([b, np.zeros(3 - len(b))])
        a = np.concatenate([a, np.zeros(3 - len(a))])
        sos[s, :3] = b
        sos[s, 3:] = a
    sos[0, :3] *= k
    return sos


def _sos_gain_at(sos, z):
    g = 1.0
    for b0, b1, b2, a0, a1, a2 in sos:
        g *= (b0 + b1 / z + b2 / z ** 2) / (a0 + a1 / z + a2 / z ** 2)
    return np.real(g)


def sos_freqz(sos, fs, n=4096, f=None):
    if f is None:
        f = np.linspace(0, fs / 2, n)
    zi = np.exp(-2j * np.pi * f / fs)
    H = np.ones_like(zi)
    for b0, b1, b2, a0, a1, a2 in sos:
        H *= (b0 + b1 * zi + b2 * zi ** 2) / (a0 + a1 * zi + a2 * zi ** 2)
    return f, H


def sosfilt(sos, x, zi=None):
    """Filter IIR bentuk Direct-Form-II transposed, kaskade SOS.
    x: (N,) atau (N, C). zi: (n_sec, 2, C) opsional."""
    x = np.asarray(x, float)
    squeeze = x.ndim == 1
    X = x[:, None] if squeeze else x.copy()
    N, C = X.shape
    Y = X.copy()
    for s, (b0, b1, b2, a0, a1, a2) in enumerate(sos):
        b0, b1, b2, a1, a2 = b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0
        if zi is None:
            z1 = np.zeros(C)
            z2 = np.zeros(C)
        else:
            z1 = zi[s, 0].astype(float).copy()
            z2 = zi[s, 1].astype(float).copy()
        out = np.empty_like(Y)
        for n in range(N):
            xn = Y[n]
            yn = b0 * xn + z1
            z1 = b1 * xn - a1 * yn + z2
            z2 = b2 * xn - a2 * yn
            out[n] = yn
        Y = out
    return Y[:, 0] if squeeze else Y


def sosfilt_zi(sos):
    """Keadaan awal tunak untuk masukan tangga satuan (per seksi)."""
    zi = np.zeros((len(sos), 2))
    scale = 1.0
    for s, (b0, b1, b2, a0, a1, a2) in enumerate(sos):
        b = np.array([b0, b1, b2]) / a0
        a = np.array([1.0, a1 / a0, a2 / a0])
        zi[s] = scale * _lfilter_zi2(b, a)
        scale *= b.sum() / a.sum()
    return zi


def _lfilter_zi2(b, a):
    # sistem tunak untuk DF-II transposed orde 2 dengan masukan 1, keluaran y=H(1)
    y = b.sum() / a.sum()
    z1 = y - b[0]
    z2 = b[2] - a[2] * y
    # cek konsistensi: z1 = b1 - a1 y + z2
    return np.array([z1, z2])


def odd_ext(x, n, axis=0):
    """Perpanjangan ganjil: 2 x[0] - x[n..1], ..., 2 x[-1] - x[-2..-n-1]."""
    x = np.moveaxis(np.asarray(x, float), axis, 0)
    n = min(n, x.shape[0] - 1)
    left = 2 * x[0] - x[n:0:-1]
    right = 2 * x[-1] - x[-2:-n - 2:-1]
    y = np.concatenate([left, x, right], axis=0)
    return np.moveaxis(y, 0, axis)


def sosfiltfilt(sos, x, padlen=None):
    """Filter fasa nol maju-mundur (filtfilt) dengan odd extension dan
    keadaan awal tunak (pendekatan Gustafsson disederhanakan)."""
    x = np.asarray(x, float)
    squeeze = x.ndim == 1
    X = x[:, None] if squeeze else x
    if padlen is None:
        padlen = 3 * (2 * len(sos) + 1)
    padlen = min(padlen, X.shape[0] - 1)
    ext = odd_ext(X, padlen, axis=0)
    zi = sosfilt_zi(sos)  # (n_sec, 2)
    zi0 = zi[:, :, None] * ext[0][None, None, :]
    y = sosfilt(sos, ext, zi0)
    yr = y[::-1]
    zi1 = zi[:, :, None] * yr[0][None, None, :]
    y = sosfilt(sos, yr, zi1)[::-1]
    y = y[padlen:padlen + X.shape[0]]
    return y[:, 0] if squeeze else y
