"""
eas_physics.py - Model fisika (PyTorch, dapat didiferensiasi).

  chamber_response : persamaan (2), chamber pencampur orde satu + tunda transport
  MOXArray         : persamaan (3), sensor MOX orde satu dengan kesetimbangan
                     hukum pangkat logaritmik; simulate() dan residual()
  ema_tau          : konstanta waktu ekuivalen fitur EMA (UCI 270)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

CONC_SCALE = {"CO": 600.0, "CH4": 300.0, "C2H4": 20.0}


def fractional_delay(x: torch.Tensor, td: torch.Tensor, Ts: float = 1.0) -> torch.Tensor:
    """x(t - td) dengan interpolasi linear (dapat didiferensiasi terhadap td).
    x: (..., T). Nilai sebelum awal diisi x[0]."""
    d = td / Ts
    k = torch.floor(d).detach()
    f = d - k
    k = int(k.item())
    T = x.shape[-1]
    pad = x[..., :1].expand(*x.shape[:-1], k + 1)
    xp = torch.cat([pad, x], dim=-1)  # xp[j] = x[j-k-1]
    x_k = xp[..., 1:T + 1]  # x[n-k]
    x_k1 = xp[..., 0:T]  # x[n-k-1]
    return (1 - f) * x_k + f * x_k1


def chamber_response(cin: torch.Tensor, td, tau_c: float = 12.0, Ts: float = 1.0,
                     use_chamber: bool = True) -> torch.Tensor:
    """Persamaan (2) didiskretkan dengan zero-order hold:
        c[n] = a c[n-1] + (1-a) cin[n - nd],  a = exp(-Ts/tau_c)
    Diimplementasikan sebagai konvolusi dengan respons impuls (1-a) a^k (via FFT),
    sehingga dapat didiferensiasi terhadap td (tunda pecahan).
    cin: (..., T) konsentrasi masukan (set point)."""
    if not torch.is_tensor(td):
        td = torch.tensor(float(td), dtype=cin.dtype)
    x = fractional_delay(cin, td, Ts)
    if not use_chamber:
        return x
    a = math.exp(-Ts / tau_c)
    L = int(math.ceil(40 * tau_c / Ts))
    h = (1 - a) * a ** torch.arange(L, dtype=cin.dtype)
    T = x.shape[-1]
    n = 1 << (T + L - 1).bit_length()
    # keadaan awal tunak: kurangi x[0] dulu agar tidak ada transien awal
    x0 = x[..., :1]
    y = torch.fft.irfft(torch.fft.rfft(x - x0, n=n) * torch.fft.rfft(h, n=n), n=n)[..., :T]
    return y + x0


class MOXArray(nn.Module):
    """Larik sensor MOX, persamaan (3):
        tau_i(+/-) dy_i/dt = y_eq_i(cX, cE) - y_i
        y_eq_i = g0_i + beta_i ln(1 + kX_i cX + kE_i cE)
    Konsentrasi masuk dalam bentuk ternormalisasi (dibagi CONC_SCALE).
    Besaran positif diparameterisasi log: tau = tau_min + exp(theta)."""

    def __init__(self, n_sensors: int, g0_init=None, tau_init=(20.0, 40.0), tau_min: float = 0.6,
                 symmetric: bool = False, td_init: float = 5.0, use_chamber: bool = True, tau_c: float = 12.0):
        super().__init__()
        S = n_sensors
        self.S = S
        self.tau_min = tau_min
        self.symmetric = symmetric
        self.use_chamber = use_chamber
        self.tau_c = tau_c
        g0 = torch.zeros(S) if g0_init is None else torch.as_tensor(g0_init, dtype=torch.float32)
        self.g0 = nn.Parameter(g0.clone())
        self.log_kX = nn.Parameter(torch.full((S,), math.log(2.0)))
        self.log_kE = nn.Parameter(torch.full((S,), math.log(2.0)))
        self.log_beta = nn.Parameter(torch.full((S,), math.log(0.5)))
        self.th_up = nn.Parameter(torch.full((S,), math.log(tau_init[0] - tau_min)))
        self.th_dn = nn.Parameter(torch.full((S,), math.log(tau_init[1] - tau_min)))
        self.raw_td = nn.Parameter(torch.tensor(math.log(td_init)))

    # --- besaran fisis -------------------------------------------------------
    @property
    def kX(self):
        return self.log_kX.exp()

    @property
    def kE(self):
        return self.log_kE.exp()

    @property
    def beta(self):
        return self.log_beta.exp()

    @property
    def tau_up(self):
        return self.tau_min + self.th_up.exp()

    @property
    def tau_down(self):
        return self.tau_up if self.symmetric else self.tau_min + self.th_dn.exp()

    @property
    def td(self):
        return self.raw_td.exp()

    def chamber(self, cin_X, cin_E):
        cX = chamber_response(cin_X, self.td, self.tau_c, use_chamber=self.use_chamber)
        cE = chamber_response(cin_E, self.td, self.tau_c, use_chamber=self.use_chamber)
        return cX, cE

    def y_eq(self, cX, cE):
        """cX, cE: (...,) -> (..., S)"""
        return self.g0 + self.beta * torch.log1p(self.kX * cX.unsqueeze(-1) + self.kE * cE.unsqueeze(-1))

    def tau(self, y_eq, y):
        """tau naik bila y_eq > y (respons naik), tau turun sebaliknya."""
        return torch.where(y_eq > y, self.tau_up, self.tau_down)

    def simulate(self, y0, cX, cE, Ts: float = 1.0):
        """Integrasi Euler eksplisit y[n+1] = y[n] + Ts/tau (y_eq[n] - y[n]).
        y0: (B, S); cX, cE: (B, T) konsentrasi chamber ternormalisasi.
        Mengembalikan y: (B, T, S) dengan y[:, 0] = y0."""
        yeq = self.y_eq(cX, cE)  # (B, T, S)
        ys = [y0]
        y = y0
        for n in range(cX.shape[1] - 1):
            tau = self.tau(yeq[:, n], y)
            y = y + Ts / tau * (yeq[:, n] - y)
            ys.append(y)
        return torch.stack(ys, dim=1)

    def residual(self, y, ydot, cX, cE):
        """Persamaan (5): r_i = ydot_i - (y_eq_i(c) - y_i) / tau_i(+/-).
        y, ydot: (N, S); cX, cE: (N,). Mengembalikan (N, S)."""
        yeq = self.y_eq(cX, cE)
        return ydot - (yeq - y) / self.tau(yeq, y)

    def params_dict(self):
        return {"g0": self.g0.tolist(), "kX": self.kX.tolist(), "kE": self.kE.tolist(),
                "beta": self.beta.tolist(), "tau_up": self.tau_up.tolist(),
                "tau_down": self.tau_down.tolist(), "td": float(self.td)}


def ema_tau(alpha: float, Ts: float) -> float:
    """Filter EMA e[k] = (1-alpha) e[k-1] + alpha x[k]  ->  tau = -Ts / ln(1 - alpha)."""
    return -Ts / math.log(1 - alpha)
