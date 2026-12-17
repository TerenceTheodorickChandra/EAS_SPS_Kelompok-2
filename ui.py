"""Tampilan dasbor EAS: tema terang 'lab' (latar abu kebiruan, kartu putih lembut, aksen oranye/teal/ungu).
Hanya gaya yang diubah; semua grafik tetap menggambar data asli dari results/ dan cache."""
import html

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

BG = "#eef1f6"
PANEL = "#ffffff"
LINE = "#dfe4ec"
TEXT = "#1e2a3d"
MUTED = "#6b778c"
INK = TEXT
ACCENT = "#e8742a"    # oranye
CYAN = "#2a8fb0"      # teal-biru
TEAL = CYAN
VIOLET = "#7d6bd1"
GREEN = "#2f9e6b"
PINK = "#d4588a"
COLORWAY = [CYAN, ACCENT, VIOLET, GREEN, PINK, "#c9a227", "#4f7cc9", "#c0504d", "#2ba59a", "#9b6bc7",
            "#e09a5b", "#6c8ebf"]

pio.templates["eas"] = go.layout.Template(layout=dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, Segoe UI, Arial, sans-serif", color="#3a465a", size=12),
    colorway=COLORWAY,
    xaxis=dict(showgrid=True, gridcolor="#e9edf3", zeroline=False, linecolor="#cfd6e1", ticks="outside", tickcolor="#cfd6e1"),
    yaxis=dict(showgrid=True, gridcolor="#e9edf3", zeroline=False, linecolor="#cfd6e1", ticks="outside", tickcolor="#cfd6e1"),
    title=dict(font=dict(size=14, color=TEXT), x=0.5, xanchor="center"),
    legend=dict(font=dict(size=11), bgcolor="rgba(255,255,255,.85)", bordercolor="#dfe4ec", borderwidth=1),
    hoverlabel=dict(bgcolor="white", bordercolor=CYAN, font=dict(color=TEXT)),
))
pio.templates.default = "plotly_white+eas"

STEPS = ["Sinyal", "P1 Identifikasi", "P2 Masalah balik", "P3 PINN kontinu", "Bonus drift"]

LOGO = ('<svg width="56" height="40" viewBox="0 0 56 40"><defs><linearGradient id="lg" x1="0" x2="1">'
        f'<stop offset="0" stop-color="{ACCENT}"/><stop offset="1" stop-color="#f0a060"/></linearGradient></defs>'
        '<polyline points="2,22 12,22 17,8 23,34 29,4 35,30 40,18 52,18" fill="none" stroke="url(#lg)" '
        'stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/><circle cx="52" cy="18" r="2.6" fill="#f0a060"/></svg>')

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
html, body, .stApp, .stMarkdown, button, input, textarea {{ font-family:'Inter','Segoe UI',Arial,sans-serif; }}
.stApp {{ background: radial-gradient(1100px 500px at 90% -10%, rgba(42,143,176,.07), transparent 60%),
   radial-gradient(900px 500px at 0% 100%, rgba(232,116,42,.05), transparent 60%), {BG}; color:{TEXT}; }}
.block-container {{ padding-top:1.3rem; max-width:1500px; }}
header[data-testid="stHeader"] {{ background:transparent; }}

/* ---------- Sidebar terang ---------- */
section[data-testid="stSidebar"] {{ background:linear-gradient(180deg,#eef1f6,#e8ecf2); border-right:1px solid {LINE}; }}
section[data-testid="stSidebar"] * {{ color:#2b3648; }}
section[data-testid="stSidebar"] small, section[data-testid="stSidebar"] .stCaption p {{ color:{MUTED} !important; }}
.side-brand {{ text-align:center; padding:.4rem 0 1rem; border-bottom:1px solid #d7dde7; }}
.side-brand .t1 {{ font-weight:800; font-size:1.05rem; color:{TEXT} !important; letter-spacing:.02em; margin-top:.3rem; }}
.side-brand .t2 {{ font-size:.8rem; color:{MUTED} !important; }}
.side-label {{ font-size:.7rem; letter-spacing:.12em; text-transform:uppercase; color:#5d6a7f !important; font-weight:600;
               margin:1.1rem 0 .4rem; padding-top:.7rem; border-top:1px solid #d7dde7; }}
section[data-testid="stSidebar"] [data-baseweb="select"] > div {{ background:#fff !important; border:1px solid #d3dae5 !important;
   border-radius:10px; box-shadow:0 1px 2px rgba(30,42,61,.05); }}
section[data-testid="stSidebar"] [role="radiogroup"] {{ gap:3px; }}
section[data-testid="stSidebar"] [role="radiogroup"] label {{ width:100%; padding:.5rem .75rem; border-radius:10px;
   border:1px solid transparent; margin:0; transition:all .15s; }}
section[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{ display:none; }}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background:rgba(255,255,255,.7); }}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
  background:linear-gradient(90deg, rgba(232,116,42,.22), rgba(232,116,42,.12)); border-color:rgba(232,116,42,.55); }}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{ color:{ACCENT} !important; font-weight:600; }}
section[data-testid="stSidebar"] .stButton > button {{ width:100%; justify-content:flex-start; border-radius:10px; padding:.6rem .85rem;
   background:#fff; border:1px solid #d3dae5; color:{TEXT}; font-weight:600; box-shadow:0 1px 2px rgba(30,42,61,.05); }}
section[data-testid="stSidebar"] .stButton > button:hover {{ border-color:{ACCENT}; color:{ACCENT}; }}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{ background:linear-gradient(90deg,{ACCENT},#ee8a45) !important;
   border:none !important; color:#fff !important; box-shadow:0 4px 12px rgba(232,116,42,.3); }}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] p {{ color:#fff !important; }}
.sysbox {{ border:1px solid #d3dae5; border-radius:12px; padding:.75rem .85rem; background:rgba(255,255,255,.65); margin-top:.6rem; }}
.sysbox .h {{ font-size:.68rem; letter-spacing:.12em; text-transform:uppercase; color:#5d6a7f; font-weight:600; }}
.sysbox p {{ font-size:.76rem; color:{MUTED} !important; margin:.35rem 0 .55rem; line-height:1.45; }}
.chip {{ display:inline-flex; align-items:center; gap:.4rem; font-size:.74rem; padding:.18rem .6rem; border-radius:999px;
         border:1px solid rgba(47,158,107,.45); background:rgba(47,158,107,.08); color:#23794f !important; }}
.chip i {{ width:7px; height:7px; border-radius:50%; background:{GREEN}; display:inline-block; }}

/* ---------- Header halaman ---------- */
.page-head {{ padding:.2rem 0 1rem; margin-bottom:.6rem; }}
.page-head .kicker {{ display:inline-flex; align-items:center; gap:.4rem; font:600 .72rem 'Inter',sans-serif; color:{ACCENT};
   text-transform:uppercase; letter-spacing:.08em; border:1px solid rgba(232,116,42,.55); border-radius:999px; padding:.28rem .8rem;
   background:rgba(232,116,42,.1); }}
.page-head h1 {{ font-size:2rem; font-weight:800; color:{TEXT}; margin:.6rem 0 .3rem; padding:0; letter-spacing:-.01em; }}
.page-head p {{ color:#4a5568; margin:0; font-size:1rem; }}
.tags {{ display:flex; flex-wrap:wrap; gap:.45rem; margin-top:.8rem; }}
.tag {{ font:500 .76rem 'JetBrains Mono',monospace; border:1px solid #d3dae5; border-radius:7px; display:inline-flex;
        background:rgba(255,255,255,.7); padding:.25rem .6rem; gap:.4rem; }}
.tag b {{ color:{MUTED}; font-weight:500; font-family:'Inter',sans-serif; }}
.tag span {{ color:{TEXT}; }}
.tag.ok {{ border-color:rgba(47,158,107,.45); background:rgba(47,158,107,.08); }} .tag.ok span {{ color:#23794f; }}
.stepper {{ display:flex; margin-top:1rem; border:1px solid {LINE}; border-radius:10px; overflow:hidden; background:#fff; }}
.step {{ flex:1; padding:.45rem .7rem; font-size:.8rem; color:#8a95a8; border-right:1px solid {LINE}; white-space:nowrap; }}
.step:last-child {{ border-right:none; }}
.step .n {{ font:600 .7rem 'JetBrains Mono',monospace; margin-right:.35rem; }}
.step.done {{ color:{CYAN}; background:#f3f8fb; }}
.step.active {{ color:{ACCENT}; background:rgba(232,116,42,.1); font-weight:600; }}

/* ---------- Kartu KPI ---------- */
.kpis {{ display:grid; gap:16px; margin:.2rem 0 1.2rem; }}
.kpi {{ position:relative; display:flex; align-items:center; gap:10px; background:linear-gradient(180deg,#ffffff,#f9fafc);
        border:1px solid {LINE}; border-radius:14px; padding:1rem 1rem .9rem 1.1rem; overflow:hidden; min-height:128px;
        box-shadow:0 2px 8px rgba(30,42,61,.06); }}
.kpi .txt {{ flex:1; min-width:0; }}
.kpi .l {{ font-size:.88rem; color:#3a465a; }}
.kpi .v {{ font-size:clamp(1.35rem, 1.75vw, 2.05rem); font-weight:700; color:{TEXT}; margin:.25rem 0 .25rem; letter-spacing:-.01em; white-space:nowrap; }}
.kpi .s {{ font-size:.78rem; color:{MUTED}; }}
.kpi .s em {{ font-style:normal; color:var(--c); font-weight:600; }}
.kpi .viz {{ flex:none; }}
.kpi .bar {{ height:7px; border-radius:6px; background:repeating-linear-gradient(90deg,#d6dde8 0 6px,transparent 6px 9px); margin:.5rem 0 .35rem; overflow:hidden; }}
.kpi .bar i {{ display:block; height:100%; background:linear-gradient(90deg,#2f6f9a,{CYAN}); border-radius:6px; }}

/* ---------- Panel ---------- */
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div > div > div > .panel-h),
div[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius:16px; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ background:rgba(255,255,255,.75);
   border-color:#dfe4ec !important; box-shadow:0 2px 8px rgba(30,42,61,.05); }}
.panel-h {{ font-weight:700; font-size:1.12rem; color:{TEXT}; margin:.1rem 0 .4rem; }}
.panel-h::before, h3::before {{ content:""; display:inline-block; width:10px; height:10px; background:{ACCENT}; margin-right:.55rem;
   border-radius:2px; }}
h3 {{ color:{TEXT}; font-weight:700; font-size:1.15rem; margin-top:.6rem; }}
.finding {{ display:flex; gap:.6rem; border:1px solid #dfe4ec; background:#fbfcfd; border-radius:10px;
            padding:.6rem .75rem; margin-bottom:.5rem; font-size:.9rem; line-height:1.4; color:#2b3648; }}
.finding .ic {{ color:var(--c); flex:none; width:1.1rem; text-align:center; }}
.finding b {{ color:{TEXT}; }}
.okpill {{ display:inline-flex; gap:.35rem; align-items:center; font:600 .72rem 'JetBrains Mono',monospace; padding:.15rem .55rem;
           border-radius:999px; border:1px solid rgba(47,158,107,.5); color:#23794f; background:rgba(47,158,107,.08); }}
.badpill {{ border-color:rgba(192,80,77,.5); color:#b03a37; background:rgba(192,80,77,.08); }}
table.vt {{ width:100%; border-collapse:separate; border-spacing:0; border:1px solid #dfe4ec; border-radius:12px; overflow:hidden; font-size:.9rem; background:#fff; }}
table.vt th {{ text-align:left; background:#f3f5f9; color:#3a465a; font-weight:600; padding:.6rem .9rem; border-bottom:1px solid #dfe4ec; }}
table.vt td {{ padding:.55rem .9rem; border-bottom:1px solid #edf0f5; color:{TEXT}; }}
table.vt tr:last-child td {{ border-bottom:none; }}

/* ---------- Komponen bawaan ---------- */
div[data-testid="stMetric"] {{ background:#fff; border:1px solid #dfe4ec;
   border-radius:14px; padding:.85rem 1rem; box-shadow:0 2px 8px rgba(30,42,61,.06); }}
div[data-testid="stMetricLabel"] p {{ color:#3a465a !important; font-size:.82rem !important; }}
div[data-testid="stMetricValue"] {{ color:{TEXT}; font-weight:700; font-size:1.65rem; }}
div[data-testid="stPlotlyChart"] {{ background:#fff; border:1px solid #dfe4ec; border-radius:12px; padding:.4rem; }}
div[data-testid="stDataFrame"] {{ border:1px solid #dfe4ec; border-radius:12px; overflow:hidden; }}
[data-testid="stMain"] [data-testid="stWidgetLabel"] p {{ color:{TEXT}; font-weight:600; }}
[data-testid="stMain"] [data-baseweb="select"] > div, [data-testid="stMain"] [data-baseweb="input"],
[data-testid="stMain"] [data-baseweb="base-input"] {{ background:#fff !important; border:1px solid #d3dae5 !important; }}
[data-testid="stMain"] [data-testid="stSliderThumbValue"] {{ color:{ACCENT}; font-weight:700; }}
[data-testid="stMain"] [role="slider"] {{ background:{ACCENT} !important; box-shadow:0 0 0 4px rgba(232,116,42,.2); }}
.stButton > button, .stDownloadButton > button {{ border-radius:10px; font-weight:600; border:1px solid #d3dae5; color:{TEXT}; background:#fff; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color:{ACCENT}; color:{ACCENT}; }}
.stTabs [data-baseweb="tab-list"] {{ gap:.3rem; }}
.stTabs [data-baseweb="tab"] {{ font-weight:600; color:#6b778c; }}
.stTabs [aria-selected="true"] {{ color:{ACCENT} !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background:{ACCENT}; }}
[data-testid="stCaptionContainer"] p {{ color:{MUTED} !important; }}
.footer {{ color:#8a95a8; font-size:.78rem; margin-top:2rem; padding-top:.7rem; border-top:1px solid {LINE};
           display:flex; justify-content:space-between; }}
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def sidebar_brand():
    st.sidebar.markdown(f'<div class="side-brand">{LOGO}<div class="t1">PINN GAS SENSOR LAB</div>'
                        '<div class="t2">EAS SPS 2026/2027 · PyTorch</div></div>', unsafe_allow_html=True)


def side_label(text):
    st.sidebar.markdown(f'<div class="side-label">{text}</div>', unsafe_allow_html=True)


def sysbox(text, chip):
    st.sidebar.markdown(f'<div class="sysbox"><div class="h">Info sistem</div><p>{html.escape(text)}</p>'
                        f'<span class="chip"><i></i>{html.escape(chip)}</span></div>', unsafe_allow_html=True)


def _stepper(active):
    cells = []
    for i, s in enumerate(STEPS):
        cls = "active" if i == active else ("done" if i < active else "")
        cells.append(f'<div class="step {cls}"><span class="n">0{i+1}</span>{s}</div>')
    return f'<div class="stepper">{"".join(cells)}</div>'


def hero(kicker, title, subtitle="", meta=()):
    tags = []
    for m in meta:
        k, _, v = m.partition(":") if ":" in m else ("", "", m)
        cls = " ok" if k.strip() == "status" else ""
        tags.append(f'<span class="tag{cls}"><b>{html.escape(k.strip())}:</b><span>{html.escape(v.strip())}</span></span>')
    step = (int(kicker.split()[-1]) - 1 if kicker.split()[-1].isdigit() else 4) if kicker.startswith("Bagian") else None
    st.markdown(
        f'<div class="page-head"><span class="kicker">◆ {kicker}</span><h1>{title}</h1>'
        f'{f"<p>{subtitle}</p>" if subtitle else ""}'
        f'{f"<div class=tags>{chr(10).join(tags)}</div>" if tags else ""}'
        f'{_stepper(step) if step is not None else ""}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- mini-visual dari data asli
def spark_line(y, color, w=78, h=44, fill=True, dots=False):
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    if len(y) < 2:
        return ""
    lo, hi = float(y.min()), float(y.max())
    hi = hi if hi > lo else lo + 1
    xs = np.linspace(3, w - 3, len(y))
    ys = h - 4 - (y - lo) / (hi - lo) * (h - 8)
    pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs, ys))
    gid = f"g{abs(hash((color, pts))) % 10**8}"
    area = (f'<polygon points="{xs[0]:.1f},{h} {pts} {xs[-1]:.1f},{h}" fill="url(#{gid})"/>' if fill else "")
    dot = "".join(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="2.4" fill="{color}"/>' for a, b in zip(xs, ys)) if dots else \
        f'<circle cx="{xs[-1]:.1f}" cy="{ys[-1]:.1f}" r="2.8" fill="{color}"/>'
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}"><defs><linearGradient id="{gid}" x1="0" x2="0" y1="0" y2="1">'
            f'<stop offset="0" stop-color="{color}" stop-opacity=".45"/><stop offset="1" stop-color="{color}" stop-opacity="0"/>'
            f'</linearGradient></defs>{area}<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linejoin="round" />{dot}</svg>')


def spark_bars(y, color, w=78, h=44):
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    if not len(y):
        return ""
    lo, hi = min(0.0, float(y.min())), float(y.max()) or 1.0
    bw = (w - 4) / len(y)
    out = []
    for i, v in enumerate(y):
        bh = max(2.0, (v - lo) / (hi - lo) * (h - 4))
        out.append(f'<rect x="{2 + i * bw + bw * .15:.1f}" y="{h - bh:.1f}" width="{bw * .7:.1f}" height="{bh:.1f}" rx="1.5" '
                   f'fill="{color}" opacity="{0.45 + 0.55 * (v - lo) / (hi - lo):.2f}"/>')
    return f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">{"".join(out)}</svg>'


def ring(frac, color, size=54):
    frac = float(np.clip(frac, 0, 1))
    r = size / 2 - 6
    c = 2 * np.pi * r
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}"><circle cx="{size/2}" cy="{size/2}" r="{r}" '
            f'stroke="#e3e8f0" stroke-width="7" fill="none"/><circle cx="{size/2}" cy="{size/2}" r="{r}" stroke="{color}" '
            f'stroke-width="7" fill="none" stroke-linecap="round" stroke-dasharray="{c * frac:.1f} {c:.1f}" '
            f'transform="rotate(-90 {size/2} {size/2})" /></svg>')


def kpi_row(cards):
    """cards: list dict(label, value, sub, color, viz(svg) | bar(0..1))."""
    items = []
    for c in cards:
        bar = f'<div class="bar"><i style="width:{100 * c["bar"]:.0f}%"></i></div>' if c.get("bar") is not None else ""
        viz = f'<div class="viz">{c["viz"]}</div>' if c.get("viz") else ""
        items.append(f'<div class="kpi" style="--c:{c.get("color", CYAN)}"><div class="txt"><div class="l">{html.escape(c["label"])}</div>'
                     f'<div class="v">{html.escape(c["value"])}</div>{bar}<div class="s">{c.get("sub", "")}</div></div>{viz}</div>')
    st.markdown(f'<div class="kpis" style="grid-template-columns:repeat({len(cards)},minmax(0,1fr))">{"".join(items)}</div>',
                unsafe_allow_html=True)


def panel_title(text):
    st.markdown(f'<div class="panel-h">{html.escape(text)}</div>', unsafe_allow_html=True)


def findings(items):
    """items: list (ikon, warna, judul tebal, teks)."""
    st.markdown("".join(f'<div class="finding" style="--c:{c}"><span class="ic">{i}</span><span><b>{html.escape(t)}</b> {x}</span></div>'
                        for i, c, t, x in items), unsafe_allow_html=True)


def footer():
    st.markdown('<div class="footer"><span>PINN Gas Sensor Lab — EAS Sistem Pengolahan Sinyal</span>'
                '<span>Sinyal · Identifikasi · Masalah balik · PINN · Drift</span></div>', unsafe_allow_html=True)
