# -*- coding: utf-8 -*-
"""
Peramalan Curah Hujan Kota Surabaya dengan SARIMAX
Struktur 5 tab sama dengan file Excel "Perhitungan Manual Metode SARIMAX":
  1_Data_ADF | 2_Diff_ACF_Identifikasi | 3_Estimasi_Seleksi | 4_Evaluasi_Testing | 5_Peramalan_Final
Y = curah hujan (mm), X1 = kelembapan (%), X2 = suhu (°C), X3 = kecepatan angin (m/s)
Estimasi parameter: CSS (Conditional Sum of Squares), sama dengan Excel (hasil Solver).
"""
import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy.optimize import minimize
from scipy import stats

st.set_page_config(page_title="Peramalan Curah Hujan Surabaya - SARIMAX", page_icon="🌧️", layout="wide",
                   initial_sidebar_state="expanded")

PALET = ["#2563eb", "#f97316", "#14b8a6", "#e11d48", "#8b5cf6", "#64748b"]
BLN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
BLN_PANJANG = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember"]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, [class*="st-"], .stMarkdown, button, input { font-family: 'Poppins', 'Segoe UI', sans-serif; }
.block-container { padding-top: 1.3rem; max-width: 1280px; }
header[data-testid="stHeader"] { background: transparent; }

/* ===== banner utama ===== */
.hero { background: linear-gradient(120deg, #0b1f4d 0%, #1d4ed8 52%, #14b8a6 100%); border-radius: 22px;
        padding: 30px 38px 26px 38px; color: #fff; position: relative; overflow: hidden;
        box-shadow: 0 14px 34px rgba(29,78,216,.28); margin-bottom: 18px; }
.hero:before { content: "🌧️"; position: absolute; right: 34px; top: 8px; font-size: 7.5rem; opacity: .16; }
.hero:after { content: ""; position: absolute; right: -60px; bottom: -90px; width: 280px; height: 280px;
              border-radius: 50%; background: rgba(255,255,255,.08); }
.hero .kicker { font-size: .78rem; letter-spacing: .16em; text-transform: uppercase; opacity: .85; font-weight: 600; }
.hero h1 { margin: 4px 0 6px 0; font-size: 2.15rem; line-height: 1.2; color: #fff !important; font-weight: 700; padding: 0; }
.hero p { margin: 0; opacity: .92; font-size: .98rem; max-width: 780px; }
.chip { display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.38);
        padding: 5px 14px; border-radius: 999px; font-size: .8rem; margin: 14px 8px 0 0; backdrop-filter: blur(4px); }

/* ===== kartu ringkasan ===== */
.kpi { border-radius: 16px; padding: 16px 18px; color: #fff; box-shadow: 0 8px 20px rgba(0,0,0,.12); min-height: 108px; }
.kpi .l { font-size: .74rem; letter-spacing: .08em; text-transform: uppercase; opacity: .9; font-weight: 600; }
.kpi .v { font-size: 1.55rem; font-weight: 700; line-height: 1.25; margin-top: 4px; word-break: break-word; }
.kpi .s { font-size: .78rem; opacity: .88; margin-top: 2px; }
.k1 { background: linear-gradient(135deg, #1d4ed8, #3b82f6); } .k2 { background: linear-gradient(135deg, #0f766e, #14b8a6); }
.k3 { background: linear-gradient(135deg, #c2410c, #f97316); } .k4 { background: linear-gradient(135deg, #7c3aed, #a78bfa); }
.k5 { background: linear-gradient(135deg, #be123c, #fb7185); }

/* ===== metric bawaan ===== */
[data-testid="stMetric"] { background: rgba(37,99,235,.07); border: 1px solid rgba(37,99,235,.2);
        border-left: 6px solid #2563eb; padding: 12px 16px; border-radius: 14px; }
[data-testid="stMetricLabel"] p { font-weight: 600; font-size: .82rem; }
[data-testid="stMetricValue"] { font-weight: 700; }

/* ===== tab ===== */
.stTabs [data-baseweb="tab-list"] { gap: 8px; flex-wrap: wrap; border-bottom: none; }
.stTabs [data-baseweb="tab"] { background: rgba(37,99,235,.08); border-radius: 12px; padding: 10px 18px; height: auto;
        border: 1px solid rgba(37,99,235,.18); }
.stTabs [data-baseweb="tab"] p { font-weight: 600; font-size: .92rem; }
.stTabs [aria-selected="true"] { background: linear-gradient(120deg, #1d4ed8, #14b8a6) !important; border-color: transparent; }
.stTabs [aria-selected="true"] p { color: #fff !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

/* ===== judul bagian ===== */
[data-testid="stHeading"] h2 { border-left: 7px solid #14b8a6; padding: 8px 16px; margin-top: 26px;
        background: linear-gradient(90deg, rgba(20,184,166,.14), rgba(20,184,166,0)); border-radius: 0 12px 12px 0; font-weight: 700; }
[data-testid="stHeading"] h3 { border-bottom: 3px solid rgba(37,99,235,.35); padding-bottom: 4px; font-weight: 600; display: inline-block; }

/* ===== tabel, expander, sidebar ===== */
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; border: 1px solid rgba(128,128,128,.25); box-shadow: 0 3px 10px rgba(0,0,0,.06); }
[data-testid="stExpander"] { border-radius: 12px; border: 1px solid rgba(37,99,235,.25); }
[data-testid="stSidebar"] { border-right: 1px solid rgba(128,128,128,.2); }
.side-title { font-weight: 700; font-size: 1.15rem; margin-bottom: 2px; }
.badge { display: inline-block; padding: 3px 10px; border-radius: 8px; font-size: .74rem; font-weight: 600;
        background: rgba(20,184,166,.16); color: #0f766e; margin: 2px 4px 2px 0; border: 1px solid rgba(20,184,166,.4); }
.card { border: 1px solid rgba(128,128,128,.28); border-radius: 16px; padding: 16px 20px; background: rgba(128,128,128,.06); margin: 6px 0 14px 0; }
.card h4 { margin: 0 0 6px 0; }
.foot { text-align: center; opacity: .7; font-size: .82rem; margin-top: 34px; padding-top: 14px; border-top: 1px dashed rgba(128,128,128,.4); }
.stButton button, .stDownloadButton button { border-radius: 12px; font-weight: 600; background: linear-gradient(120deg, #1d4ed8, #14b8a6); color: #fff; border: none; }
</style>
""", unsafe_allow_html=True)


def per_id(ts):
    """Periode berbahasa Indonesia, mis. Jan-21."""
    return f"{BLN[ts.month - 1]}-{str(ts.year)[2:]}"


def kpi(label, value, sub="", kelas="k1"):
    return f'<div class="kpi {kelas}"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>'

S = 12  # periode musiman
KANDIDAT = {  # (p, q, P, Q); d = 0 dan D = 1
    "M1": (0, 0, 0, 1),
    "M2": (1, 0, 0, 1),
    "M3": (0, 1, 0, 1),
    "M4": (1, 0, 1, 0),
    "M5": (0, 0, 1, 1),
}
KRITIS = {"1%": -3.58, "5%": -2.93, "10%": -2.60}  # MacKinnon (1996), model dengan konstanta
NAMA_PAR = ["β1 (X1)", "β2 (X2)", "β3 (X3)", "φ (AR)", "θ (MA)", "Φ (AR musiman)", "Θ (MA musiman)"]


def nama_model(spec, d=0, D=1):
    p, q, P, Q = spec
    return f"SARIMAX({p},{d},{q})({P},{D},{Q}){S}"


def idr(x, nd=2):
    """Angka berformat Indonesia (koma desimal)."""
    return f"{x:.{nd}f}".replace(".", ",")


def tampil(df, nd=2, **kw):
    """Tampilkan tabel dengan koma sebagai pemisah desimal."""
    st.dataframe(df.style.format(precision=nd, decimal=","), width="stretch", **kw)


def grafik(fig, **kw):
    fig.update_layout(separators=",.", margin=dict(t=55, b=10, l=10, r=10), colorway=PALET,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1), **kw)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,.22)", zeroline=False)
    st.plotly_chart(fig, width="stretch")


def sumbu_bulan(fig, tanggal, tiap=6):
    tv = list(tanggal[::tiap])
    fig.update_xaxes(tickvals=tv, ticktext=[per_id(pd.Timestamp(x)) for x in tv])


# ----------------------------------------------------------------------------
# DATA
# ----------------------------------------------------------------------------
@st.cache_data
def baca_data(file_bytes=None, nama=None):
    if file_bytes is None:
        df = pd.read_csv("data_curah_hujan.csv")
    elif nama.lower().endswith(".csv"):
        df = pd.read_csv(io.BytesIO(file_bytes))
    else:
        raw = pd.read_excel(io.BytesIO(file_bytes), header=None)
        pos = None
        for i in range(len(raw)):
            sel = [str(x).strip().split("\n")[0].split(" ")[0] if pd.notna(x) else "" for x in raw.iloc[i]]
            if "Tahun" in sel and "Bulan" in sel:
                pos = (i, sel)
                break
        if pos is None:
            raise ValueError("Baris judul (Tahun, Bulan, Y, X1, X2, X3) tidak ditemukan.")
        i, sel = pos
        nm = ["Tahun", "Bulan", "Y", "X1", "X2", "X3"]
        if all(n in sel for n in nm):
            idx = [sel.index(n) for n in nm]
        else:
            k = sel.index("Tahun")
            idx = list(range(k, k + 6))
        df = raw.iloc[i + 1:, idx].copy()
        df.columns = nm
        df["Tahun"] = df["Tahun"].ffill()
        df = df.apply(pd.to_numeric, errors="coerce")
        # ambil baris data yang berurutan saja (berhenti di baris pertama yang bukan data bulanan)
        valid = df["Bulan"].between(1, 12) & df[["Y", "X1", "X2", "X3"]].notna().all(axis=1)
        stop = int(np.argmax(~valid.values)) if (~valid).any() else len(df)
        df = df.iloc[:stop]
    df = df[["Tahun", "Bulan", "Y", "X1", "X2", "X3"]].astype(float).reset_index(drop=True)
    df["Tahun"] = df["Tahun"].astype(int)
    df["Bulan"] = df["Bulan"].astype(int)
    df["Periode"] = pd.to_datetime(dict(year=df["Tahun"], month=df["Bulan"], day=1))
    df["t"] = np.arange(1, len(df) + 1)
    return df


# ----------------------------------------------------------------------------
# FUNGSI STATISTIK
# ----------------------------------------------------------------------------
def diff_musiman(a):
    """Δ12 z(t) = z(t) - z(t-12); 12 nilai pertama = 0 (pra-sampel)."""
    a = np.asarray(a, float)
    out = np.zeros_like(a)
    out[S:] = a[S:] - a[:-S]
    return out


def uji_adf(x):
    """ADF: Δy(t) = α + γ·y(t-1) + δ·Δy(t-1) + e."""
    x = np.asarray(x, float)
    dy = np.diff(x)
    Yv = dy[1:]
    X = np.column_stack([np.ones(len(Yv)), x[1:-1], dy[:-1]])
    b, *_ = np.linalg.lstsq(X, Yv, rcond=None)
    res = Yv - X @ b
    s2 = res @ res / (len(Yv) - X.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return dict(n=len(Yv), gamma=b[1], se=se[1], t=b[1] / se[1], delta=b[2], alpha=b[0])


def acf(x, nlags):
    x = np.asarray(x, float)
    m = x.mean()
    den = np.sum((x - m) ** 2)
    return np.array([np.sum((x[:-k] - m) * (x[k:] - m)) / den for k in range(1, nlags + 1)])


def pacf_dl(r):
    """PACF dengan rekursi Durbin-Levinson."""
    K = len(r)
    phi = np.zeros((K + 1, K + 1))
    out = []
    for k in range(1, K + 1):
        if k == 1:
            phi[1, 1] = r[0]
        else:
            num = r[k - 1] - sum(phi[k - 1, j] * r[k - j - 1] for j in range(1, k))
            den = 1 - sum(phi[k - 1, j] * r[j - 1] for j in range(1, k))
            phi[k, k] = num / den
            for j in range(1, k):
                phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]
        out.append(phi[k, k])
    return np.array(out)


def ols_awal(DY, DX, N):
    """Regresi OLS tanpa konstanta pada data ter-differencing t=13..N (LINEST)."""
    y = np.asarray(DY[S:N], float)
    X = np.asarray(DX[S:N], float)
    b = np.linalg.solve(X.T @ X, X.T @ y)
    res = y - X @ b
    df = len(y) - 3
    s2 = res @ res / df
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    t = b / se
    p = 2 * stats.t.sf(np.abs(t), df)
    r2 = 1 - (res @ res) / (y @ y)
    return b, se, t, p, r2, df


# ----------------------------------------------------------------------------
# SARIMAX (CSS) - rumus sama dengan Excel
# ----------------------------------------------------------------------------
def galat(par, DY, DX, N):
    """u(t) dan e(t), t=1..N. par = [b1,b2,b3,phi,theta,Phi,Theta]."""
    b = np.asarray(par[:3])
    ph, th, Ph, Th = par[3:]
    u = np.zeros(N + 1)
    e = np.zeros(N + 1)
    for t in range(13, N + 1):
        u[t] = DY[t - 1] - DX[t - 1] @ b
    for t in range(13, N + 1):
        e[t] = (u[t] - ph * u[t - 1] - Ph * u[t - 12] + ph * Ph * u[t - 13]
                + th * e[t - 1] + Th * e[t - 12] - th * Th * e[t - 13])
    return u, e


def saring(z, par, N):
    """Seri z disaring dengan filter ARMA yang sama (untuk SE β)."""
    ph, th, Ph, Th = par[3:]
    f = np.zeros(N + 1)
    zz = np.zeros(N + 1)
    zz[1:] = z[:N]
    zz[:13] = 0
    for t in range(13, N + 1):
        f[t] = (zz[t] - ph * zz[t - 1] - Ph * zz[t - 12] + ph * Ph * zz[t - 13]
                + th * f[t - 1] + Th * f[t - 12] - th * Th * f[t - 13])
    return f


@st.cache_data(show_spinner=False)
def estimasi(DY, DX, N, spec, starts=10):
    """Meminimumkan SSE = Σ e(t)² (t=13..N)."""
    DY = np.asarray(DY)
    DX = np.asarray(DX)
    p, q, P, Q = spec
    aktif = [True, True, True, bool(p), bool(q), bool(P), bool(Q)]
    idx = [i for i in range(7) if aktif[i]]
    rng = np.random.default_rng(1)

    def f(z):
        par = np.zeros(7)
        par[idx] = z
        return np.sum(galat(par, DY, DX, N)[1][13:] ** 2)

    batas = [(None, None)] * 3 + [(-0.99, 0.99)] * 4
    best = None
    for _ in range(starts):
        x0 = np.zeros(7)
        x0[3:] = rng.uniform(-0.5, 0.5, 4)
        r1 = minimize(f, x0[idx], method="L-BFGS-B", bounds=[batas[i] for i in idx])
        r2 = minimize(f, r1.x, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-9, maxiter=20000))
        if best is None or r2.fun < best[0]:
            best = (r2.fun, r2.x)
    par = np.zeros(7)
    par[idx] = best[1]
    return par, best[0]


def ramal(par, DX_all, Y_all, N, total):
    """Ramalan t=N+1..total. Mengembalikan (Ŷ, û, β'ΔX)."""
    DX_all = np.asarray(DX_all)
    b = np.asarray(par[:3])
    ph, th, Ph, Th = par[3:]
    DY = diff_musiman(Y_all[:N])
    u, e = galat(par, DY, DX_all[:N], N)
    U = np.zeros(total + 1)
    E = np.zeros(total + 1)
    U[:N + 1] = u
    E[:N + 1] = e
    Yh = np.zeros(total + 1)
    Yh[1:N + 1] = Y_all[:N]
    bdx = np.zeros(total + 1)
    for t in range(N + 1, total + 1):
        bdx[t] = DX_all[t - 1] @ b
        U[t] = ph * U[t - 1] + Ph * U[t - 12] - ph * Ph * U[t - 13] - th * E[t - 1] - Th * E[t - 12] + th * Th * E[t - 13]
        Yh[t] = Yh[t - 12] + U[t] + bdx[t]
    return Yh[N + 1:], U[N + 1:], bdx[N + 1:]


# ----------------------------------------------------------------------------
# SIDEBAR + DATA
# ----------------------------------------------------------------------------
st.markdown("""
<div class="hero">
  <div class="kicker">Tugas Akhir · Peramalan Bisnis</div>
  <h1>Peramalan Curah Hujan Kota Surabaya<br>dengan Metode SARIMAX</h1>
  <p>Meramal curah hujan bulanan memakai pola musiman dan tiga variabel pendukung: kelembapan, suhu, dan kecepatan angin.
     Seluruh langkah sama dengan perhitungan manual di Excel.</p>
  <span class="chip">🌧️ Y: Curah hujan (mm)</span><span class="chip">💧 X1: Kelembapan (%)</span>
  <span class="chip">🌡️ X2: Suhu (°C)</span><span class="chip">🌬️ X3: Kecepatan angin (m/s)</span>
</div>
""", unsafe_allow_html=True)
ringkasan = st.container()

with st.sidebar:
    st.markdown('<div class="side-title">⚙️ Panel Kontrol</div>', unsafe_allow_html=True)
    st.markdown('<span class="badge">SARIMAX</span><span class="badge">CSS</span><span class="badge">BIC</span><span class="badge">Excel = Web</span>',
                unsafe_allow_html=True)
    st.divider()
    up = st.file_uploader("Unggah data (opsional, .xlsx / .csv)", type=["xlsx", "csv"])
    st.caption("Tanpa unggahan, dipakai data Surabaya 2021-2025 bawaan. Format: kolom Tahun, Bulan, Y, X1, X2, X3.")
    skenario = st.radio("Nilai X di tahun peramalan", ["Rata-rata bulanan historis", "Isi sendiri"], index=0)
    st.caption("Kriteria pemilihan model: BIC (sama dengan Excel).")
    st.divider()
    with st.expander("📘 Alur 5 tab"):
        st.markdown("1. **Data & ADF**: data dan uji stasioneritas\n2. **Differencing, ACF/PACF**: pola musiman dan kandidat model\n"
                    "3. **Estimasi & Seleksi**: parameter, AIC/BIC, diagnostik\n4. **Evaluasi Testing**: akurasi pada 2025\n5. **Peramalan Final**: ramalan 2026")
    st.caption("Dibuat dengan Streamlit · Python")

try:
    df = baca_data(up.getvalue() if up else None, up.name if up else None)
except Exception as err:
    st.error(f"Data tidak dapat dibaca: {err}")
    st.stop()
n_tot = len(df)
if n_tot < 36:
    st.error("Data minimal 36 bulan.")
    st.stop()
n_train = int(round(0.8 * n_tot))
n_test = n_tot - n_train
Y = df["Y"].values
X = df[["X1", "X2", "X3"]].values
DY = diff_musiman(Y)
DX = np.column_stack([diff_musiman(X[:, i]) for i in range(3)])
tr = df.iloc[:n_train]

tabs = st.tabs(["📊 1 · Data & ADF", "📈 2 · Differencing, ACF/PACF", "🧮 3 · Estimasi & Seleksi",
                "✅ 4 · Evaluasi Testing", "🔮 5 · Peramalan Final"])

# ============================================================================
# TAB 1 - DATA DAN UJI ADF
# ============================================================================
with tabs[0]:
    st.header("Langkah 1 · Data dan preprocessing")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Jumlah observasi (bulan)", n_tot)
    c2.metric("Data training", n_train)
    c3.metric("Data testing", n_test)
    c4.metric("Data kosong", int(df[["Y", "X1", "X2", "X3"]].isna().sum().sum()))
    c5.metric("Periode", f"{per_id(df['Periode'].iloc[0])} s/d {per_id(df['Periode'].iloc[-1])}")
    d = df[["t", "Tahun", "Bulan", "Periode", "Y", "X1", "X2", "X3"]].copy()
    d["Set"] = np.where(d["t"] <= n_train, "Training", "Testing")
    d["Periode"] = d["Periode"].map(per_id)
    d = d.rename(columns={"Y": "Y Curah Hujan (mm)", "X1": "X1 Kelembapan (%)", "X2": "X2 Suhu (°C)", "X3": "X3 Kec. Angin (m/s)"})
    tampil(d, 2, hide_index=True, height=300)
    fig = go.Figure(go.Scatter(x=df["Periode"], y=df["Y"], mode="lines+markers", name="Curah hujan",
                               line=dict(color="#2563eb", width=3, shape="spline"), marker=dict(size=6),
                               fill="tozeroy", fillcolor="rgba(37,99,235,.14)"))
    fig.add_vline(x=df["Periode"].iloc[n_train - 1], line_dash="dash", line_color="#f97316")
    fig.add_annotation(x=df["Periode"].iloc[n_train - 1], y=df["Y"].max(), text="training | testing", showarrow=False,
                       xanchor="left", font=dict(color="#f97316"))
    sumbu_bulan(fig, df["Periode"])
    grafik(fig, title="Curah hujan bulanan (Y)", height=340)
    piv = df.pivot_table(index="Tahun", columns="Bulan", values="Y")
    hm = go.Figure(go.Heatmap(z=piv.values, x=[BLN[b - 1] for b in piv.columns], y=[str(t) for t in piv.index],
                              colorscale="Blues", text=np.round(piv.values, 0), texttemplate="%{text:.0f}",
                              colorbar=dict(title="mm"), hovertemplate="%{y} %{x}: %{z:.1f} mm<extra></extra>"))
    hm.update_yaxes(autorange="reversed")
    grafik(hm, title="Peta panas curah hujan: musim hujan (biru tua) dan kemarau (biru muda)", height=300)

    st.header("Langkah 2 · Uji stasioneritas (ADF)")
    st.write(f"Regresi: Δy(t) = α + γ·y(t−1) + δ·Δy(t−1) + ε pada data training (t = 1–{n_train}). "
             "H0: ada akar unit (tidak stasioner). **H0 ditolak jika t-ADF < nilai kritis 5% (−2,93).**")
    adf = {v: uji_adf(tr[v].values) for v in ["Y", "X1", "X2", "X3"]}
    adf_tab = pd.DataFrame({
        "Komponen": ["n pengamatan regresi", "γ (koef. y(t-1))", "SE(γ)", "Statistik ADF = γ / SE(γ)", "δ (koef. Δy(t-1))",
                     "α (konstanta)", "Nilai kritis 1%", "Nilai kritis 5%", "Nilai kritis 10%", "Keputusan (α = 5%)"]})
    for v, r in adf.items():
        adf_tab[v] = [r["n"], r["gamma"], r["se"], r["t"], r["delta"], r["alpha"], KRITIS["1%"], KRITIS["5%"], KRITIS["10%"],
                      "Stasioner" if r["t"] < KRITIS["5%"] else "Tidak stasioner"]
    adf_tab = adf_tab.set_index("Komponen")
    adf_tab = adf_tab.apply(lambda col: [idr(x, 4) if isinstance(x, (float, np.floating)) else str(x) for x in col])
    st.dataframe(adf_tab, width="stretch")
    n_non = sum(r["t"] >= KRITIS["5%"] for r in adf.values())
    st.caption("Sumber nilai kritis: MacKinnon (1996), model dengan konstanta.")

# ============================================================================
# TAB 2 - DIFFERENCING, ACF/PACF, IDENTIFIKASI
# ============================================================================
nl = 13
w = DY[S:n_train]
r_lvl = acf(tr["Y"].values, nl)
r_dif = acf(w, nl)
p_dif = pacf_dl(r_dif)
bts_lvl = 1.96 / np.sqrt(n_train)
bts = 1.96 / np.sqrt(len(w))

with tabs[1]:
    st.header("Langkah 3 · Differencing musiman, ACF dan PACF")
    st.write("Rumus: **Δ12 z(t) = z(t) − z(t−12)**, diterapkan pada Y, X1, X2, X3 agar regresi SARIMAX konsisten.")
    dd = df[["t", "Periode", "Y", "X1", "X2", "X3"]].copy()
    dd["Periode"] = dd["Periode"].map(per_id)
    for i, v in enumerate(["Y", "X1", "X2", "X3"]):
        dd["Δ12 " + v] = np.where(df["t"] > S, DY if i == 0 else DX[:, i - 1], np.nan)
    tampil(dd, 2, hide_index=True, height=300)

    st.subheader("Tabel ACF dan PACF (data training)")
    tabel = pd.DataFrame({"Lag (k)": range(1, nl + 1), "ACF Y level": r_lvl, "ACF Δ12 Y": r_dif, "PACF Δ12 Y": p_dif,
                          "+Batas 95%": bts, "−Batas 95%": -bts})
    ca, cb = st.columns([1.2, 1.8])
    with ca:
        st.dataframe(tabel.style.format({c: (lambda x: idr(x, 4)) for c in tabel.columns[1:]} | {"Lag (k)": "{:d}"}),
                     hide_index=True, width="stretch", height=480)
        st.caption(f"Batas 95%: level ±{idr(bts_lvl, 4)} (n={n_train}); differencing ±{idr(bts, 4)} (n={len(w)})")
    with cb:
        f = go.Figure()
        f.add_bar(x=list(range(1, nl + 1)), y=r_lvl, name="ACF Y level", marker_color="#94a3b8")
        f.add_bar(x=list(range(1, nl + 1)), y=r_dif, name="ACF Δ12 Y",
                  marker_color=["#e11d48" if abs(v) > bts else "#2563eb" for v in r_dif])
        f.add_hline(y=bts, line_dash="dash", line_color="#e11d48")
        f.add_hline(y=-bts, line_dash="dash", line_color="#e11d48")
        grafik(f, title="ACF Y: level vs Δ12", height=240, barmode="group")
        f2 = go.Figure(go.Bar(x=list(range(1, nl + 1)), y=p_dif, name="PACF Δ12 Y",
                              marker_color=["#e11d48" if abs(v) > bts else "#14b8a6" for v in p_dif]))
        f2.add_hline(y=bts, line_dash="dash", line_color="#e11d48")
        f2.add_hline(y=-bts, line_dash="dash", line_color="#e11d48")
        grafik(f2, title="PACF Δ12 Y", height=240)

    st.header("Langkah 4 · Identifikasi model")
    st.subheader("A. Keputusan orde differencing")
    d_ord = 1 if n_non > 0 else 0
    musiman = abs(r_lvl[11]) > bts_lvl
    D_ord = 1 if musiman else 0
    keputusan = pd.DataFrame({
        "Komponen": ["Jumlah variabel tidak stasioner (ADF level, α=5%)", "d - differencing non-musiman", "ACF level Y pada lag 12",
                     "Batas signifikansi 95% (level)", "Pola musiman terdeteksi?", "D - differencing musiman", "s - periode musiman"],
        "Nilai": [str(n_non), str(d_ord), idr(r_lvl[11], 4), idr(bts_lvl, 4), "Ya" if musiman else "Tidak", str(D_ord), str(S)],
        "Dasar keputusan": ["Dari langkah ADF (tab 1): 0 berarti semua variabel stasioner pada level",
                            "d = 1 jika ada variabel tidak stasioner, selain itu 0", "Dari tabel ACF",
                            "±1,96/√n", "|ACF lag 12| > batas berarti ada musiman tahunan",
                            "D = 1 jika ada pola musiman", "Data bulanan, musiman tahunan"]})
    st.dataframe(keputusan, hide_index=True, width="stretch")

    st.subheader("B. Identifikasi orde p, q, P, Q dari ACF/PACF seri Δ12 Y")
    ident = pd.DataFrame({"Lag": range(1, nl + 1), "ACF Δ12 Y": r_dif, "Batas ±95%": bts,
                          "ACF signifikan?": np.where(np.abs(r_dif) > bts, "Ya", "Tidak"),
                          "PACF Δ12 Y": p_dif, "PACF signifikan?": np.where(np.abs(p_dif) > bts, "Ya", "Tidak")})
    st.dataframe(ident.style.format({"ACF Δ12 Y": lambda x: idr(x, 4), "Batas ±95%": lambda x: idr(x, 4), "PACF Δ12 Y": lambda x: idr(x, 4)}),
                 hide_index=True, width="stretch")
    st.markdown(
        "**Interpretasi:**\n"
        "1. Lag non-musiman 1-3 tidak signifikan pada ACF maupun PACF → p = 0 dan q = 0 sebagai model dasar; p = 1 atau q = 1 diuji sebagai variasi.\n"
        "2. Lag musiman 12 signifikan pada ACF (nilai negatif besar) → indikasi MA musiman Q = 1.\n"
        "3. PACF lag 12 juga signifikan → AR musiman P = 1 turut dijadikan kandidat.\n"
        "4. Kandidat dibandingkan dengan AIC/BIC (tab 3), bukan dipilih dari ACF/PACF saja.")

    st.subheader("C. Kandidat model SARIMAX(p,d,q)(P,D,Q)s")
    dasar = {"M1": "Dasar: hanya MA musiman (ACF lag 12 signifikan)", "M2": "M1 + AR non-musiman", "M3": "M1 + MA non-musiman",
             "M4": "AR non-musiman + AR musiman (PACF lag 12)", "M5": "AR musiman + MA musiman"}
    kt = pd.DataFrame([dict(Model=k, p=v[0], d=d_ord, q=v[1], P=v[2], D=D_ord, Q=v[3], s=S, Notasi=nama_model(v, d_ord, D_ord),
                            **{"Jml param ARMA": sum(v)}, **{"Dasar kandidat": dasar[k]}) for k, v in KANDIDAT.items()])
    st.dataframe(kt, hide_index=True, width="stretch")

# ----------------------------------------------------------------------------
# estimasi semua kandidat (training)
# ----------------------------------------------------------------------------
hasil = {}
with st.spinner("Mengestimasi kandidat model..."):
    for k, spec in KANDIDAT.items():
        par, sse = estimasi(DY[:n_train], DX[:n_train], n_train, spec)
        n_eff = n_train - S
        kk = 3 + sum(spec)
        ll = n_eff * np.log(sse / n_eff)
        hasil[k] = dict(par=par, sse=sse, n=n_eff, k=kk, s2=sse / n_eff, ll=ll, AIC=ll + 2 * kk,
                        AICc=ll + 2 * kk + 2 * kk * (kk + 1) / (n_eff - kk - 1), BIC=ll + kk * np.log(n_eff))
rank_aic = pd.Series({k: v["AIC"] for k, v in hasil.items()}).rank().astype(int)
rank_bic = pd.Series({k: v["BIC"] for k, v in hasil.items()}).rank().astype(int)
terpilih = min(hasil, key=lambda m: hasil[m]["BIC"])
spec_t = KANDIDAT[terpilih]
par_t = hasil[terpilih]["par"]
best_aic = min(hasil, key=lambda m: hasil[m]["AIC"])

# ============================================================================
# TAB 3 - ESTIMASI DAN SELEKSI
# ============================================================================
with tabs[2]:
    st.header("Langkah 5 · Estimasi parameter SARIMAX (X1, X2, X3 dan SARIMA)")
    st.write("Model: **Δ12 Y(t) = β1·Δ12 X1 + β2·Δ12 X2 + β3·Δ12 X3 + u(t)**, dengan u(t) mengikuti ARMA musiman: "
             "(1−φB)(1−ΦB¹²) u(t) = (1−θB)(1−ΘB¹²) e(t).")
    st.subheader("A. Estimasi awal koefisien regresi (OLS pada data ter-differencing, tanpa konstanta, t=13–%d)" % n_train)
    b0, se0, t0, p0, r20, df0 = ols_awal(DY, DX, n_train)
    ols = pd.DataFrame({"Variabel": ["X1 Kelembapan", "X2 Suhu", "X3 Kec. angin"], "Koefisien OLS (β)": b0, "SE": se0,
                        "t-hitung": t0, "p-value": p0, "Signifikan (α=5%)": np.where(p0 < 0.05, "Ya", "Tidak")})
    st.dataframe(ols.style.format({c: (lambda x: idr(x, 4)) for c in ["Koefisien OLS (β)", "SE", "t-hitung", "p-value"]}),
                 hide_index=True, width="stretch")
    st.caption(f"R² = {idr(r20, 4)} · derajat bebas (n−3) = {df0}. Hanya nilai awal: estimasi final β dan SARIMA dilakukan bersama-sama di bagian B.")

    st.subheader("B. Parameter terestimasi tiap kandidat (CSS: meminimumkan SSE dari e(t))")
    pt = pd.DataFrame({"Model": [nama_model(KANDIDAT[k]) for k in hasil]})
    for j, nmp in enumerate(["β1", "β2", "β3", "φ", "θ", "Φ", "Θ"]):
        pt[nmp] = [h["par"][j] for h in hasil.values()]
    pt["SSE"] = [h["sse"] for h in hasil.values()]
    pt["n"] = [h["n"] for h in hasil.values()]
    pt["σ² = SSE/n"] = [h["s2"] for h in hasil.values()]
    st.dataframe(pt.style.format({c: (lambda x: idr(x, 4)) for c in ["β1", "β2", "β3", "φ", "θ", "Φ", "Θ"]} |
                                 {"SSE": lambda x: idr(x, 2), "σ² = SSE/n": lambda x: idr(x, 2), "n": "{:d}"}),
                 hide_index=True, width="stretch")
    st.caption("Nilai 0 = parameter tidak dipakai pada model tersebut. Pada Excel, nilai ini dicari dengan Solver (minimisasi SSE).")

    with st.expander("C. Tabel perhitungan galat u(t) dan e(t) tiap kandidat (t = 1–%d)" % n_train):
        gt = pd.DataFrame({"t": range(1, n_train + 1), "Periode": df["Periode"].iloc[:n_train].map(per_id).values,
                           "Δ12 Y": DY[:n_train], "Δ12 X1": DX[:n_train, 0], "Δ12 X2": DX[:n_train, 1], "Δ12 X3": DX[:n_train, 2]})
        for k, h in hasil.items():
            u_, e_ = galat(h["par"], DY[:n_train], DX[:n_train], n_train)
            gt[f"u(t) {k}"] = u_[1:]
            gt[f"e(t) {k}"] = e_[1:]
        tampil(gt, 2, hide_index=True, height=300)
        st.caption("u(t) = Δ12Y − β'Δ12X;  e(t) = u(t) − φu(t−1) − Φu(t−12) + φΦu(t−13) + θe(t−1) + Θe(t−12) − θΘe(t−13). Nilai pra-sampel (t ≤ 12) = 0.")

    st.header("Langkah 6 · Seleksi model (AIC/BIC) dan diagnostik residual")
    st.subheader("A. Perbandingan kandidat model")
    sel = pd.DataFrame({"Model": [nama_model(KANDIDAT[k]) for k in hasil], "k": [h["k"] for h in hasil.values()],
                        "n": [h["n"] for h in hasil.values()], "SSE": [h["sse"] for h in hasil.values()],
                        "σ²": [h["s2"] for h in hasil.values()], "n·ln(SSE/n)": [h["ll"] for h in hasil.values()],
                        "AIC": [h["AIC"] for h in hasil.values()], "AICc": [h["AICc"] for h in hasil.values()],
                        "BIC": [h["BIC"] for h in hasil.values()], "Rank AIC": rank_aic.values, "Rank BIC": rank_bic.values})
    st.dataframe(sel.style.format({c: (lambda x: idr(x, 2)) for c in ["SSE", "σ²", "n·ln(SSE/n)", "AIC", "AICc", "BIC"]} |
                                  {"k": "{:d}", "n": "{:d}", "Rank AIC": "{:d}", "Rank BIC": "{:d}"}),
                 hide_index=True, width="stretch")
    selisih = hasil[terpilih]["AIC"] - hasil[best_aic]["AIC"]
    ringkas = pd.DataFrame({"Keterangan": ["Model terbaik menurut AIC", "Model terbaik menurut BIC", "Kriteria pemilihan",
                                           "Indeks model terpilih (urutan kandidat)", "MODEL TERPILIH",
                                           "Selisih AIC model terpilih dengan AIC terkecil"],
                            "Nilai": [nama_model(KANDIDAT[best_aic]), nama_model(spec_t), "BIC", str(list(hasil).index(terpilih) + 1),
                                      nama_model(spec_t), idr(selisih, 4)]})
    st.dataframe(ringkas, hide_index=True, width="stretch")
    st.success(f"Model terpilih (BIC terkecil): **{terpilih} – {nama_model(spec_t)}**. "
               "Selisih AIC < 2 berarti kedua model setara secara statistik, sehingga model yang lebih sederhana (BIC terkecil) dipilih.")

    st.subheader("B. Signifikansi parameter model terpilih")
    n_e = hasil[terpilih]["n"]
    k_t = hasil[terpilih]["k"]
    u_t, e_t = galat(par_t, DY[:n_train], DX[:n_train], n_train)
    ee = e_t[13:]
    Jm = np.column_stack([saring(DX[:n_train, i], par_t, n_train)[13:] for i in range(3)])
    bj = np.linalg.solve(Jm.T @ Jm, Jm.T @ ee)
    rj = ee - Jm @ bj
    se_beta = np.sqrt(np.diag(rj @ rj / (len(ee) - 3) * np.linalg.inv(Jm.T @ Jm)))
    baris = []
    for j in range(7):
        est = par_t[j]
        if j < 3:
            se_ = se_beta[j]
        elif est != 0:
            se_ = np.sqrt((1 - est ** 2) / n_e)
        else:
            baris.append([NAMA_PAR[j], est, "-", "-", "-", "tidak dipakai"])
            continue
        tt = est / se_
        pp = 2 * stats.t.sf(abs(tt), n_e - k_t)
        baris.append([NAMA_PAR[j], est, se_, tt, pp, "Ya" if pp < 0.05 else "Tidak"])
    sg = pd.DataFrame(baris, columns=["Parameter", "Estimasi", "SE", "t-hitung", "p-value", "Signifikan (α=5%)"])
    sg = sg.apply(lambda col: [idr(x, 4) if isinstance(x, (float, np.floating)) else str(x) for x in col])
    st.dataframe(sg, hide_index=True, width="stretch")
    st.caption("SE β dihitung dari regresi e(t) pada regresor tersaring (Gauss-Newton); SE parameter ARMA memakai pendekatan asimtotik √((1−ρ²)/n). Keduanya pendekatan.")

    st.subheader("C. Diagnostik residual e(t) model terpilih (t=13–%d)" % n_train)
    n_r = len(ee)
    mu, sd = ee.mean(), ee.std(ddof=1)
    t_mu = mu / (sd / np.sqrt(n_r))
    p_mu = 2 * stats.t.sf(abs(t_mu), n_r - 1)
    m2 = np.sum((ee - mu) ** 2) / n_r
    skew = np.sum((ee - mu) ** 3) / n_r / m2 ** 1.5
    kurt = np.sum((ee - mu) ** 4) / n_r / m2 ** 2
    jb = n_r / 6 * (skew ** 2 + (kurt - 3) ** 2 / 4)
    p_jb = stats.chi2.sf(jb, 2)
    dg = pd.DataFrame({"Statistik": ["n residual", "Rata-rata residual", "Simpangan baku", "t-hitung rata-rata = 0", "p-value (rata-rata = 0)",
                                     "Skewness (momen)", "Kurtosis (momen)", "Jarque-Bera = n/6·(S² + (K-3)²/4)", "p-value JB",
                                     "Kesimpulan rata-rata nol", "Kesimpulan normalitas"],
                       "Nilai": [str(n_r), idr(mu, 4), idr(sd, 4), idr(t_mu, 4), idr(p_mu, 4), idr(skew, 4), idr(kurt, 4), idr(jb, 4),
                                 idr(p_jb, 4), "Rata-rata residual = 0 (OK)" if p_mu > 0.05 else "Rata-rata residual ≠ 0",
                                 "Residual normal (OK)" if p_jb > 0.05 else "Residual tidak normal"]})
    st.dataframe(dg, hide_index=True, width="stretch")

    r_res = acf(ee, 12)
    Q = n_r * (n_r + 2) * np.cumsum(r_res ** 2 / (n_r - np.arange(1, 13)))
    n_arma = sum(spec_t)
    lb = pd.DataFrame({"Lag": range(1, 13), "ACF residual": r_res, "Batas ±95%": 1.96 / np.sqrt(n_r)})
    lb["Signifikan?"] = np.where(np.abs(lb["ACF residual"]) > lb["Batas ±95%"], "Ya", "Tidak")
    lb["r²/(n-k)"] = r_res ** 2 / (n_r - np.arange(1, 13))
    lb["Q Ljung-Box"] = Q
    lb["df"] = lb["Lag"] - n_arma
    pv = [stats.chi2.sf(q_, d_) if d_ > 0 else None for q_, d_ in zip(Q, lb["df"])]
    lb["p-value"] = ["-" if v is None else idr(v, 4) for v in pv]
    lb["Keputusan (α=5%)"] = ["-" if v is None else ("White noise (OK)" if v > 0.05 else "Ada autokorelasi") for v in pv]
    st.dataframe(lb.style.format({"ACF residual": lambda x: idr(x, 4), "Batas ±95%": lambda x: idr(x, 4),
                                  "r²/(n-k)": lambda x: idr(x, 6), "Q Ljung-Box": lambda x: idr(x, 4), "Lag": "{:d}", "df": "{:d}"}),
                 hide_index=True, width="stretch")
    p12 = pv[-1]
    if p12 is not None:
        st.write(("✅ Residual white noise: model layak dipakai." if p12 > 0.05 else "⚠️ Residual masih berautokorelasi.")
                 + f" (p-value Ljung-Box lag 12 = {idr(p12, 4)})")

# ============================================================================
# TAB 4 - EVALUASI TESTING
# ============================================================================
with tabs[3]:
    st.header("Langkah 7 · Evaluasi data testing")
    st.write(f"Peramalan {n_test} bulan ke depan dari akhir data training dengan **{nama_model(spec_t)}** dan nilai X aktual. "
             "Prediksi Y(t) = Y(t−12) + û(t) + β1·Δ12X1 + β2·Δ12X2 + β3·Δ12X3.")
    par_df = pd.DataFrame([par_t], columns=["β1", "β2", "β3", "φ", "θ", "Φ", "Θ"])
    st.dataframe(par_df.style.format(lambda x: idr(x, 6)), hide_index=True, width="stretch")
    Yh, Uh, Bh = ramal(par_t, DX, Y, n_train, n_tot)
    akt = Y[n_train:]
    naive = Y[n_train - S:n_tot - S]
    err = akt - Yh
    ev = pd.DataFrame({"t": range(n_train + 1, n_tot + 1), "Periode": df["Periode"].iloc[n_train:].map(per_id).values,
                       "X1": X[n_train:, 0], "X2": X[n_train:, 1], "X3": X[n_train:, 2],
                       "Δ12 X1": DX[n_train:, 0], "Δ12 X2": DX[n_train:, 1], "Δ12 X3": DX[n_train:, 2],
                       "β'Δ12X": Bh, "û(t)": Uh, "Y prediksi": Yh, "Y aktual": akt, "Error": err, "|Error|": np.abs(err),
                       "Error²": err ** 2, "APE": np.abs(err) / akt, "Naive musiman": naive, "Error naive²": (akt - naive) ** 2})
    m = dict(RMSE=float(np.sqrt(np.mean(err ** 2))), MAE=float(np.mean(np.abs(err))), MAPE=float(np.mean(np.abs(err) / akt)),
             RMSEn=float(np.sqrt(np.mean((akt - naive) ** 2))))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RMSE", f"{idr(m['RMSE'])} mm")
    c2.metric("MAE", f"{idr(m['MAE'])} mm")
    c3.metric("MAPE", f"{idr(m['MAPE'] * 100)} %")
    c4.metric("RMSE seasonal naive (pembanding)", f"{idr(m['RMSEn'])} mm")
    kat = "Sangat akurat" if m["MAPE"] < 0.1 else "Baik" if m["MAPE"] < 0.2 else "Cukup" if m["MAPE"] < 0.5 else "Kurang akurat"
    st.write(f"**Kategori MAPE:** {kat} · **Dibanding naive:** "
             + ("lebih baik dari naive musiman" if m["RMSE"] < m["RMSEn"] else "tidak lebih baik dari naive musiman"))
    st.dataframe(ev.style.format({c: (lambda x: idr(x, 2)) for c in ev.columns if c not in ("t", "Periode", "APE")} |
                                 {"APE": lambda x: idr(x * 100, 2) + " %", "t": "{:d}"}), hide_index=True, width="stretch")
    f = go.Figure()
    f.add_scatter(x=df["Periode"].iloc[n_train:], y=akt, name="Y aktual", mode="lines+markers",
                  line=dict(color="#2563eb", width=3), marker=dict(size=8))
    f.add_scatter(x=df["Periode"].iloc[n_train:], y=Yh, name="Y prediksi SARIMAX", mode="lines+markers",
                  line=dict(color="#f97316", width=3, dash="dot"), marker=dict(size=8, symbol="diamond"))
    f.add_scatter(x=df["Periode"].iloc[n_train:], y=naive, name="Naive musiman", mode="lines",
                  line=dict(color="#94a3b8", width=2, dash="dash"))
    sumbu_bulan(f, df["Periode"].iloc[n_train:], 1)
    grafik(f, title="Testing: aktual vs prediksi (mm)", height=370)
    fe = go.Figure(go.Bar(x=[per_id(t) for t in df["Periode"].iloc[n_train:]], y=err,
                          marker_color=["#14b8a6" if v >= 0 else "#e11d48" for v in err],
                          hovertemplate="%{x}: %{y:.1f} mm<extra></extra>"))
    grafik(fe, title="Error per bulan (aktual − prediksi): hijau = prediksi terlalu rendah, merah = terlalu tinggi", height=260)
    st.caption("RMSE = √(Σ Error² / n) · MAE = Σ|Error| / n · MAPE = Σ APE / n. "
               "Kategori MAPE: <10% sangat akurat, 10–20% baik, 20–50% cukup, >50% kurang akurat.")

# ============================================================================
# TAB 5 - PERAMALAN FINAL
# ============================================================================
with tabs[4]:
    st.header("Langkah 8 · Peramalan final 12 bulan ke depan")
    par_f, sse_f = estimasi(DY, DX, n_tot, spec_t)
    n_f = n_tot - S
    sigma = float(np.sqrt(sse_f / n_f))
    z = float(stats.norm.ppf(0.975))
    st.write(f"Model **{nama_model(spec_t)}** diestimasi ulang memakai seluruh {n_tot} data (estimasi ulang, hasil minimisasi SSE).")
    st.dataframe(pd.DataFrame([par_f], columns=["β1", "β2", "β3", "φ", "θ", "Φ", "Θ"]).style.format(lambda x: idr(x, 6)),
                 hide_index=True, width="stretch")
    ca, cb, cc, cd = st.columns(4)
    ca.metric("SSE (t=13–%d)" % n_tot, idr(sse_f))
    cb.metric("n residual", n_f)
    cc.metric("σ² = SSE / n", idr(sse_f / n_f))
    cd.metric("σ (simpangan baku galat)", idr(sigma))

    awal = df["Periode"].iloc[-1]
    per_f = pd.date_range(awal + pd.offsets.MonthBegin(1), periods=12, freq="MS")
    rata = df.groupby("Bulan")[["X1", "X2", "X3"]].mean()
    Xf = pd.DataFrame(rata.loc[per_f.month].values, columns=["X1", "X2", "X3"])
    Xf.insert(0, "Periode", [per_id(x) for x in per_f])
    if skenario == "Isi sendiri":
        st.write("Ubah nilai X di tabel berikut (klik sel untuk mengedit):")
        Xf = st.data_editor(Xf, hide_index=True, width="stretch", disabled=["Periode"])
    else:
        st.write("Nilai X tahun depan = rata-rata bulanan 2021–2025 (asumsi skenario, sama dengan AVERAGEIF di Excel).")
    X_all = np.vstack([X, Xf[["X1", "X2", "X3"]].values.astype(float)])
    DX_all = np.column_stack([diff_musiman(X_all[:, i]) for i in range(3)])
    Y_r, U_r, B_r = ramal(par_f, DX_all, Y, n_tot, n_tot + 12)
    ph, th = par_f[3], par_f[4]
    psi = [1.0]
    for j in range(1, 12):
        psi.append((-th if j == 1 else 0) + ph * psi[-1])
    se = sigma * np.sqrt(np.cumsum(np.square(psi)))
    fin = pd.DataFrame({"t": range(n_tot + 1, n_tot + 13), "Periode": [per_id(x) for x in per_f],
                        "X1": Xf["X1"].values, "X2": Xf["X2"].values, "X3": Xf["X3"].values,
                        "Δ12 X1": DX_all[n_tot:, 0], "Δ12 X2": DX_all[n_tot:, 1], "Δ12 X3": DX_all[n_tot:, 2],
                        "β'Δ12X": B_r, "û(t)": U_r, "Ramalan Y (mm)": Y_r, "SE ramalan": se,
                        "Batas bawah 95%": np.maximum(0, Y_r - z * se), "Batas atas 95%": Y_r + z * se})
    st.dataframe(fin.style.format({c: (lambda x: idr(x, 2)) for c in fin.columns if c not in ("t", "Periode")} | {"t": "{:d}"}),
                 hide_index=True, width="stretch")
    st.caption("Ramalan Y(t) = Y(t−12) + û(t) + β'Δ12X. Selang prediksi = Ŷ ± 1,96·SE; batas bawah dibatasi ≥ 0 karena hujan tidak negatif. "
               "Untuk model tanpa AR/MA non-musiman, SE sama dengan σ pada semua bulan.")
    f = go.Figure()
    f.add_scatter(x=df["Periode"], y=df["Y"], name="Aktual", mode="lines", line=dict(color="#2563eb", width=3, shape="spline"))
    f.add_scatter(x=per_f, y=fin["Batas atas 95%"], name="Batas atas 95%", line=dict(width=0), showlegend=False, hoverinfo="skip")
    f.add_scatter(x=per_f, y=fin["Batas bawah 95%"], name="Selang prediksi 95%", line=dict(width=0),
                  fill="tonexty", fillcolor="rgba(249,115,22,.20)")
    f.add_scatter(x=per_f, y=Y_r, name="Ramalan", mode="lines+markers", line=dict(color="#f97316", width=3.5),
                  marker=dict(size=8, symbol="diamond"))
    sumbu_bulan(f, list(df["Periode"]) + list(per_f), 6)
    grafik(f, title="Curah hujan aktual dan ramalan 12 bulan ke depan (mm)", height=420)
    akt_lalu = Y[-12:]
    fb = go.Figure()
    fb.add_bar(x=BLN_PANJANG[0:0] or [per_id(x)[:3] for x in per_f], y=akt_lalu, name="Aktual 12 bulan terakhir", marker_color="#94a3b8")
    fb.add_bar(x=[per_id(x)[:3] for x in per_f], y=Y_r, name="Ramalan", marker_color="#f97316",
               error_y=dict(type="data", array=z * se, color="#475569", thickness=1.4))
    grafik(fb, title="Perbandingan per bulan: aktual 12 bulan terakhir vs ramalan (garis = selang 95%)", height=340, barmode="group")

    i_max, i_min = int(np.argmax(Y_r)), int(np.argmin(Y_r))
    st.markdown(
        f'''<div class="card"><h4>📝 Kesimpulan otomatis</h4>
        <ul>
        <li>Bulan <b>terbasah</b>: <b>{BLN_PANJANG[per_f[i_max].month - 1]}</b> dengan ramalan <b>{idr(Y_r[i_max], 1)} mm</b>.</li>
        <li>Bulan <b>terkering</b>: <b>{BLN_PANJANG[per_f[i_min].month - 1]}</b> dengan ramalan <b>{idr(Y_r[i_min], 1)} mm</b>.</li>
        <li>Total curah hujan 12 bulan ke depan: <b>{idr(Y_r.sum(), 1)} mm</b> (12 bulan terakhir aktual: {idr(akt_lalu.sum(), 1)} mm,
            selisih {idr((Y_r.sum() / akt_lalu.sum() - 1) * 100, 1)} %).</li>
        <li>Model: <b>{nama_model(spec_t)}</b> · σ = {idr(sigma)} mm · MAPE testing = {idr(m["MAPE"] * 100, 1)} %.</li>
        </ul></div>''', unsafe_allow_html=True)
    st.download_button("⬇️ Unduh hasil ramalan (CSV)", fin.round(2).to_csv(index=False, decimal=",", sep=";").encode("utf-8"),
                       file_name="ramalan_curah_hujan.csv", mime="text/csv")

with ringkasan:
    c = st.columns(5)
    c[0].markdown(kpi("Model terpilih", nama_model(spec_t), f"{terpilih} · BIC terkecil", "k1"), unsafe_allow_html=True)
    c[1].markdown(kpi("RMSE testing", f"{idr(m['RMSE'])} mm", f"naive musiman: {idr(m['RMSEn'])} mm", "k2"), unsafe_allow_html=True)
    c[2].markdown(kpi("MAPE testing", f"{idr(m['MAPE'] * 100)} %", kat, "k3"), unsafe_allow_html=True)
    c[3].markdown(kpi("Bulan terbasah", BLN_PANJANG[per_f[i_max].month - 1], f"ramalan {idr(Y_r[i_max], 1)} mm", "k4"), unsafe_allow_html=True)
    c[4].markdown(kpi("Data", f"{n_tot} bulan", f"training {n_train} · testing {n_test}", "k5"), unsafe_allow_html=True)

st.markdown('<div class="foot">🌧️ Peramalan Curah Hujan Kota Surabaya · SARIMAX · Tugas Akhir Peramalan Bisnis</div>', unsafe_allow_html=True)
