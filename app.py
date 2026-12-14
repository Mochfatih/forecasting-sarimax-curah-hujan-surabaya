import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import minimize
from scipy import stats
import plotly.graph_objects as go
import plotly.express as px

# ==============================================================================
# 1. KONFIGURASI HALAMAN & CUSTOM STYLING (ADAPTIF LIGHT & DARK MODE)
# ==============================================================================
st.set_page_config(
    page_title="Peramalan Curah Hujan Surabaya — SARIMAX",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Header Banner */
    .hero-box {
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.12) 0%, rgba(37, 99, 235, 0.06) 100%);
        border-left: 5px solid #0284c7;
        padding: 1.1rem 1.4rem;
        border-radius: 0.6rem;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.92rem;
        opacity: 0.85;
        margin: 0;
    }
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 18px;
        border-radius: 6px 6px 0 0;
        font-weight: 600;
    }
    /* Metric card polish */
    [data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
        font-weight: 700 !important;
    }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# 2. DATASET DEFAULT SURABAYA (2021-2025) & PARSER UPLOAD OPSIONAL
# ==============================================================================
@st.cache_data
def load_default_data():
    raw_data = [
        (2021, 1, 463.64, 89.87, 25.22, 2.14), (2021, 2, 503.54, 91.15, 25.02, 2.88),
        (2021, 3, 317.96, 87.72, 25.50, 1.80), (2021, 4, 101.51, 84.58, 25.92, 2.06),
        (2021, 5, 56.02, 83.01, 26.43, 2.12),  (2021, 6, 136.23, 81.71, 26.27, 1.94),
        (2021, 7, 9.31, 74.93, 25.80, 2.71),   (2021, 8, 8.96, 64.80, 27.89, 3.05),
        (2021, 9, 72.57, 65.39, 28.13, 3.02),  (2021, 10, 35.91, 63.55, 28.97, 2.14),
        (2021, 11, 308.93, 80.09, 26.73, 1.72),(2021, 12, 427.71, 86.18, 25.98, 1.85),
        (2022, 1, 321.27, 87.92, 25.41, 2.34), (2022, 2, 307.89, 88.74, 25.33, 2.27),
        (2022, 3, 347.24, 87.89, 25.89, 1.72), (2022, 4, 163.74, 84.62, 26.32, 1.46),
        (2022, 5, 267.71, 87.32, 26.19, 1.92), (2022, 6, 149.72, 86.07, 25.49, 2.00),
        (2022, 7, 82.95, 84.68, 24.87, 2.52),  (2022, 8, 22.76, 76.80, 26.06, 2.54),
        (2022, 9, 84.79, 65.52, 28.28, 2.45),  (2022, 10, 244.71, 82.14, 26.26, 1.95),
        (2022, 11, 297.09, 86.38, 25.83, 1.62),(2022, 12, 232.21, 86.29, 25.80, 2.19),
        (2023, 1, 314.89, 86.93, 25.40, 2.28), (2023, 2, 486.24, 90.45, 24.97, 2.91),
        (2023, 3, 204.25, 86.50, 25.76, 1.69), (2023, 4, 284.23, 85.99, 26.14, 1.67),
        (2023, 5, 60.94, 84.59, 25.78, 2.22),  (2023, 6, 12.01, 79.37, 26.25, 2.14),
        (2023, 7, 54.15, 73.70, 26.09, 2.70),  (2023, 8, 1.64, 60.95, 27.60, 3.04),
        (2023, 9, 0.93, 54.50, 28.77, 3.27),   (2023, 10, 1.68, 50.86, 30.82, 2.93),
        (2023, 11, 71.82, 62.41, 30.14, 1.99), (2023, 12, 886.69, 83.39, 27.13, 1.47),
        (2024, 1, 301.39, 86.83, 26.55, 2.01), (2024, 2, 407.51, 88.77, 26.45, 1.76),
        (2024, 3, 145.74, 88.33, 26.59, 2.22), (2024, 4, 276.02, 87.17, 27.06, 1.82),
        (2024, 5, 10.60, 82.79, 26.78, 2.43),  (2024, 6, 71.25, 78.54, 26.84, 2.26),
        (2024, 7, 25.74, 70.19, 26.67, 2.64),  (2024, 8, 2.59, 59.17, 28.16, 3.12),
        (2024, 9, 44.79, 59.97, 29.35, 2.43),  (2024, 10, 25.95, 56.91, 30.63, 2.48),
        (2024, 11, 199.82, 75.21, 28.36, 1.93),(2024, 12, 421.38, 87.91, 26.11, 2.29),
        (2025, 1, 436.08, 88.68, 25.69, 2.07), (2025, 2, 298.21, 89.85, 25.52, 2.42),
        (2025, 3, 328.96, 88.39, 26.02, 2.14), (2025, 4, 256.29, 84.86, 26.18, 1.56),
        (2025, 5, 316.11, 87.78, 26.18, 1.98), (2025, 6, 40.10, 85.11, 25.68, 2.40),
        (2025, 7, 24.53, 80.14, 25.36, 2.68),  (2025, 8, 35.79, 69.96, 27.06, 2.64),
        (2025, 9, 20.10, 62.71, 28.76, 2.90),  (2025, 10, 80.41, 63.98, 29.32, 2.33),
        (2025, 11, 432.94, 84.20, 26.23, 1.79),(2025, 12, 340.16, 86.11, 26.08, 1.83),
    ]
    df = pd.DataFrame(raw_data, columns=["Tahun", "Bulan", "Y", "X1", "X2", "X3"])
    df["t"] = np.arange(1, len(df) + 1)
    df["Periode"] = pd.to_datetime(
        df["Tahun"].astype(str) + "-" + df["Bulan"].astype(str).str.zfill(2) + "-01"
    )
    return df


def parse_uploaded_file(uploaded_file):
    if uploaded_file.name.lower().endswith(".csv"):
        df_raw = pd.read_csv(uploaded_file)
    else:
        xls = pd.ExcelFile(uploaded_file)
        df_check = pd.read_excel(xls, sheet_name=0, header=None)
        header_rows = df_check.index[
            df_check.apply(lambda r: r.astype(str).str.strip().eq("Tahun").any(), axis=1)
        ].tolist()
        if header_rows:
            h_idx = header_rows[0]
            df_raw = pd.read_excel(xls, sheet_name=0, skiprows=h_idx + 1, header=None)
            header_vals = df_check.iloc[h_idx].astype(str).str.strip().tolist()
            col_start = header_vals.index("Tahun")
            df_raw = df_raw.iloc[:, col_start:col_start + 6].copy()
            df_raw.columns = ["Tahun", "Bulan", "Y", "X1", "X2", "X3"]
        else:
            df_raw = pd.read_excel(xls, sheet_name=0)

    req_cols = ["Tahun", "Bulan", "Y", "X1", "X2", "X3"]
    if not all(c in df_raw.columns for c in req_cols):
        raise ValueError("Kolom wajib tidak lengkap (harus ada: Tahun, Bulan, Y, X1, X2, X3).")

    df = df_raw[req_cols].copy()
    df["Tahun"] = df["Tahun"].ffill()
    df = df.dropna(subset=req_cols).reset_index(drop=True)
    df["Tahun"] = df["Tahun"].astype(int)
    df["Bulan"] = df["Bulan"].astype(int)
    for col in ["Y", "X1", "X2", "X3"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna().reset_index(drop=True)
    df["t"] = np.arange(1, len(df) + 1)
    df["Periode"] = pd.to_datetime(
        df["Tahun"].astype(str) + "-" + df["Bulan"].astype(str).str.zfill(2) + "-01"
    )
    return df


# ==============================================================================
# 3. ENGINE KOMPUTASI SARIMAX (SESUAI PERHITUNGAN MANUAL EXCEL)
# ==============================================================================
def uji_adf_manual(series, n_train):
    y = np.asarray(series[:n_train], dtype=float)
    dy = np.diff(y)
    dy_lag1 = dy[:-1]
    y_lag1 = y[1:-1]
    target = dy[1:]

    X_mat = np.column_stack([np.ones(len(target)), y_lag1, dy_lag1])
    beta, _, _, _ = np.linalg.lstsq(X_mat, target, rcond=None)
    resid = target - X_mat @ beta
    s2 = np.sum(resid ** 2) / (len(target) - 3)
    se_gamma = np.sqrt((s2 * np.linalg.inv(X_mat.T @ X_mat))[1, 1])
    t_stat = beta[1] / se_gamma
    return {
        "n Regresi": len(target),
        "γ (Koef y_t-1)": round(beta[1], 6),
        "SE(γ)": round(se_gamma, 6),
        "Statistik ADF": round(t_stat, 6),
        "Nilai Kritis 5%": -2.93,
        "Keputusan (α=5%)": "✅ Stasioner" if t_stat < -2.93 else "⚠️ Tidak Stasioner"
    }


def hitung_acf_pacf(x, max_lag=12):
    x_mean = np.mean(x)
    denom = np.sum((x - x_mean) ** 2)
    r = np.array([1.0] + [
        np.sum((x[:-k] - x_mean) * (x[k:] - x_mean)) / denom
        for k in range(1, max_lag + 1)
    ])
    phi = np.zeros((max_lag + 1, max_lag + 1))
    pacf_vals = [1.0]
    for k in range(1, max_lag + 1):
        if k == 1:
            phi[1, 1] = r[1]
        else:
            num = r[k] - sum(phi[k - 1, j] * r[k - j] for j in range(1, k))
            den = 1.0 - sum(phi[k - 1, j] * r[j] for j in range(1, k))
            phi[k, k] = num / den
            for j in range(1, k):
                phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]
        pacf_vals.append(phi[k, k])
    return r[1:], np.array(pacf_vals)[1:]


def estimasi_sarimax_css(Y_series, X_mat, p=0, d=0, q=0, P=0, D=1, Q=1, s=12):
    dY = Y_series.copy()
    dX = X_mat.copy()
    if D == 1:
        dY = dY[s:] - dY[:-s]
        dX = dX[s:] - dX[:-s]
    if d == 1:
        dY = dY[1:] - dY[:-1]
        dX = dX[1:] - dX[:-1]

    m = len(dY)
    b_init, _, _, _ = np.linalg.lstsq(dX, dY, rcond=None)

    def rekursi_galat(params):
        b1, b2, b3 = params[0], params[1], params[2]
        idx = 3
        phi = params[idx] if p == 1 else 0.0; idx += p
        theta = params[idx] if q == 1 else 0.0; idx += q
        Phi = params[idx] if P == 1 else 0.0; idx += P
        Theta = params[idx] if Q == 1 else 0.0

        u = dY - (b1 * dX[:, 0] + b2 * dX[:, 1] + b3 * dX[:, 2])
        e = np.zeros(m)
        for t in range(m):
            u_1 = u[t - 1] if t >= 1 else 0.0
            u_12 = u[t - s] if t >= s else 0.0
            u_13 = u[t - s - 1] if t >= s + 1 else 0.0
            e_1 = e[t - 1] if t >= 1 else 0.0
            e_12 = e[t - s] if t >= s else 0.0
            e_13 = e[t - s - 1] if t >= s + 1 else 0.0

            ar = phi * u_1 + Phi * u_12 - (phi * Phi) * u_13
            ma = -theta * e_1 - Theta * e_12 + (theta * Theta) * e_13
            e[t] = u[t] - ar - ma
        return e, u

    init = list(b_init) + [0.0] * (p + q + P) + ([0.5] if Q == 1 else [])
    bounds = [(None, None)] * 3 + [(-0.99, 0.99)] * (p + q + P + Q)
    opt = minimize(lambda prm: np.sum(rekursi_galat(prm)[0] ** 2), init, method="L-BFGS-B", bounds=bounds).x
    e, u = rekursi_galat(opt)
    sse = float(np.sum(e ** 2))
    sigma2 = sse / m
    k = len(opt)
    aic = m * np.log(sigma2) + 2 * k
    aicc = aic + (2 * k * (k + 1)) / max(1, (m - k - 1))
    bic = m * np.log(sigma2) + k * np.log(m)

    idx = 3
    phi = opt[idx] if p == 1 else 0.0; idx += p
    theta = opt[idx] if q == 1 else 0.0; idx += q
    Phi = opt[idx] if P == 1 else 0.0; idx += P
    Theta = opt[idx] if Q == 1 else 0.0

    return {
        "beta": opt[:3], "phi": phi, "theta": theta, "Phi": Phi, "Theta": Theta,
        "SSE": sse, "n": m, "k": k, "sigma2": sigma2, "sigma": np.sqrt(sigma2),
        "AIC": aic, "AICc": aicc, "BIC": bic, "u": u, "e": e
    }


def ramal_h_bulan(Y_hist, X_hist, X_fut, model_res, horizon=12, s=12):
    b1, b2, b3 = model_res["beta"]
    phi, theta, Phi, Theta = model_res["phi"], model_res["theta"], model_res["Phi"], model_res["Theta"]
    sigma = model_res["sigma"]

    u_list = list(model_res["u"])
    e_list = list(model_res["e"])
    Y_ext = list(Y_hist)
    X_ext = list(X_hist)

    preds, lower_95, upper_95 = [], [], []
    psi_sq_cum = 0.0
    z_95 = 1.959964

    for h in range(1, horizon + 1):
        t_idx = len(Y_ext)
        dx1 = X_fut[h - 1, 0] - X_ext[t_idx - s][0]
        dx2 = X_fut[h - 1, 1] - X_ext[t_idx - s][1]
        dx3 = X_fut[h - 1, 2] - X_ext[t_idx - s][2]
        reg_part = b1 * dx1 + b2 * dx2 + b3 * dx3

        u_1 = u_list[-1]
        u_12 = u_list[-s]
        u_13 = u_list[-s - 1]
        e_1 = e_list[-1]
        e_12 = e_list[-s]
        e_13 = e_list[-s - 1]

        u_hat = (phi * u_1 + Phi * u_12 - (phi * Phi) * u_13
                 - theta * e_1 - Theta * e_12 + (theta * Theta) * e_13)
        y_hat = max(0.0, Y_ext[t_idx - s] + reg_part + u_hat)

        psi_h = 1.0 if h == 1 else (phi ** (h - 1) if phi != 0 else 0.0)
        psi_sq_cum += psi_h ** 2
        se_h = sigma * np.sqrt(psi_sq_cum)

        preds.append(y_hat)
        lower_95.append(max(0.0, y_hat - z_95 * se_h))
        upper_95.append(y_hat + z_95 * se_h)

        u_list.append(u_hat)
        e_list.append(0.0)
        Y_ext.append(y_hat)
        X_ext.append(X_fut[h - 1])

    return np.array(preds), np.array(lower_95), np.array(upper_95)


# ==============================================================================
# HELPER GRAFIK KORELOGRAM LOLLIPOP (STEM + DOT)
# ==============================================================================
def buat_korelogram(lags, vals, batas, judul, warna="#0284c7"):
    fig = go.Figure()
    # Pita batas signifikansi 95%
    fig.add_hrect(y0=-batas, y1=batas, fillcolor="rgba(239, 68, 68, 0.08)", line_width=0)
    fig.add_hline(y=batas, line_dash="dash", line_color="#ef4444", line_width=1.2,
                  annotation_text=f"+{batas:.2f}", annotation_position="top right")
    fig.add_hline(y=-batas, line_dash="dash", line_color="#ef4444", line_width=1.2,
                  annotation_text=f"-{batas:.2f}", annotation_position="bottom right")
    fig.add_hline(y=0, line_color="rgba(148, 163, 184, 0.5)", line_width=1)

    # Garis vertikal (Stem)
    for lag, val in zip(lags, vals):
        fig.add_trace(go.Scatter(
            x=[lag, lag], y=[0, val], mode="lines",
            line=dict(color=warna, width=2.5), showlegend=False, hoverinfo="skip"
        ))

    # Titik puncak (Marker)
    sig_colors = ["#ef4444" if abs(v) > batas else warna for v in vals]
    fig.add_trace(go.Scatter(
        x=lags, y=vals, mode="markers",
        marker=dict(size=9, color=sig_colors, line=dict(width=1.5, color="white")),
        name=judul,
        hovertemplate="Lag %{x}: <b>%{y:.4f}</b><extra></extra>"
    ))

    fig.update_layout(
        title=dict(text=judul, font=dict(size=14)),
        height=310,
        margin=dict(l=15, r=15, t=42, b=20),
        xaxis=dict(title="Lag (Bulan)", tickmode="linear", dtick=1, showgrid=False),
        yaxis=dict(title="Koefisien", range=[-1.05, 1.05], zeroline=False),
        showlegend=False
    )
    return fig


# ==============================================================================
# 4. SIDEBAR RINGKAS & DINAMIS
# ==============================================================================
with st.sidebar:
    st.markdown("### ⚙️ Panel Kontrol SARIMAX")

    uploaded_file = st.file_uploader(
        "📂 Unggah Dataset (Opsional)",
        type=["xlsx", "csv"],
        help="Biarkan kosong untuk memakai dataset Surabaya 2021–2025. Kolom wajib: Tahun, Bulan, Y, X1, X2, X3"
    )

    if uploaded_file is not None:
        try:
            df = parse_uploaded_file(uploaded_file)
            dataset_info = f"File unggahan: {uploaded_file.name}"
        except Exception as e:
            st.error(f"Format file tidak sesuai ({e}). Menggunakan data bawaan.")
            df = load_default_data()
            dataset_info = "Dataset bawaan: Surabaya (2021–2025)"
    else:
        df = load_default_data()
        dataset_info = "Dataset bawaan: Surabaya (2021–2025)"

    st.divider()

    st.markdown("**1. Pembagian & Orde Model**")
    train_pct = st.slider("Proporsi Data Training (%)", 60, 90, 80, 5)
    kriteria_model = st.selectbox(
        "Kriteria Pemilihan Model",
        ["Otomatis (BIC Terkecil)", "Otomatis (AIC Terkecil)", "Atur Orde Manual"]
    )

    if kriteria_model == "Atur Orde Manual":
        col_o1, col_o2 = st.columns(2)
        with col_o1:
            p_in = st.number_input("AR (p)", 0, 1, 0)
            d_in = st.number_input("Diff (d)", 0, 1, 0)
            q_in = st.number_input("MA (q)", 0, 1, 0)
        with col_o2:
            P_in = st.number_input("SAR (P)", 0, 1, 0)
            D_in = st.number_input("SDiff (D)", 1, 1, 1)
            Q_in = st.number_input("SMA (Q)", 0, 1, 1)

    st.divider()

    st.markdown("**2. Skenario Iklim (Variabel X)**")
    mode_x = st.radio(
        "Asumsi X₁, X₂, X₃ Tahun Peramalan",
        ["Rata-rata Bulanan Historis", "Simulasi Perubahan Iklim (±)"]
    )

    hist_monthly = df.groupby("Bulan")[["X1", "X2", "X3"]].mean().reset_index()
    nama_bulan = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agt", "Sep", "Okt", "Nov", "Des"]
    hist_monthly["Bulan"] = hist_monthly["Bulan"].apply(lambda b: nama_bulan[b - 1])

    if mode_x == "Rata-rata Bulanan Historis":
        X_fut_df = hist_monthly.round(3)
    else:
        dx1_in = st.slider("Δ Kelembapan X₁ (%)", -15.0, 15.0, 0.0, 0.5)
        dx2_in = st.slider("Δ Suhu Udara X₂ (°C)", -3.0, 3.0, 0.0, 0.1)
        dx3_in = st.slider("Δ Kec. Angin X₃ (m/s)", -1.5, 1.5, 0.0, 0.1)

        X_fut_df = hist_monthly.copy()
        X_fut_df["X1"] = np.clip(X_fut_df["X1"] + dx1_in, 0, 100).round(3)
        X_fut_df["X2"] = (X_fut_df["X2"] + dx2_in).round(3)
        X_fut_df["X3"] = np.maximum(0.1, X_fut_df["X3"] + dx3_in).round(3)


# ==============================================================================
# 5. EKSEKUSI KOMPUTASI SARIMAX
# ==============================================================================
n_total = len(df)
n_train = int(round((train_pct / 100.0) * n_total))
s = 12

df["Set"] = np.where(df["t"] <= n_train, "Training", "Testing")
for col in ["Y", "X1", "X2", "X3"]:
    df[f"d12_{col}"] = df[col] - df[col].shift(s)

Y_all = df["Y"].values
X_all = df[["X1", "X2", "X3"]].values
Y_train, X_train = Y_all[:n_train], X_all[:n_train]
Y_test, X_test = Y_all[n_train:], X_all[n_train:]

kandidat_models = [
    ("SARIMAX(0,0,0)(0,1,1)12", (0, 0, 0, 0, 1, 1)),
    ("SARIMAX(1,0,0)(0,1,1)12", (1, 0, 0, 0, 1, 1)),
    ("SARIMAX(0,0,1)(0,1,1)12", (0, 0, 1, 0, 1, 1)),
    ("SARIMAX(1,0,0)(1,1,0)12", (1, 0, 0, 1, 1, 0)),
    ("SARIMAX(0,0,0)(1,1,1)12", (0, 0, 0, 1, 1, 1)),
]

rows_kand = []
fit_store = {}
for nama_m, orde in kandidat_models:
    res_m = estimasi_sarimax_css(Y_train, X_train, *orde, s=s)
    fit_store[nama_m] = (orde, res_m)
    rows_kand.append({
        "Model": nama_m,
        "k": res_m["k"],
        "β1 (X1)": round(res_m["beta"][0], 4),
        "β2 (X2)": round(res_m["beta"][1], 4),
        "β3 (X3)": round(res_m["beta"][2], 4),
        "φ": round(res_m["phi"], 4),
        "θ": round(res_m["theta"], 4),
        "Φ": round(res_m["Phi"], 4),
        "Θ": round(res_m["Theta"], 4),
        "SSE": round(res_m["SSE"], 2),
        "AIC": round(res_m["AIC"], 4),
        "BIC": round(res_m["BIC"], 4)
    })

df_seleksi = pd.DataFrame(rows_kand)
df_seleksi["Rank AIC"] = df_seleksi["AIC"].rank().astype(int)
df_seleksi["Rank BIC"] = df_seleksi["BIC"].rank().astype(int)

if kriteria_model == "Otomatis (BIC Terkecil)":
    model_aktif_nama = df_seleksi.loc[df_seleksi["BIC"].idxmin(), "Model"]
    orde_aktif, fit_train_aktif = fit_store[model_aktif_nama]
elif kriteria_model == "Otomatis (AIC Terkecil)":
    model_aktif_nama = df_seleksi.loc[df_seleksi["AIC"].idxmin(), "Model"]
    orde_aktif, fit_train_aktif = fit_store[model_aktif_nama]
else:
    orde_aktif = (int(p_in), int(d_in), int(q_in), int(P_in), int(D_in), int(Q_in))
    model_aktif_nama = f"SARIMAX({orde_aktif[0]},{orde_aktif[1]},{orde_aktif[2]})({orde_aktif[3]},{orde_aktif[4]},{orde_aktif[5]})12"
    fit_train_aktif = estimasi_sarimax_css(Y_train, X_train, *orde_aktif, s=s)

# Evaluasi Testing
n_test = len(Y_test)
pred_test, _, _ = ramal_h_bulan(Y_train, X_train, X_test, fit_train_aktif, horizon=n_test, s=s)
naive_test = Y_train[-n_test:]
err_test = Y_test - pred_test
rmse_test = np.sqrt(np.mean(err_test ** 2))
mae_test = np.mean(np.abs(err_test))
rmse_naive = np.sqrt(np.mean((Y_test - naive_test) ** 2))

# Estimasi Ulang Seluruh Data & Peramalan 12 Bulan ke Depan
fit_final = estimasi_sarimax_css(Y_all, X_all, *orde_aktif, s=s)
X_fut_arr = X_fut_df[["X1", "X2", "X3"]].values
pred_future, low_future, high_future = ramal_h_bulan(Y_all, X_all, X_fut_arr, fit_final, horizon=12, s=s)

start_future = df["Periode"].max() + pd.DateOffset(months=1)
periode_future = pd.date_range(start_future, periods=12, freq="MS")
tahun_target = periode_future[0].year


# ==============================================================================
# 6. HEADER BANNER & KPI CARDS
# ==============================================================================
st.markdown(f"""
<div class="hero-box">
    <div class="hero-title">🌧️ Dashboard Peramalan Curah Hujan Kota Surabaya (SARIMAX)</div>
    <div class="hero-sub">
        Pemodelan Runtun Waktu Musiman dengan Variabel Eksogen: <b>Kelembapan (X₁)</b>, <b>Suhu (X₂)</b>, & <b>Kecepatan Angin (X₃)</b> &nbsp;|&nbsp;
        📌 {dataset_info} ({n_total} bulan: {n_train} train / {n_test} test)
    </div>
</div>
""", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
with c1:
    with st.container(border=True):
        st.metric("🏆 Model Terpilih", model_aktif_nama, f"BIC: {fit_train_aktif['BIC']:.2f} | AIC: {fit_train_aktif['AIC']:.2f}")
with c2:
    with st.container(border=True):
        selisih_rmse = rmse_test - rmse_naive
        st.metric("🎯 RMSE Data Uji", f"{rmse_test:.2f} mm", f"{selisih_rmse:+.2f} mm vs Seasonal Naive", delta_color="inverse")
with c3:
    with st.container(border=True):
        st.metric("📏 MAE Data Uji", f"{mae_test:.2f} mm", f"Evaluasi {n_test} bulan out-of-sample")
with c4:
    with st.container(border=True):
        idx_max = int(np.argmax(pred_future))
        st.metric(
            f"🌦️ Total Proyeksi {tahun_target}",
            f"{np.sum(pred_future):,.1f} mm",
            f"Puncak: {X_fut_df['Bulan'].iloc[idx_max]} ({pred_future[idx_max]:.1f} mm)"
        )

st.write("")


# ==============================================================================
# 7. TABS ANALISIS LENGKAP
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    f"📈 Peramalan Final {tahun_target}",
    "🧪 Evaluasi & Diagnostik Galat",
    "⚖️ Seleksi Model & ACF/PACF",
    "📊 Eksplorasi Data & Uji ADF"
])

# ------------------------------------------------------------------------------
# TAB 1: PERAMALAN FINAL
# ------------------------------------------------------------------------------
with tab1:
    b1, b2, b3 = fit_final["beta"]
    st.info(
        f"**Persamaan Model Final ({n_total} Observasi):**  \n"
        f"$$\\hat{{Y}}_t = Y_{{t-12}} + ({b1:.4f})\\Delta_{{12}}X_{{1t}} + ({b2:.4f})\\Delta_{{12}}X_{{2t}} + ({b3:.4f})\\Delta_{{12}}X_{{3t}} + \\hat{{u}}_t$$  "
        f"**Θ (SMA₁₂)** = `{fit_final['Theta']:.4f}` &nbsp;|&nbsp; **σ Galat** = `{fit_final['sigma']:.2f} mm`"
    )

    df_fc = pd.DataFrame({
        "t": np.arange(n_total + 1, n_total + 13),
        "Periode": periode_future.strftime("%Y-%m"),
        "Bulan": X_fut_df["Bulan"].values,
        "X1 Kelembapan (%)": np.round(X_fut_arr[:, 0], 2),
        "X2 Suhu (°C)": np.round(X_fut_arr[:, 1], 2),
        "X3 Angin (m/s)": np.round(X_fut_arr[:, 2], 2),
        "Ramalan Y (mm)": np.round(pred_future, 2),
        "Batas Bawah 95%": np.round(low_future, 2),
        "Batas Atas 95%": np.round(high_future, 2)
    })

    # Grafik Utama Historis + Forecast + Confidence Band
    fig_fc = go.Figure()

    # Selang kepercayaan 95% (digambar lebih dulu agar berada di layer belakang)
    fig_fc.add_trace(go.Scatter(
        x=list(periode_future) + list(periode_future[::-1]),
        y=list(high_future) + list(low_future[::-1]),
        fill="toself",
        fillcolor="rgba(249, 115, 22, 0.16)",
        line=dict(color="rgba(255,255,255,0)"),
        name="Selang Kepercayaan 95%",
        hoverinfo="skip"
    ))

    # Data Historis dengan gradient area fill
    fig_fc.add_trace(go.Scatter(
        x=df["Periode"], y=df["Y"],
        mode="lines+markers",
        name="Curah Hujan Historis",
        line=dict(color="#0284c7", width=2.4),
        marker=dict(size=5, color="#0284c7"),
        fill="tozeroy",
        fillcolor="rgba(2, 132, 199, 0.08)",
        hovertemplate="<b>%{x|%b %Y}</b><br>Aktual: <b>%{y:.2f} mm</b><extra></extra>"
    ))

    # Garis penghubung titik terakhir historis ke titik pertama ramalan agar mulus
    fig_fc.add_trace(go.Scatter(
        x=[df["Periode"].iloc[-1], periode_future[0]],
        y=[df["Y"].iloc[-1], pred_future[0]],
        mode="lines",
        line=dict(color="#f97316", width=2, dash="dot"),
        showlegend=False,
        hoverinfo="skip"
    ))

    # Garis Ramalan
    fig_fc.add_trace(go.Scatter(
        x=periode_future, y=pred_future,
        mode="lines+markers",
        name=f"Proyeksi {tahun_target} ({model_aktif_nama})",
        line=dict(color="#f97316", width=3, dash="dash"),
        marker=dict(size=8, color="#ea580c", symbol="diamond", line=dict(width=1.5, color="white")),
        hovertemplate="<b>%{x|%b %Y}</b><br>Ramalan: <b>%{y:.2f} mm</b><extra></extra>"
    ))

    # Garis vertikal batas mulai peramalan
    batas_fc_str = df["Periode"].iloc[-1].strftime("%Y-%m-%d")
    fig_fc.add_vline(x=batas_fc_str, line_dash="dot", line_color="#64748b", line_width=1.5)
    fig_fc.add_annotation(
        x=batas_fc_str, y=1.03, yref="paper",
        text="Mulai Peramalan ➔", showarrow=False,
        font=dict(size=11, color="#f97316"), xanchor="left"
    )

    fig_fc.update_layout(
        title=dict(text=f"Lintasan Historis & Proyeksi Curah Hujan Bulanan ({tahun_target})", font=dict(size=16)),
        height=420,
        margin=dict(l=20, r=20, t=55, b=20),
        hovermode="x unified",
        yaxis=dict(title="Curah Hujan (mm)", rangemode="tozero", gridcolor="rgba(148,163,184,0.15)"),
        xaxis=dict(title="Periode", showgrid=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    col_f1, col_f2 = st.columns([2.35, 1])
    with col_f1:
        st.markdown(f"**📋 Tabel Proyeksi Curah Hujan 12 Bulan ({tahun_target})**")
        max_y_scale = float(max(df_fc["Batas Atas 95%"].max(), 500))
        st.dataframe(
            df_fc,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Ramalan Y (mm)": st.column_config.ProgressColumn(
                    "Ramalan Y (mm)",
                    format="%.2f mm",
                    min_value=0.0,
                    max_value=max_y_scale,
                ),
                "X1 Kelembapan (%)": st.column_config.NumberColumn(format="%.1f %%"),
                "X2 Suhu (°C)": st.column_config.NumberColumn(format="%.1f °C"),
                "X3 Angin (m/s)": st.column_config.NumberColumn(format="%.2f m/s"),
            }
        )
    with col_f2:
        st.markdown("**🎛️ Parameter Estimasi Final**")
        df_coef = pd.DataFrame({
            "Parameter": [
                "β₁ (Kelembapan)", "β₂ (Suhu Udara)", "β₃ (Kec. Angin)",
                "φ (AR Non-Musiman)", "θ (MA Non-Musiman)",
                "Φ (SAR Musiman)", "Θ (SMA Musiman)",
                "SSE Total", "σ Galat Model"
            ],
            "Nilai": [
                f"{b1:.6f}", f"{b2:.6f}", f"{b3:.6f}",
                f"{fit_final['phi']:.6f}", f"{fit_final['theta']:.6f}",
                f"{fit_final['Phi']:.6f}", f"{fit_final['Theta']:.6f}",
                f"{fit_final['SSE']:.2f}", f"{fit_final['sigma']:.4f}"
            ]
        })
        st.dataframe(df_coef, use_container_width=True, hide_index=True, height=350)
        st.download_button(
            "⬇️ Unduh Hasil Peramalan (CSV)",
            data=df_fc.to_csv(index=False).encode("utf-8"),
            file_name=f"Peramalan_SARIMAX_Surabaya_{tahun_target}.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True
        )


# ------------------------------------------------------------------------------
# TAB 2: EVALUASI DATA TESTING & DIAGNOSTIK GALAT
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Evaluasi Akurasi Out-of-Sample & Diagnostik Galat")

    df_eval = pd.DataFrame({
        "Periode": df.loc[df["Set"] == "Testing", "Periode"].dt.strftime("%Y-%m").values,
        "Y Aktual (mm)": np.round(Y_test, 2),
        "Y Prediksi (mm)": np.round(pred_test, 2),
        "Error (mm)": np.round(err_test, 2),
        "|Error| (mm)": np.round(np.abs(err_test), 2),
        "Seasonal Naive (mm)": np.round(naive_test, 2)
    })

    fig_ev = go.Figure()
    fig_ev.add_trace(go.Scatter(
        x=df_eval["Periode"], y=Y_test, mode="lines+markers",
        name="Data Aktual (Testing)", line=dict(color="#0284c7", width=2.8),
        marker=dict(size=7)
    ))
    fig_ev.add_trace(go.Scatter(
        x=df_eval["Periode"], y=pred_test, mode="lines+markers",
        name=f"Prediksi {model_aktif_nama}", line=dict(color="#10b981", width=2.8),
        marker=dict(size=7, symbol="square")
    ))
    fig_ev.add_trace(go.Scatter(
        x=df_eval["Periode"], y=naive_test, mode="lines",
        name="Benchmark: Seasonal Naive", line=dict(color="#94a3b8", width=2, dash="dot")
    ))
    fig_ev.update_layout(
        title=dict(text="Perbandingan Aktual vs Prediksi SARIMAX pada Data Uji", font=dict(size=15)),
        height=360,
        margin=dict(l=20, r=20, t=45, b=20),
        hovermode="x unified",
        yaxis=dict(title="Curah Hujan (mm)", gridcolor="rgba(148,163,184,0.15)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_ev, use_container_width=True)

    col_ev1, col_ev2 = st.columns([1.45, 1])
    with col_ev1:
        st.markdown("**📋 Rincian Kesalahan Prediksi per Bulan Uji**")
        st.dataframe(
            df_eval,
            use_container_width=True,
            hide_index=True,
            column_config={
                "|Error| (mm)": st.column_config.ProgressColumn(
                    "|Error| (mm)",
                    format="%.2f mm",
                    min_value=0.0,
                    max_value=float(max(df_eval["|Error| (mm)"].max(), 100))
                )
            }
        )
    with col_ev2:
        st.markdown("**📉 Grafik Galat Prediksi (Residual Testing)**")
        bar_colors = ["#ef4444" if e < 0 else "#0284c7" for e in err_test]
        fig_err = go.Figure(go.Bar(
            x=df_eval["Periode"], y=err_test,
            marker_color=bar_colors,
            hovertemplate="<b>%{x}</b><br>Error (Aktual - Prediksi): <b>%{y:.2f} mm</b><extra></extra>"
        ))
        fig_err.add_hline(y=0, line_color="#64748b", line_width=1.2)
        fig_err.update_layout(
            height=330,
            margin=dict(l=10, r=10, t=20, b=20),
            yaxis=dict(title="Selisih Error (mm)", gridcolor="rgba(148,163,184,0.15)"),
            xaxis=dict(title="Periode Uji")
        )
        st.plotly_chart(fig_err, use_container_width=True)


# ------------------------------------------------------------------------------
# TAB 3: SELEKSI MODEL & ACF/PACF
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Perbandingan Kandidat Model SARIMAX (Metode CSS)")

    def highlight_selected_model(row):
        if row["Model"] == model_aktif_nama:
            return ["background-color: rgba(14, 165, 233, 0.18); font-weight: bold"] * len(row)
        return [""] * len(row)

    st.dataframe(
        df_seleksi.style.apply(highlight_selected_model, axis=1).format({
            "β1 (X1)": "{:.4f}", "β2 (X2)": "{:.4f}", "β3 (X3)": "{:.4f}",
            "φ": "{:.4f}", "θ": "{:.4f}", "Φ": "{:.4f}", "Θ": "{:.4f}",
            "SSE": "{:,.2f}", "AIC": "{:.4f}", "BIC": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.write("")
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.markdown("**📐 Estimasi Awal Regresi OLS (Tanpa Konstanta, Data Δ₁₂)**")
        train_diff = df.loc[df["Set"] == "Training"].iloc[s:].copy()
        y_ols = train_diff["d12_Y"].values
        X_ols = train_diff[["d12_X1", "d12_X2", "d12_X3"]].values
        beta_ols, _, _, _ = np.linalg.lstsq(X_ols, y_ols, rcond=None)
        resid_ols = y_ols - X_ols @ beta_ols
        dof_ols = len(y_ols) - 3
        s2_ols = np.sum(resid_ols ** 2) / dof_ols
        se_ols = np.sqrt(np.diag(s2_ols * np.linalg.inv(X_ols.T @ X_ols)))
        t_ols = beta_ols / se_ols
        p_ols = 2 * (1 - stats.t.cdf(np.abs(t_ols), df=dof_ols))
        df_ols = pd.DataFrame({
            "Variabel": ["X1 Kelembapan", "X2 Suhu", "X3 Kec. Angin"],
            "Koefisien OLS": np.round(beta_ols, 4),
            "SE": np.round(se_ols, 4),
            "t-hitung": np.round(t_ols, 4),
            "p-value": np.round(p_ols, 4)
        })
        st.dataframe(df_ols, use_container_width=True, hide_index=True)

    with col_s2:
        st.markdown("**🔢 Tabel Nilai ACF & PACF Δ₁₂Y (Durbin-Levinson)**")
        d12_Y_train = df.loc[df["Set"] == "Training", "d12_Y"].dropna().values
        acf_vals, pacf_vals = hitung_acf_pacf(d12_Y_train, max_lag=12)
        batas = 1.959964 / np.sqrt(len(d12_Y_train))
        df_acf_tbl = pd.DataFrame({
            "Lag": np.arange(1, 13),
            "ACF Δ12Y": np.round(acf_vals, 4),
            "PACF Δ12Y": np.round(pacf_vals, 4),
            "Batas ±95%": [f"±{batas:.4f}"] * 12
        })
        st.dataframe(df_acf_tbl, use_container_width=True, hide_index=True, height=210)

    c_p1, c_p2 = st.columns(2)
    with c_p1:
        fig_acf = buat_korelogram(list(range(1, 13)), acf_vals, batas, "Korelogram ACF Δ₁₂Y (Titik Merah = Signifikan)", warna="#0284c7")
        st.plotly_chart(fig_acf, use_container_width=True)
    with c_p2:
        fig_pacf = buat_korelogram(list(range(1, 13)), pacf_vals, batas, "Korelogram PACF Δ₁₂Y (Titik Merah = Signifikan)", warna="#0d9488")
        st.plotly_chart(fig_pacf, use_container_width=True)


# ------------------------------------------------------------------------------
# TAB 4: DATA HISTORIS, HEATMAP MUSIMAN & UJI ADF
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("Uji Stasioneritas Augmented Dickey-Fuller (ADF) — Data Training")
    df_adf = pd.DataFrame({v: uji_adf_manual(df[v], n_train) for v in ["Y", "X1", "X2", "X3"]}).T
    df_adf.index = ["Y (Curah Hujan)", "X1 (Kelembapan)", "X2 (Suhu)", "X3 (Kec. Angin)"]
    st.dataframe(df_adf, use_container_width=True)

    st.write("")
    # Visualisasi Pola Musiman Heatmap
    st.markdown("**🌦️ Peta Panas Pola Musiman Curah Hujan Historis (mm)**")
    pivot_y = df.pivot(index="Tahun", columns="Bulan", values="Y")
    pivot_y.columns = [nama_bulan[c - 1] for c in pivot_y.columns]
    fig_heat = px.imshow(
        pivot_y,
        text_auto=".0f",
        aspect="auto",
        color_continuous_scale="Blues",
        labels=dict(x="Bulan", y="Tahun", color="Curah Hujan (mm)")
    )
    fig_heat.update_layout(height=270, margin=dict(l=15, r=15, t=15, b=15))
    st.plotly_chart(fig_heat, use_container_width=True)

    col_e1, col_e2 = st.columns([1.15, 1.85])
    with col_e1:
        st.markdown("**📊 Statistik Deskriptif Variabel**")
        st.dataframe(df[["Y", "X1", "X2", "X3"]].describe().round(2), use_container_width=True)
    with col_e2:
        st.markdown("**🗂️ Dataset Historis & Pembagian Training/Testing**")
        st.dataframe(
            df[["t", "Tahun", "Bulan", "Y", "X1", "X2", "X3", "Set"]],
            use_container_width=True,
            hide_index=True,
            height=300,
            column_config={
                "Y": st.column_config.NumberColumn("Y (mm)", format="%.2f"),
                "X1": st.column_config.NumberColumn("X1 (%)", format="%.2f"),
                "X2": st.column_config.NumberColumn("X2 (°C)", format="%.2f"),
                "X3": st.column_config.NumberColumn("X3 (m/s)", format="%.2f"),
            }
        )
