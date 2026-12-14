import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import minimize
from scipy import stats
import plotly.graph_objects as go
import plotly.express as px

# ==============================================================================
# 1. KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="SARIMAX Weather Forecast — Surabaya",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
    }
    /* Banner Header Gradasi Tema Meteorologi */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #0369a1 60%, #0d9488 100%);
        padding: 22px 28px;
        border-radius: 12px;
        color: #ffffff;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 12px rgba(3, 105, 161, 0.18);
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 800;
        margin: 0 0 6px 0;
        letter-spacing: -0.01em;
    }
    .hero-subtitle {
        font-size: 0.92rem;
        color: #e0f2fe;
        margin: 0;
    }
    /* Kartu KPI */
    .stat-box {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #0284c7;
        border-radius: 10px;
        padding: 14px 16px;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
    }
    .stat-box.teal { border-top-color: #0d9488; }
    .stat-box.indigo { border-top-color: #4f46e5; }
    .stat-box.amber { border-top-color: #d97706; }
    .stat-label {
        font-size: 0.75rem;
        font-weight: 700;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .stat-num {
        font-size: 1.38rem;
        font-weight: 800;
        color: #0f172a;
        margin: 4px 0;
    }
    .stat-desc {
        font-size: 0.78rem;
        color: #475569;
    }
    .formula-box {
        background-color: #f0f9ff;
        border: 1px solid #bae6fd;
        border-radius: 8px;
        padding: 12px 16px;
        font-size: 0.9rem;
        color: #0c4a6e;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. FUNGSI PEMBACA DATASET & ENGINE PERHITUNGAN SARIMAX
# ==============================================================================
def load_and_clean_dataset(uploaded_file):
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
        raise ValueError("Dataset harus memiliki kolom: Tahun, Bulan, Y, X1, X2, X3.")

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
        "Status (α=5%)": "Stasioner" if t_stat < -2.93 else "Tidak Stasioner"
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
# 3. HEADER BANNER UTAMA
# ==============================================================================
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">🌦️ Sistem Peramalan Curah Hujan Kota Surabaya (SARIMAX)</div>
    <div class="hero-subtitle">
        Pemodelan Time Series Multivariat dengan Variabel Eksogen: Kelembapan Udara (X₁), Temperatur Udara (X₂), dan Kecepatan Angin (X₃)
    </div>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# 4. SIDEBAR DINAMIS & SIMULATOR SKENARIO
# ==============================================================================
with st.sidebar:
    st.header("🎛️ Kontrol & Simulator")

    # 1. Upload Dataset Mandiri
    with st.expander("📁 1. Sumber Dataset (Wajib Unggah)", expanded=True):
        uploaded_file = st.file_uploader(
            "Unggah File Excel (.xlsx) / CSV (.csv)",
            type=["xlsx", "csv"],
            help="Pastikan file memiliki kolom: Tahun, Bulan, Y, X1, X2, X3"
        )
        if uploaded_file is None:
            st.info("Unggah file dataset curah hujan Anda untuk mengaktifkan dashboard.")
            st.stop()

        try:
            df = load_and_clean_dataset(uploaded_file)
            st.success(f"Aktif: **{len(df)} bulan** ({df['Tahun'].min()}–{df['Tahun'].max()})")
        except Exception as e:
            st.error(f"Format file tidak sesuai: {e}")
            st.stop()

    # 2. Konfigurasi Model SARIMAX
    with st.expander("⚙️ 2. Konfigurasi Model & Split Data", expanded=True):
        train_pct = st.slider("Rasio Data Training (%)", 60, 90, 80, 5)
        pilihan_model = st.selectbox(
            "Strategi Pemilihan Model:",
            [
                "Otomatis — BIC Terkecil (Rekomendasi)",
                "Otomatis — AIC Terkecil",
                "Kustom — Atur Orde (p,d,q)(P,D,Q) Sendiri"
            ]
        )

        if pilihan_model.startswith("Kustom"):
            col_m1, col_m2 = st.columns(2)
            with col_m1:
                p_in = st.number_input("AR (p)", 0, 1, 0)
                d_in = st.number_input("Diff (d)", 0, 1, 0)
                q_in = st.number_input("MA (q)", 0, 1, 0)
            with col_m2:
                P_in = st.number_input("SAR (P)", 0, 1, 0)
                D_in = st.number_input("SDiff (D)", 1, 1, 1)
                Q_in = st.number_input("SMA (Q)", 0, 1, 1)

    # 3. Simulator Dinamis Variabel Eksogen X1, X2, X3
    with st.expander("🧪 3. Simulator Variabel Iklim (X) Masa Depan", expanded=True):
        skenario_x = st.radio(
            "Pilih Skenario Input X₁, X₂, X₃:",
            [
                "Normal (Rata-rata Bulanan Historis)",
                "Simulasi Perubahan Iklim (Slider ±)",
                "Input Angka Manual per Bulan"
            ]
        )

        hist_monthly = df.groupby("Bulan")[["X1", "X2", "X3"]].mean().reset_index()
        nama_bulan = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agt", "Sep", "Okt", "Nov", "Des"]
        hist_monthly["Bulan"] = hist_monthly["Bulan"].apply(lambda b: nama_bulan[b - 1])

        if skenario_x == "Normal (Rata-rata Bulanan Historis)":
            X_fut_df = hist_monthly.round(3)
            st.caption("Nilai X₁, X₂, X₃ otomatis memakai rata-rata tiap bulan dari data historis.")

        elif skenario_x == "Simulasi Perubahan Iklim (Slider ±)":
            delta_x1 = st.slider("Anomali Kelembapan X₁ (%)", -15.0, 15.0, 0.0, 0.5)
            delta_x2 = st.slider("Anomali Suhu Udara X₂ (°C)", -3.0, 3.0, 0.0, 0.1)
            delta_x3 = st.slider("Anomali Kec. Angin X₃ (m/s)", -1.5, 1.5, 0.0, 0.1)

            X_fut_df = hist_monthly.copy()
            X_fut_df["X1"] = np.clip(X_fut_df["X1"] + delta_x1, 0, 100).round(3)
            X_fut_df["X2"] = (X_fut_df["X2"] + delta_x2).round(3)
            X_fut_df["X3"] = np.maximum(0.1, X_fut_df["X3"] + delta_x3).round(3)

        else:
            st.caption("Edit langsung angka di dalam tabel di bawah ini:")
            X_fut_df = st.data_editor(
                hist_monthly.round(2),
                hide_index=True,
                use_container_width=True,
                height=260
            )


# ==============================================================================
# 5. PROSES KOMPUTASI SARIMAX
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

if pilihan_model.startswith("Otomatis — BIC"):
    model_aktif_nama = df_seleksi.loc[df_seleksi["BIC"].idxmin(), "Model"]
    orde_aktif, fit_train_aktif = fit_store[model_aktif_nama]
elif pilihan_model.startswith("Otomatis — AIC"):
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
improv_pct = ((rmse_naive - rmse_test) / rmse_naive) * 100

# Estimasi Ulang Seluruh Data & Ramalan 12 Bulan ke Depan
fit_final = estimasi_sarimax_css(Y_all, X_all, *orde_aktif, s=s)
X_fut_arr = X_fut_df[["X1", "X2", "X3"]].values
pred_future, low_future, high_future = ramal_h_bulan(Y_all, X_all, X_fut_arr, fit_final, horizon=12, s=s)

start_future = df["Periode"].max() + pd.DateOffset(months=1)
periode_future = pd.date_range(start_future, periods=12, freq="MS")
tahun_target = periode_future[0].year


# ==============================================================================
# 6. KARTU RINGKASAN EKSEKUTIF (KPI CARDS)
# ==============================================================================
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""
    <div class="stat-box">
        <div class="stat-label">Model Aktif</div>
        <div class="stat-num">{model_aktif_nama}</div>
        <div class="stat-desc">BIC: {fit_train_aktif['BIC']:.2f} | AIC: {fit_train_aktif['AIC']:.2f}</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="stat-box teal">
        <div class="stat-label">Akurasi RMSE (Testing)</div>
        <div class="stat-num">{rmse_test:.2f} mm</div>
        <div class="stat-desc">{improv_pct:+.1f}% lebih baik dari Naive ({rmse_naive:.2f} mm)</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="stat-box indigo">
        <div class="stat-label">Galat Absolut (MAE)</div>
        <div class="stat-num">{mae_test:.2f} mm</div>
        <div class="stat-desc">Evaluasi pada {n_test} bulan data uji</div>
    </div>
    """, unsafe_allow_html=True)

with c4:
    idx_max = int(np.argmax(pred_future))
    st.markdown(f"""
    <div class="stat-box amber">
        <div class="stat-label">Proyeksi Total {tahun_target}</div>
        <div class="stat-num">{np.sum(pred_future):,.1f} mm</div>
        <div class="stat-desc">Puncak: {X_fut_df['Bulan'].iloc[idx_max]} ({pred_future[idx_max]:.1f} mm)</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# ==============================================================================
# 7. TABS INTERAKTIF (DARI PROYEKSI HINGGA DETAIL PERHITUNGAN)
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    f"🚀 Proyeksi & Simulator {tahun_target}",
    "🎯 Validasi Data Testing",
    "⚖️ Seleksi Model & ACF/PACF",
    "📊 Eksplorasi Dataset & Uji ADF"
])

# --- TAB 1: PROYEKSI & SIMULATOR ---
with tab1:
    b1, b2, b3 = fit_final["beta"]
    st.markdown(f"""
    <div class="formula-box">
        <b>Persamaan Model Final ({n_total} Pengamatan):</b><br>
        Ŷ<sub>t</sub> = Y<sub>t-12</sub> + ({b1:.4f})·Δ₁₂X₁<sub>,t</sub> + ({b2:.4f})·Δ₁₂X₂<sub>,t</sub> + ({b3:.4f})·Δ₁₂X₃<sub>,t</sub> + û<sub>t</sub>
        &nbsp;|&nbsp; <b>Θ (SMA₁₂)</b> = {fit_final['Theta']:.4f}, <b>σ</b> = {fit_final['sigma']:.2f} mm
    </div>
    """, unsafe_allow_html=True)

    df_fc = pd.DataFrame({
        "t": np.arange(n_total + 1, n_total + 13),
        "Periode": periode_future.strftime("%Y-%m"),
        "Bulan": X_fut_df["Bulan"].values,
        "X1 Kelembapan (%)": np.round(X_fut_arr[:, 0], 3),
        "X2 Suhu (°C)": np.round(X_fut_arr[:, 1], 3),
        "X3 Angin (m/s)": np.round(X_fut_arr[:, 2], 3),
        "Ramalan Y (mm)": np.round(pred_future, 2),
        "Batas Bawah 95%": np.round(low_future, 2),
        "Batas Atas 95%": np.round(high_future, 2)
    })

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(
        x=df["Periode"], y=df["Y"], mode="lines+markers",
        name="Curah Hujan Aktual", line=dict(color="#0f172a", width=2)
    ))
    fig_fc.add_trace(go.Scatter(
        x=periode_future, y=pred_future, mode="lines+markers",
        name=f"Proyeksi {tahun_target}", line=dict(color="#0284c7", width=3, dash="dash")
    ))
    fig_fc.add_trace(go.Scatter(
        x=list(periode_future) + list(periode_future[::-1]),
        y=list(high_future) + list(low_future[::-1]),
        fill="toself", fillcolor="rgba(2, 132, 199, 0.14)",
        line=dict(color="rgba(255,255,255,0)"),
        name="Selang Kepercayaan 95%"
    ))
    fig_fc.update_layout(
        title=f"Tren Historis & Proyeksi Curah Hujan Kota Surabaya ({tahun_target})",
        height=400, margin=dict(l=20, r=20, t=45, b=20),
        hovermode="x unified", yaxis_title="Curah Hujan (mm)", xaxis_title="Periode"
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    col_f1, col_f2 = st.columns([2.3, 1])
    with col_f1:
        st.markdown(f"**Tabel Hasil Peramalan 12 Bulan ({tahun_target})**")
        st.dataframe(df_fc, use_container_width=True, hide_index=True)
    with col_f2:
        st.markdown("**Ringkasan Koefisien Final**")
        df_coef = pd.DataFrame({
            "Komponen": ["β₁ (Kelembapan)", "β₂ (Suhu)", "β₃ (Kec. Angin)", "φ (AR)", "θ (MA)", "Φ (SAR)", "Θ (SMA)", "SSE", "σ Galat"],
            "Estimasi": [
                f"{b1:.6f}", f"{b2:.6f}", f"{b3:.6f}",
                f"{fit_final['phi']:.6f}", f"{fit_final['theta']:.6f}",
                f"{fit_final['Phi']:.6f}", f"{fit_final['Theta']:.6f}",
                f"{fit_final['SSE']:.2f}", f"{fit_final['sigma']:.4f}"
            ]
        })
        st.dataframe(df_coef, use_container_width=True, hide_index=True)
        st.download_button(
            "📥 Unduh Proyeksi (CSV)",
            data=df_fc.to_csv(index=False).encode("utf-8"),
            file_name=f"Proyeksi_SARIMAX_Surabaya_{tahun_target}.csv",
            mime="text/csv",
            use_container_width=True
        )

# --- TAB 2: VALIDASI DATA TESTING ---
with tab2:
    st.subheader("Perbandingan Aktual vs Prediksi Out-of-Sample (Data Testing)")
    df_eval = pd.DataFrame({
        "Periode": df.loc[df["Set"] == "Testing", "Periode"].dt.strftime("%Y-%m").values,
        "Y Aktual (mm)": np.round(Y_test, 2),
        "Y Prediksi (mm)": np.round(pred_test, 2),
        "Error (mm)": np.round(err_test, 2),
        "|Error| (mm)": np.round(np.abs(err_test), 2),
        "Seasonal Naive (mm)": np.round(naive_test, 2)
    })

    fig_ev = go.Figure()
    fig_ev.add_trace(go.Scatter(x=df_eval["Periode"], y=Y_test, mode="lines+markers", name="Data Aktual", line=dict(color="#0f172a", width=2.5)))
    fig_ev.add_trace(go.Scatter(x=df_eval["Periode"], y=pred_test, mode="lines+markers", name=f"Prediksi {model_aktif_nama}", line=dict(color="#0284c7", width=2.5)))
    fig_ev.add_trace(go.Scatter(x=df_eval["Periode"], y=naive_test, mode="lines", name="Seasonal Naive", line=dict(color="#94a3b8", dash="dot")))
    fig_ev.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20), hovermode="x unified", yaxis_title="Curah Hujan (mm)")
    st.plotly_chart(fig_ev, use_container_width=True)
    st.dataframe(df_eval, use_container_width=True, hide_index=True)

# --- TAB 3: SELEKSI MODEL & ACF/PACF ---
with tab3:
    st.subheader("Perbandingan 5 Kandidat Model SARIMAX (Metode CSS)")
    st.dataframe(df_seleksi, use_container_width=True, hide_index=True)

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.markdown("**Estimasi Awal Regresi OLS (Tanpa Konstanta, Data Δ₁₂)**")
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
        st.markdown("**Tabel Nilai ACF & PACF Δ₁₂Y (Durbin-Levinson)**")
        d12_Y_train = df.loc[df["Set"] == "Training", "d12_Y"].dropna().values
        acf_vals, pacf_vals = hitung_acf_pacf(d12_Y_train, max_lag=12)
        batas = 1.959964 / np.sqrt(len(d12_Y_train))
        df_acf_tbl = pd.DataFrame({
            "Lag": np.arange(1, 13),
            "ACF Δ12Y": np.round(acf_vals, 4),
            "PACF Δ12Y": np.round(pacf_vals, 4),
            "Batas ±95%": [f"±{batas:.4f}"] * 12
        })
        st.dataframe(df_acf_tbl, use_container_width=True, hide_index=True, height=220)

    c_p1, c_p2 = st.columns(2)
    with c_p1:
        fig_acf = px.bar(x=list(range(1, 13)), y=acf_vals, labels={"x": "Lag", "y": "ACF"}, title="Korelogram ACF Δ₁₂Y")
        fig_acf.add_hline(y=batas, line_dash="dash", line_color="red")
        fig_acf.add_hline(y=-batas, line_dash="dash", line_color="red")
        fig_acf.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_acf, use_container_width=True)
    with c_p2:
        fig_pacf = px.bar(x=list(range(1, 13)), y=pacf_vals, labels={"x": "Lag", "y": "PACF"}, title="Korelogram PACF Δ₁₂Y")
        fig_pacf.add_hline(y=batas, line_dash="dash", line_color="red")
        fig_pacf.add_hline(y=-batas, line_dash="dash", line_color="red")
        fig_pacf.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_pacf, use_container_width=True)

# --- TAB 4: EKSPLORASI DATASET & UJI ADF ---
with tab4:
    st.subheader("Uji Stasioneritas Augmented Dickey-Fuller (ADF) pada Data Training")
    df_adf = pd.DataFrame({v: uji_adf_manual(df[v], n_train) for v in ["Y", "X1", "X2", "X3"]}).T
    st.dataframe(df_adf, use_container_width=True)

    col_e1, col_e2 = st.columns([1.2, 1.8])
    with col_e1:
        st.markdown("**Statistik Deskriptif Variabel**")
        st.dataframe(df[["Y", "X1", "X2", "X3"]].describe().round(2), use_container_width=True)
    with col_e2:
        st.markdown("**Dataset Historis & Pembagian Set**")
        st.dataframe(df[["t", "Tahun", "Bulan", "Y", "X1", "X2", "X3", "Set"]], use_container_width=True, hide_index=True, height=300)
