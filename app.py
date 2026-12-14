import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import minimize
from scipy import stats
import plotly.graph_objects as go
import plotly.express as px

# ==============================================================================
# 1. KONFIGURASI HALAMAN & CSS AMAN (TIDAK MERUSAK IKON MATERIAL SYMBOLS)
# ==============================================================================
st.set_page_config(
    page_title="Peramalan SARIMAX Curah Hujan Surabaya",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .kpi-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #0284c7;
        border-radius: 8px;
        padding: 14px 16px;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin-bottom: 4px;
    }
    .kpi-val {
        font-size: 1.4rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #475569;
        margin-top: 5px;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. FUNGSI PEMBACA DATASET & PERHITUNGAN SARIMAX (SESUAI EXCEL MANUAL)
# ==============================================================================
def parse_uploaded_dataset(uploaded_file):
    """Membaca file Excel/CSV format DATA AWAL (deteksi header Tahun & ffill merged cells)."""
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

    required_cols = ["Tahun", "Bulan", "Y", "X1", "X2", "X3"]
    if not all(c in df_raw.columns for c in required_cols):
        raise ValueError("Kolom wajib tidak ditemukan. Pastikan dataset memiliki kolom: Tahun, Bulan, Y, X1, X2, X3.")

    df = df_raw[required_cols].copy()
    df["Tahun"] = df["Tahun"].ffill()
    df = df.dropna(subset=required_cols).reset_index(drop=True)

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
        "n_regresi": len(target),
        "γ (koef y_t-1)": round(beta[1], 6),
        "SE(γ)": round(se_gamma, 6),
        "Statistik ADF": round(t_stat, 6),
        "Kritis 5%": -2.93,
        "Keputusan": "Stasioner" if t_stat < -2.93 else "Tidak Stasioner"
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
# 3. SIDEBAR DINAMIS & INTERAKTIF
# ==============================================================================
with st.sidebar:
    st.title("⚙️ Panel Kontrol SARIMAX")
    st.caption("Unggah dataset, atur parameter model, dan simulasi nilai X masa depan.")

    # Bagian 1: Upload Dataset Mandiri
    st.subheader("1. Unggah Dataset")
    uploaded_file = st.file_uploader(
        "Pilih file Excel (.xlsx) atau CSV (.csv)",
        type=["xlsx", "csv"],
        help="Wajib memuat kolom: Tahun, Bulan, Y, X1, X2, X3"
    )

    if uploaded_file is None:
        st.warning("Silakan unggah dataset terlebih dahulu untuk memulai analisis.")
        st.stop()

    try:
        df = parse_uploaded_dataset(uploaded_file)
        st.success(f"Dataset dimuat: **{len(df)} baris** ({df['Tahun'].min()}–{df['Tahun'].max()})")
    except Exception as err:
        st.error(f"Gagal membaca dataset: {err}")
        st.stop()

    st.divider()

    # Bagian 2: Pengaturan Pembagian Data & Orde SARIMAX
    st.subheader("2. Parameter Model SARIMAX")
    train_ratio = st.slider(
        "Proporsi Data Training (%)",
        min_value=60, max_value=90, value=80, step=5,
        help="Default 80% (48 bulan training, 12 bulan testing)"
    )

    mode_seleksi = st.radio(
        "Mode Pemilihan Orde Model:",
        ["Otomatis (Berdasarkan BIC Terkecil)", "Otomatis (Berdasarkan AIC Terkecil)", "Pilih Orde Manual"],
        index=0
    )

    if mode_seleksi == "Pilih Orde Manual":
        c_ord1, c_ord2 = st.columns(2)
        with c_ord1:
            p_in = st.selectbox("AR (p)", [0, 1], index=0)
            d_in = st.selectbox("Diff (d)", [0, 1], index=0)
            q_in = st.selectbox("MA (q)", [0, 1], index=0)
        with c_ord2:
            P_in = st.selectbox("SAR (P)", [0, 1], index=0)
            D_in = st.selectbox("SDiff (D)", [1], index=0)
            Q_in = st.selectbox("SMA (Q)", [0, 1], index=1)

    st.divider()

    # Bagian 3: Input Dinamis Variabel Eksogen X1, X2, X3 Masa Depan
    st.subheader("3. Nilai X di Tahun Peramalan")
    x_mode = st.radio(
        "Metode Input X1, X2, X3:",
        ["Rata-rata Bulanan Historis", "Simulasi Geser Slider (±)", "Isi / Edit Angka Sendiri"],
        index=0
    )

    hist_monthly_x = df.groupby("Bulan")[["X1", "X2", "X3"]].mean().reset_index()
    nama_bulan = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agt", "Sep", "Okt", "Nov", "Des"]
    hist_monthly_x["Bulan_Nama"] = hist_monthly_x["Bulan"].apply(lambda b: nama_bulan[b - 1])

    if x_mode == "Rata-rata Bulanan Historis":
        X_future_df = hist_monthly_x[["Bulan_Nama", "X1", "X2", "X3"]].round(3)
        st.caption("Menggunakan rata-rata historis tiap bulan (Jan–Des).")
    elif x_mode == "Simulasi Geser Slider (±)":
        adj_x1 = st.slider("Perubahan Kelembapan X1 (%)", -15.0, 15.0, 0.0, 0.5)
        adj_x2 = st.slider("Perubahan Suhu X2 (°C)", -3.0, 3.0, 0.0, 0.1)
        adj_x3 = st.slider("Perubahan Kec. Angin X3 (m/s)", -1.5, 1.5, 0.0, 0.1)
        X_future_df = hist_monthly_x[["Bulan_Nama", "X1", "X2", "X3"]].copy()
        X_future_df["X1"] = np.clip(X_future_df["X1"] + adj_x1, 0, 100).round(3)
        X_future_df["X2"] = (X_future_df["X2"] + adj_x2).round(3)
        X_future_df["X3"] = np.maximum(0.1, X_future_df["X3"] + adj_x3).round(3)
    else:
        st.caption("Klik sel angka pada tabel di bawah untuk mengubah nilai X1, X2, X3:")
        X_future_df = st.data_editor(
            hist_monthly_x[["Bulan_Nama", "X1", "X2", "X3"]].round(2),
            hide_index=True,
            use_container_width=True,
            height=270
        )


# ==============================================================================
# 4. EKSEKUSI PERHITUNGAN LENGKAP (TAHAP 1 - TAHAP 5)
# ==============================================================================
n_total = len(df)
n_train = int(round((train_ratio / 100.0) * n_total))
s = 12

df["Set"] = np.where(df["t"] <= n_train, "Training", "Testing")
for col in ["Y", "X1", "X2", "X3"]:
    df[f"d12_{col}"] = df[col] - df[col].shift(s)

Y_all = df["Y"].values
X_all = df[["X1", "X2", "X3"]].values
Y_train, X_train = Y_all[:n_train], X_all[:n_train]
Y_test, X_test = Y_all[n_train:], X_all[n_train:]

# Evaluasi 5 kandidat model utama
kandidat_models = [
    ("SARIMAX(0,0,0)(0,1,1)12", (0, 0, 0, 0, 1, 1)),
    ("SARIMAX(1,0,0)(0,1,1)12", (1, 0, 0, 0, 1, 1)),
    ("SARIMAX(0,0,1)(0,1,1)12", (0, 0, 1, 0, 1, 1)),
    ("SARIMAX(1,0,0)(1,1,0)12", (1, 0, 0, 1, 1, 0)),
    ("SARIMAX(0,0,0)(1,1,1)12", (0, 0, 0, 1, 1, 1)),
]

hasil_kandidat = []
fit_dict = {}
for nama_m, orde in kandidat_models:
    res_m = estimasi_sarimax_css(Y_train, X_train, *orde, s=s)
    fit_dict[nama_m] = (orde, res_m)
    hasil_kandidat.append({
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

df_seleksi = pd.DataFrame(hasil_kandidat)
df_seleksi["Rank AIC"] = df_seleksi["AIC"].rank().astype(int)
df_seleksi["Rank BIC"] = df_seleksi["BIC"].rank().astype(int)

if mode_seleksi == "Otomatis (Berdasarkan BIC Terkecil)":
    model_terpilih_nama = df_seleksi.loc[df_seleksi["BIC"].idxmin(), "Model"]
    orde_terpilih, fit_train_terpilih = fit_dict[model_terpilih_nama]
elif mode_seleksi == "Otomatis (Berdasarkan AIC Terkecil)":
    model_terpilih_nama = df_seleksi.loc[df_seleksi["AIC"].idxmin(), "Model"]
    orde_terpilih, fit_train_terpilih = fit_dict[model_terpilih_nama]
else:
    orde_terpilih = (p_in, d_in, q_in, P_in, D_in, Q_in)
    model_terpilih_nama = f"SARIMAX({p_in},{d_in},{q_in})({P_in},{D_in},{Q_in})12"
    fit_train_terpilih = estimasi_sarimax_css(Y_train, X_train, *orde_terpilih, s=s)

# Tahap 4: Evaluasi Testing
n_test = len(Y_test)
pred_test, _, _ = ramal_h_bulan(Y_train, X_train, X_test, fit_train_terpilih, horizon=n_test, s=s)
naive_test = Y_train[-n_test:]
error_test = Y_test - pred_test
rmse_test = np.sqrt(np.mean(error_test ** 2))
mae_test = np.mean(np.abs(error_test))
rmse_naive = np.sqrt(np.mean((Y_test - naive_test) ** 2))

# Tahap 5: Estimasi ulang seluruh data & Peramalan 12 bulan ke depan
fit_final = estimasi_sarimax_css(Y_all, X_all, *orde_terpilih, s=s)
X_fut_arr = X_future_df[["X1", "X2", "X3"]].values
pred_future, low_future, high_future = ramal_h_bulan(Y_all, X_all, X_fut_arr, fit_final, horizon=12, s=s)

start_future = df["Periode"].max() + pd.DateOffset(months=1)
periode_future = pd.date_range(start_future, periods=12, freq="MS")
tahun_ramalan = periode_future[0].year


# ==============================================================================
# 5. TAMPILAN UTAMA DASHBOARD
# ==============================================================================
st.title("🌧️ Dashboard Peramalan Curah Hujan Kota Surabaya")
st.markdown(
    f"Pemodelan **SARIMAX** dengan variabel eksogen **Kelembapan ($X_1$)**, **Suhu ($X_2$)**, dan **Kecepatan Angin ($X_3$)** — "
    f"Dataset aktif: `{uploaded_file.name}` ({n_total} bulan)."
)

# Baris Kartu Ringkasan KPI
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Model Terpilih</div>
        <div class="kpi-val">{model_terpilih_nama}</div>
        <div class="kpi-sub">BIC: {fit_train_terpilih['BIC']:.2f} | AIC: {fit_train_terpilih['AIC']:.2f}</div>
    </div>
    """, unsafe_allow_html=True)
with k2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">RMSE Data Testing</div>
        <div class="kpi-val">{rmse_test:.2f} mm</div>
        <div class="kpi-sub">Pembanding Naive: {rmse_naive:.2f} mm</div>
    </div>
    """, unsafe_allow_html=True)
with k3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">MAE Data Testing</div>
        <div class="kpi-val">{mae_test:.2f} mm</div>
        <div class="kpi-sub">Rata-rata galat absolut ({n_test} bulan)</div>
    </div>
    """, unsafe_allow_html=True)
with k4:
    puncak_idx = int(np.argmax(pred_future))
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Total Ramalan {tahun_ramalan}</div>
        <div class="kpi-val">{np.sum(pred_future):,.1f} mm</div>
        <div class="kpi-sub">Puncak: {nama_bulan[puncak_idx]} ({pred_future[puncak_idx]:.1f} mm)</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# Tab Tahapan Perhitungan
tab5, tab4, tab3, tab2, tab1 = st.tabs([
    f"📈 5. Peramalan Final ({tahun_ramalan})",
    "🎯 4. Evaluasi Testing",
    "⚖️ 3. Estimasi & Seleksi Model",
    "📊 2. Differencing, ACF & PACF",
    "📋 1. Data & Uji Stasioneritas ADF"
])

# --- TAB 5: PERAMALAN FINAL ---
with tab5:
    st.subheader(f"Peramalan Curah Hujan 12 Bulan ke Depan ({tahun_ramalan}) dengan Selang Prediksi 95%")
    df_fc = pd.DataFrame({
        "t": np.arange(n_total + 1, n_total + 13),
        "Periode": periode_future.strftime("%Y-%m"),
        "Bulan": X_future_df["Bulan_Nama"].values,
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
        name="Data Aktual Historis", line=dict(color="#1e293b", width=2)
    ))
    fig_fc.add_trace(go.Scatter(
        x=periode_future, y=pred_future, mode="lines+markers",
        name=f"Peramalan {tahun_ramalan}", line=dict(color="#0284c7", width=3, dash="dash")
    ))
    fig_fc.add_trace(go.Scatter(
        x=list(periode_future) + list(periode_future[::-1]),
        y=list(high_future) + list(low_future[::-1]),
        fill="toself", fillcolor="rgba(2, 132, 199, 0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        name="Selang Kepercayaan 95%"
    ))
    fig_fc.update_layout(
        height=410, margin=dict(l=20, r=20, t=25, b=20),
        hovermode="x unified", yaxis_title="Curah Hujan (mm)", xaxis_title="Periode"
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    col_fc1, col_fc2 = st.columns([2.2, 1])
    with col_fc1:
        st.markdown(f"**Tabel Hasil Peramalan Tahun {tahun_ramalan}**")
        st.dataframe(df_fc, use_container_width=True, hide_index=True)
    with col_fc2:
        st.markdown(f"**Parameter Final (Estimasi Ulang {n_total} Data)**")
        b1, b2, b3 = fit_final["beta"]
        df_param_final = pd.DataFrame({
            "Parameter": [
                "β1 (Kelembapan)", "β2 (Suhu)", "β3 (Kec. Angin)",
                "φ (AR)", "θ (MA)", "Φ (SAR)", "Θ (SMA)",
                "SSE", "σ (Simpangan Baku Galat)"
            ],
            "Nilai": [
                f"{b1:.6f}", f"{b2:.6f}", f"{b3:.6f}",
                f"{fit_final['phi']:.6f}", f"{fit_final['theta']:.6f}",
                f"{fit_final['Phi']:.6f}", f"{fit_final['Theta']:.6f}",
                f"{fit_final['SSE']:.2f}", f"{fit_final['sigma']:.4f}"
            ]
        })
        st.dataframe(df_param_final, use_container_width=True, hide_index=True)
        st.download_button(
            "📥 Unduh Tabel Peramalan (CSV)",
            data=df_fc.to_csv(index=False).encode("utf-8"),
            file_name=f"Hasil_Peramalan_SARIMAX_{tahun_ramalan}.csv",
            mime="text/csv",
            use_container_width=True
        )

# --- TAB 4: EVALUASI TESTING ---
with tab4:
    st.subheader("Evaluasi Akurasi Model pada Data Testing")
    df_eval = pd.DataFrame({
        "Periode": df.loc[df["Set"] == "Testing", "Periode"].dt.strftime("%Y-%m").values,
        "Y Aktual (mm)": np.round(Y_test, 2),
        "Y Prediksi (mm)": np.round(pred_test, 2),
        "Error (mm)": np.round(error_test, 2),
        "|Error| (mm)": np.round(np.abs(error_test), 2),
        "Seasonal Naive (mm)": np.round(naive_test, 2)
    })
    fig_ev = go.Figure()
    fig_ev.add_trace(go.Scatter(x=df_eval["Periode"], y=Y_test, mode="lines+markers", name="Y Aktual", line=dict(color="#0f172a", width=2.5)))
    fig_ev.add_trace(go.Scatter(x=df_eval["Periode"], y=pred_test, mode="lines+markers", name=f"Prediksi {model_terpilih_nama}", line=dict(color="#0284c7", width=2.5)))
    fig_ev.add_trace(go.Scatter(x=df_eval["Periode"], y=naive_test, mode="lines", name="Seasonal Naive", line=dict(color="#94a3b8", dash="dot")))
    fig_ev.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20), yaxis_title="Curah Hujan (mm)")
    st.plotly_chart(fig_ev, use_container_width=True)
    st.dataframe(df_eval, use_container_width=True, hide_index=True)

# --- TAB 3: ESTIMASI & SELEKSI MODEL ---
with tab3:
    st.subheader("3A. Estimasi Awal Koefisien Regresi OLS (Data Ter-differencing, Tanpa Konstanta)")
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
        "Koefisien OLS (β)": np.round(beta_ols, 6),
        "SE": np.round(se_ols, 6),
        "t-hitung": np.round(t_ols, 6),
        "p-value": np.round(p_ols, 6)
    })
    st.dataframe(df_ols, use_container_width=True, hide_index=True)

    st.subheader("3B. Perbandingan Kandidat Model SARIMAX (Metode CSS)")
    st.dataframe(df_seleksi, use_container_width=True, hide_index=True)
    st.info(f"Model aktif saat ini: **{model_terpilih_nama}**")

# --- TAB 2: DIFFERENCING, ACF & PACF ---
with tab2:
    st.subheader("Differencing Musiman (Δ₁₂) serta Grafik ACF & PACF (Durbin-Levinson)")
    d12_Y_train = df.loc[df["Set"] == "Training", "d12_Y"].dropna().values
    acf_vals, pacf_vals = hitung_acf_pacf(d12_Y_train, max_lag=12)
    batas = 1.959964 / np.sqrt(len(d12_Y_train))

    c_acf, c_pacf = st.columns(2)
    with c_acf:
        fig_acf = px.bar(x=list(range(1, 13)), y=acf_vals, labels={"x": "Lag (k)", "y": "ACF"}, title="ACF Δ₁₂Y (Data Training)")
        fig_acf.add_hline(y=batas, line_dash="dash", line_color="red")
        fig_acf.add_hline(y=-batas, line_dash="dash", line_color="red")
        fig_acf.update_layout(height=320, margin=dict(l=15, r=15, t=40, b=15))
        st.plotly_chart(fig_acf, use_container_width=True)
    with c_pacf:
        fig_pacf = px.bar(x=list(range(1, 13)), y=pacf_vals, labels={"x": "Lag (k)", "y": "PACF"}, title="PACF Δ₁₂Y (Data Training)")
        fig_pacf.add_hline(y=batas, line_dash="dash", line_color="red")
        fig_pacf.add_hline(y=-batas, line_dash="dash", line_color="red")
        fig_pacf.update_layout(height=320, margin=dict(l=15, r=15, t=40, b=15))
        st.plotly_chart(fig_pacf, use_container_width=True)

    df_acf_tbl = pd.DataFrame({
        "Lag (k)": np.arange(1, 13),
        "ACF Δ12 Y": np.round(acf_vals, 6),
        "PACF Δ12 Y": np.round(pacf_vals, 6),
        "+Batas 95%": round(batas, 6),
        "-Batas 95%": round(-batas, 6)
    })
    st.dataframe(df_acf_tbl, use_container_width=True, hide_index=True)

# --- TAB 1: DATA & UJI STASIONERITAS ADF ---
with tab1:
    st.subheader("1A. Uji Stasioneritas Augmented Dickey-Fuller (ADF) pada Data Training")
    df_adf = pd.DataFrame({v: uji_adf_manual(df[v], n_train) for v in ["Y", "X1", "X2", "X3"]}).T
    st.dataframe(df_adf, use_container_width=True)

    st.subheader("1B. Tabel Dataset Lengkap & Pembagian Training / Testing")
    st.dataframe(
        df[["t", "Tahun", "Bulan", "Y", "X1", "X2", "X3", "Set"]],
        use_container_width=True,
        hide_index=True
    )
