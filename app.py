# -*- coding: utf-8 -*-
"""
Peramalan Curah Hujan Kota Surabaya dengan SARIMAX
Y  = Curah hujan (mm)       X1 = Kelembapan (%)
X2 = Suhu (°C)              X3 = Kecepatan angin (m/s)
Metode estimasi: CSS (Conditional Sum of Squares), sama dengan perhitungan manual di Excel.
"""
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy.optimize import minimize
from scipy import stats

st.set_page_config(page_title="Peramalan Curah Hujan Surabaya - SARIMAX", page_icon="🌧️", layout="wide")

S = 12  # periode musiman (bulanan)
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
# kandidat: (p, q, P, Q)  -> d = 0 dan D = 1 (hasil uji ADF dan ACF)
KANDIDAT = {
    "M1": (0, 0, 0, 1),
    "M2": (1, 0, 0, 1),
    "M3": (0, 1, 0, 1),
    "M4": (1, 0, 1, 0),
    "M5": (0, 0, 1, 1),
}


def nama_model(spec, d=0, D=1):
    p, q, P, Q = spec
    return f"SARIMAX({p},{d},{q})({P},{D},{Q}){S}"


# ----------------------------------------------------------------------------
# 1. DATA
# ----------------------------------------------------------------------------
@st.cache_data
def baca_data(file_bytes=None, nama=None):
    if file_bytes is None:
        df = pd.read_csv("data_curah_hujan.csv")
    elif nama.lower().endswith(".csv"):
        import io
        df = pd.read_csv(io.BytesIO(file_bytes))
    else:
        import io
        raw = pd.read_excel(io.BytesIO(file_bytes), header=None)
        baris = raw.index[raw.apply(lambda r: r.astype(str).str.strip().eq("Tahun").any(), axis=1)][0]
        kol = raw.loc[baris].astype(str).str.strip().eq("Tahun").idxmax()
        df = raw.iloc[baris + 1:, kol:kol + 6].copy()
        df.columns = ["Tahun", "Bulan", "Y", "X1", "X2", "X3"]
        df["Tahun"] = df["Tahun"].ffill()
        df = df.dropna(subset=["Y"]).astype(float)
    df = df[["Tahun", "Bulan", "Y", "X1", "X2", "X3"]].reset_index(drop=True)
    df["Tahun"] = df["Tahun"].astype(int)
    df["Bulan"] = df["Bulan"].astype(int)
    df["Periode"] = pd.to_datetime(dict(year=df["Tahun"], month=df["Bulan"], day=1))
    df["t"] = np.arange(1, len(df) + 1)
    return df


# ----------------------------------------------------------------------------
# 2. FUNGSI STATISTIK
# ----------------------------------------------------------------------------
def diff_musiman(a):
    """Δ12 z(t) = z(t) - z(t-12); 12 nilai pertama tidak ada (diisi 0 = pra-sampel)."""
    a = np.asarray(a, float)
    out = np.zeros_like(a)
    out[S:] = a[S:] - a[:-S]
    return out


def uji_adf(x):
    """ADF dengan konstanta dan 1 lag: Δy(t) = α + γ y(t-1) + δ Δy(t-1) + e."""
    x = np.asarray(x, float)
    dy = np.diff(x)
    Yv = dy[1:]
    X = np.column_stack([np.ones(len(Yv)), x[1:-1], dy[:-1]])
    b, *_ = np.linalg.lstsq(X, Yv, rcond=None)
    res = Yv - X @ b
    sigma2 = res @ res / (len(Yv) - X.shape[1])
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
    return dict(gamma=b[1], se=se[1], t=b[1] / se[1], n=len(Yv))


def acf(x, nlags):
    x = np.asarray(x, float)
    m = x.mean()
    den = np.sum((x - m) ** 2)
    return np.array([np.sum((x[:-k] - m) * (x[k:] - m)) / den for k in range(1, nlags + 1)])


def pacf_dl(r):
    """PACF lewat rekursi Durbin-Levinson dari ACF r(1..K)."""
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


# ----------------------------------------------------------------------------
# 3. SARIMAX (CSS) - rumus sama persis dengan Excel
# ----------------------------------------------------------------------------
def galat(par, DY, DX, N):
    """u(t) dan e(t) untuk t=1..N. par = [b1,b2,b3,phi,theta,Phi,Theta]."""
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


@st.cache_data(show_spinner=False)
def estimasi(DY, DX, N, spec, starts=8):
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
        r2 = minimize(f, r1.x, method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-8, maxiter=20000))
        if best is None or r2.fun < best[0]:
            best = (r2.fun, r2.x)
    par = np.zeros(7)
    par[idx] = best[1]
    return par, best[0]


def ramal(par, DX_all, Y_all, N, total):
    """Ramalan dari t=N+1..total. DX_all = Δ12 X untuk semua t (aktual / skenario)."""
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
    for t in range(N + 1, total + 1):
        U[t] = ph * U[t - 1] + Ph * U[t - 12] - ph * Ph * U[t - 13] - th * E[t - 1] - Th * E[t - 12] + th * Th * E[t - 13]
        Yh[t] = Yh[t - 12] + U[t] + DX_all[t - 1] @ b
    return Yh[N + 1:]


def ukuran_akurasi(aktual, pred):
    err = aktual - pred
    return dict(RMSE=float(np.sqrt(np.mean(err ** 2))), MAE=float(np.mean(np.abs(err))),
                MAPE=float(np.mean(np.abs(err) / aktual) * 100))


# ----------------------------------------------------------------------------
# 4. TAMPILAN
# ----------------------------------------------------------------------------
st.title("🌧️ Peramalan Curah Hujan Kota Surabaya dengan SARIMAX")
st.caption("Tugas Akhir Peramalan Bisnis · Y = curah hujan, X1 = kelembapan, X2 = suhu, X3 = kecepatan angin")

with st.sidebar:
    st.header("⚙️ Pengaturan")
    up = st.file_uploader("Unggah data (opsional, .xlsx / .csv)", type=["xlsx", "csv"])
    st.caption("Tanpa unggahan, aplikasi memakai data Surabaya 2021-2025 bawaan.")
    kriteria = st.radio("Kriteria pemilihan model", ["BIC", "AIC"], index=0)
    skenario = st.radio("Nilai X di tahun peramalan", ["Rata-rata bulanan historis", "Isi sendiri"], index=0)

df = baca_data(up.getvalue() if up else None, up.name if up else None)
n_tot = len(df)
if n_tot < 36:
    st.error("Data minimal 36 bulan.")
    st.stop()
n_train = int(round(0.8 * n_tot))
Y = df["Y"].values
X = df[["X1", "X2", "X3"]].values
DY = diff_musiman(Y)
DX = np.column_stack([diff_musiman(X[:, i]) for i in range(3)])
tr = df.iloc[:n_train]

tabs = st.tabs(["1 Data", "2 Statistik & ADF", "3 Differencing, ACF/PACF", "4 Identifikasi Model",
                "5 Estimasi Parameter", "6 Seleksi & Diagnostik", "7 Evaluasi Testing", "8 Peramalan Final"])

# ---- TAB 1
with tabs[0]:
    st.subheader("Data dan preprocessing")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah bulan", n_tot)
    c2.metric("Data training", n_train)
    c3.metric("Data testing", n_tot - n_train)
    c4.metric("Data kosong", int(df[["Y", "X1", "X2", "X3"]].isna().sum().sum()))
    d = df.copy()
    d["Set"] = np.where(d["t"] <= n_train, "Training", "Testing")
    st.dataframe(d[["t", "Tahun", "Bulan", "Y", "X1", "X2", "X3", "Set"]], width="stretch", height=300)
    fig = go.Figure(go.Scatter(x=df["Periode"], y=df["Y"], mode="lines+markers", name="Curah hujan"))
    fig.add_vline(x=df["Periode"].iloc[n_train - 1], line_dash="dash", annotation_text="batas training | testing")
    fig.update_layout(title="Curah hujan bulanan (mm)", height=350, margin=dict(t=40, b=10))
    st.plotly_chart(fig, width="stretch")

# ---- TAB 2
with tabs[1]:
    st.subheader("Statistik deskriptif")
    st.dataframe(df[["Y", "X1", "X2", "X3"]].describe().T.round(2), width="stretch")
    st.subheader("Uji stasioneritas ADF (data training)")
    st.write("H0: data tidak stasioner (ada akar unit). H0 ditolak jika **t-ADF < nilai kritis 5% (−2,93)**.")
    baris = []
    for v in ["Y", "X1", "X2", "X3"]:
        r = uji_adf(tr[v].values)
        baris.append(dict(Variabel=v, n=r["n"], gamma=round(r["gamma"], 4), SE=round(r["se"], 4),
                          t_ADF=round(r["t"], 3), Keputusan="Stasioner" if r["t"] < -2.93 else "Tidak stasioner"))
    adf_df = pd.DataFrame(baris)
    st.dataframe(adf_df, width="stretch", hide_index=True)
    d_ord = 0 if (adf_df["Keputusan"] == "Stasioner").all() else 1
    st.info(f"Orde differencing non-musiman **d = {d_ord}**.")

# ---- TAB 3
with tabs[2]:
    st.subheader("Differencing musiman (lag 12)")
    st.write("Rumus: Δ12 Y(t) = Y(t) − Y(t−12). Diterapkan juga ke X1, X2, X3.")
    dd = df[["Periode", "Y", "X1", "X2", "X3"]].copy()
    for i, v in enumerate(["Y", "X1", "X2", "X3"]):
        dd["Δ12 " + v] = np.where(df["t"] > S, DY if i == 0 else DX[:, i - 1], np.nan)
    st.dataframe(dd.round(2), width="stretch", height=300)
    nl = 13
    w = DY[S:n_train]
    r_lvl = acf(tr["Y"].values, nl)
    r_dif = acf(w, nl)
    p_dif = pacf_dl(r_dif)
    batas = 1.96 / np.sqrt(len(w))
    batas_lvl = 1.96 / np.sqrt(n_train)
    tabel = pd.DataFrame({"Lag": range(1, nl + 1), "ACF Y level": r_lvl, "ACF Δ12 Y": r_dif, "PACF Δ12 Y": p_dif}).round(4)
    colA, colB = st.columns([1, 2])
    colA.dataframe(tabel, hide_index=True, height=420)
    colA.caption(f"Batas 95%: level ±{batas_lvl:.3f}; differencing ±{batas:.3f}")
    for judul, nilai in [("ACF Δ12 Y", r_dif), ("PACF Δ12 Y", p_dif)]:
        f = go.Figure(go.Bar(x=list(range(1, nl + 1)), y=nilai))
        f.add_hline(y=batas, line_dash="dash", line_color="red")
        f.add_hline(y=-batas, line_dash="dash", line_color="red")
        f.update_layout(title=judul, height=230, margin=dict(t=40, b=10))
        colB.plotly_chart(f, width="stretch")
    D_ord = 1 if abs(r_lvl[11]) > batas_lvl else 0
    st.info(f"ACF level Y lag 12 = {r_lvl[11]:.3f} (batas {batas_lvl:.3f}) → pola musiman {'ADA' if D_ord else 'tidak ada'}; **D = {D_ord}**.")

# ---- TAB 4
with tabs[3]:
    st.subheader("Identifikasi model")
    st.markdown(
        "- Lag non-musiman 1–3 tidak signifikan → p = 0 dan q = 0 sebagai model dasar, p = 1 atau q = 1 sebagai variasi.\n"
        "- Lag 12 signifikan (negatif besar) pada ACF → MA musiman Q = 1.\n"
        "- PACF lag 12 juga signifikan → AR musiman P = 1 ikut dijadikan kandidat.")
    kt = pd.DataFrame([dict(Model=k, Notasi=nama_model(v), p=v[0], q=v[1], P=v[2], Q=v[3]) for k, v in KANDIDAT.items()])
    st.dataframe(kt, hide_index=True, width="stretch")

# ---- hitung semua kandidat (training)
hasil = {}
with st.spinner("Mengestimasi kandidat model..."):
    for k, spec in KANDIDAT.items():
        par, sse = estimasi(DY[:n_train], DX[:n_train], n_train, spec)
        n_eff = n_train - S
        kk = 3 + sum(spec)
        aic = n_eff * np.log(sse / n_eff) + 2 * kk
        bic = n_eff * np.log(sse / n_eff) + kk * np.log(n_eff)
        hasil[k] = dict(par=par, sse=sse, n=n_eff, k=kk, AIC=aic, BIC=bic)
terpilih = min(hasil, key=lambda m: hasil[m][kriteria])
spec_t = KANDIDAT[terpilih]
par_t = hasil[terpilih]["par"]

# ---- TAB 5
with tabs[4]:
    st.subheader("Estimasi parameter (training)")
    st.write("Model: Δ12 Y = β1·Δ12 X1 + β2·Δ12 X2 + β3·Δ12 X3 + u(t),  dengan u(t) mengikuti ARMA musiman. "
             "Parameter dicari dengan meminimumkan SSE = Σ e(t)².")
    nm = ["β1 (X1)", "β2 (X2)", "β3 (X3)", "φ", "θ", "Φ", "Θ"]
    pt = pd.DataFrame({k: v["par"] for k, v in hasil.items()}, index=nm).T
    pt["SSE"] = [hasil[k]["sse"] for k in pt.index]
    st.dataframe(pt.round(4), width="stretch")
    st.caption("Nilai 0 = parameter tidak dipakai pada model tersebut.")

# ---- TAB 6
with tabs[5]:
    st.subheader("Seleksi model: AIC dan BIC")
    sel = pd.DataFrame([dict(Model=k, Notasi=nama_model(KANDIDAT[k]), k=v["k"], n=v["n"], SSE=v["sse"],
                             AIC=v["AIC"], BIC=v["BIC"]) for k, v in hasil.items()])
    st.dataframe(sel.round(2), hide_index=True, width="stretch")
    st.success(f"Model terpilih ({kriteria} terkecil): **{terpilih} – {nama_model(spec_t)}**")

    st.subheader("Diagnostik residual model terpilih")
    u, e = galat(par_t, DY[:n_train], DX[:n_train], n_train)
    ee = e[13:]
    n_e = len(ee)
    st.write(f"Rata-rata residual = {ee.mean():.2f}, simpangan baku = {ee.std(ddof=1):.2f}")
    r_res = acf(ee, 12)
    Q = n_e * (n_e + 2) * np.cumsum(r_res ** 2 / (n_e - np.arange(1, 13)))
    n_arma = sum(spec_t)
    lb = pd.DataFrame({"Lag": range(1, 13), "ACF residual": r_res, "Q Ljung-Box": Q})
    lb["df"] = lb["Lag"] - n_arma
    lb["p-value"] = [stats.chi2.sf(q_, d_) if d_ > 0 else np.nan for q_, d_ in zip(lb["Q Ljung-Box"], lb["df"])]
    st.dataframe(lb.round(4), hide_index=True, width="stretch")
    p12 = lb["p-value"].iloc[-1]
    st.write(("✅ Residual white noise (p > 0,05): model layak." if p12 > 0.05 else "⚠️ Residual masih berautokorelasi (p ≤ 0,05)."),
             f"p-value Ljung-Box lag 12 = {p12:.4f}")
    jb = stats.jarque_bera(ee)
    st.write(f"Jarque-Bera = {jb.statistic:.2f}, p-value = {jb.pvalue:.4g} → "
             + ("residual normal." if jb.pvalue > 0.05 else "residual tidak normal (ada outlier/hujan ekstrem)."))

# ---- TAB 7
with tabs[6]:
    st.subheader("Evaluasi data testing")
    Yh = ramal(par_t, DX, Y, n_train, n_tot)
    akt = Y[n_train:]
    ev = pd.DataFrame({"Periode": df["Periode"].iloc[n_train:].dt.strftime("%b-%Y").values, "Y aktual": akt, "Y prediksi": Yh,
                       "Error": akt - Yh, "|Error|": np.abs(akt - Yh), "APE (%)": np.abs(akt - Yh) / akt * 100})
    naive = Y[n_train - S:n_tot - S]
    m = ukuran_akurasi(akt, Yh)
    mn = ukuran_akurasi(akt, naive)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RMSE", f"{m['RMSE']:.2f} mm")
    c2.metric("MAE", f"{m['MAE']:.2f} mm")
    c3.metric("MAPE", f"{m['MAPE']:.2f} %")
    c4.metric("RMSE naive musiman", f"{mn['RMSE']:.2f} mm")
    st.dataframe(ev.round(2), hide_index=True, width="stretch")
    f = go.Figure()
    f.add_scatter(x=df["Periode"].iloc[n_train:], y=akt, name="Aktual", mode="lines+markers")
    f.add_scatter(x=df["Periode"].iloc[n_train:], y=Yh, name="Prediksi SARIMAX", mode="lines+markers")
    f.update_layout(height=350, title="Aktual vs prediksi (testing)", margin=dict(t=40, b=10))
    st.plotly_chart(f, width="stretch")
    st.caption("MAPE kategori: <10% sangat akurat, 10–20% baik, 20–50% cukup, >50% kurang. "
               "MAPE bulan kemarau sering besar karena nilai aktualnya kecil.")

# ---- TAB 8
with tabs[7]:
    st.subheader("Peramalan final 12 bulan ke depan")
    par_f, sse_f = estimasi(DY, DX, n_tot, spec_t)
    sigma = np.sqrt(sse_f / (n_tot - S))
    st.write(f"Model **{nama_model(spec_t)}** diestimasi ulang memakai seluruh {n_tot} data. σ = {sigma:.2f}")
    awal = df["Periode"].iloc[-1]
    per_f = pd.date_range(awal + pd.offsets.MonthBegin(1), periods=12, freq="MS")
    rata = df.groupby("Bulan")[["X1", "X2", "X3"]].mean()
    Xf = pd.DataFrame(rata.loc[per_f.month].values, columns=["X1", "X2", "X3"])
    Xf.insert(0, "Periode", per_f.strftime("%b-%Y"))
    if skenario == "Isi sendiri":
        st.write("Ubah nilai X di tabel berikut (klik sel untuk mengedit):")
        Xf = st.data_editor(Xf, hide_index=True, width="stretch", disabled=["Periode"])
    else:
        st.write("Nilai X masa depan = rata-rata bulanan historis (asumsi skenario).")
        st.dataframe(Xf.round(2), hide_index=True, width="stretch")
    X_all = np.vstack([X, Xf[["X1", "X2", "X3"]].values.astype(float)])
    DX_all = np.column_stack([diff_musiman(X_all[:, i]) for i in range(3)])
    Y_ramal = ramal(par_f, DX_all, Y, n_tot, n_tot + 12)
    ph, th = par_f[3], par_f[4]
    psi = [1.0]
    for j in range(1, 12):
        psi.append((-th if j == 1 else 0) + ph * psi[-1])
    se = sigma * np.sqrt(np.cumsum(np.square(psi)))
    z = stats.norm.ppf(0.975)
    hasil_f = pd.DataFrame({"Periode": per_f.strftime("%b-%Y"), "Ramalan Y (mm)": Y_ramal, "SE": se,
                            "Batas bawah 95%": np.maximum(0, Y_ramal - z * se), "Batas atas 95%": Y_ramal + z * se})
    st.dataframe(hasil_f.round(2), hide_index=True, width="stretch")
    f = go.Figure()
    f.add_scatter(x=df["Periode"], y=df["Y"], name="Aktual", mode="lines")
    f.add_scatter(x=per_f, y=Y_ramal, name="Ramalan", mode="lines+markers", line=dict(color="crimson"))
    f.add_scatter(x=per_f, y=hasil_f["Batas atas 95%"], name="Batas atas", line=dict(dash="dash", color="gray"))
    f.add_scatter(x=per_f, y=hasil_f["Batas bawah 95%"], name="Batas bawah", line=dict(dash="dash", color="gray"),
                  fill="tonexty", fillcolor="rgba(150,150,150,0.15)")
    f.update_layout(height=420, title="Curah hujan aktual dan ramalan (mm)", margin=dict(t=40, b=10))
    st.plotly_chart(f, width="stretch")
    st.download_button("⬇️ Unduh hasil ramalan (CSV)", hasil_f.round(2).to_csv(index=False).encode("utf-8"),
                       file_name="ramalan_curah_hujan.csv", mime="text/csv")
