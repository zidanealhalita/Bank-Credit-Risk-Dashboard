"""
================================================================================
 DASHBOARD RISK MANAGEMENT — CREDIT SCORING MODEL & EARLY WARNING SYSTEM (EWS)
================================================================================
Dibangun dengan Streamlit + Plotly + Scikit-Learn.
Menyediakan: ringkasan eksekutif, deep-dive portofolio, Early Warning System
berbasis aturan (rule-based), model credit scoring berbasis Machine Learning
(Logistic Regression + Random Forest), profil nasabah individual, simulator
what-if & stress test, serta ekspor data.

Cara menjalankan:
    pip install -r requirements.txt
    streamlit run app.py
================================================================================
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix,
    precision_score, recall_score, f1_score, accuracy_score
)

# ==============================================================================
# 0. KONFIGURASI HALAMAN & STYLE
# ==============================================================================
st.set_page_config(
    page_title="Risk Management | Credit Scoring & EWS Dashboard",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRIMARY = "#0B5FFF"
DANGER = "#E63946"
WARNING = "#F4A261"
SUCCESS = "#2A9D8F"
NEUTRAL = "#6C757D"

RISK_COLOR_MAP = {
    "Kol-1 (Lancar)": SUCCESS,
    "Kol-2 (DPK)": WARNING,
    "Kol-3 (Kurang Lancar)": DANGER,
}

st.markdown("""
<style>
    .stMetric {
        background-color: rgba(11, 95, 255, 0.05);
        border: 1px solid rgba(11, 95, 255, 0.15);
        border-radius: 10px;
        padding: 12px 14px 8px 14px;
    }
    div[data-testid="stMetricValue"] { font-size: 1.35rem; }
    .insight-box {
        background-color: rgba(11, 95, 255, 0.06);
        border-left: 4px solid #0B5FFF;
        padding: 14px 18px;
        border-radius: 6px;
        margin-bottom: 10px;
    }
    .warn-box {
        background-color: rgba(230, 57, 70, 0.07);
        border-left: 4px solid #E63946;
        padding: 14px 18px;
        border-radius: 6px;
        margin-bottom: 10px;
    }
    .section-title {
        font-size: 1.05rem;
        font-weight: 700;
        margin-top: 6px;
        margin-bottom: 2px;
        color: #0B5FFF;
    }
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

DEFAULT_PATH = "credit_risk_dataset_3500.csv"

FEATURE_COLS = [
    "Age", "Monthly_Income_IDR", "Loan_Amount_IDR", "Tenor_Months",
    "Interest_Rate_Pct", "Debt_to_Income_Ratio", "LTV", "Missed_Payments_Last_12M",
]

# ==============================================================================
# 1. FUNGSI BANTUAN (HELPERS)
# ==============================================================================

def fmt_rp(x, decimals=2):
    """Format angka rupiah menjadi format ringkas (Jt / M / T)."""
    if pd.isna(x):
        return "-"
    x = float(x)
    sign = "-" if x < 0 else ""
    x = abs(x)
    if x >= 1e12:
        return f"{sign}Rp {x/1e12:,.{decimals}f} T"
    elif x >= 1e9:
        return f"{sign}Rp {x/1e9:,.{decimals}f} M"
    elif x >= 1e6:
        return f"{sign}Rp {x/1e6:,.1f} Jt"
    else:
        return f"{sign}Rp {x:,.0f}"


def fmt_pct(x, decimals=1):
    if pd.isna(x):
        return "-"
    return f"{x*100:,.{decimals}f}%"


def make_gauge(value, title, max_value=100, thresholds=(25, 50, 75), suffix="", higher_is_bad=True):
    """Membuat gauge chart plotly untuk skor risiko."""
    if higher_is_bad:
        steps = [
            {"range": [0, thresholds[0]], "color": "rgba(42,157,143,0.35)"},
            {"range": [thresholds[0], thresholds[1]], "color": "rgba(244,162,97,0.35)"},
            {"range": [thresholds[1], thresholds[2]], "color": "rgba(230,120,70,0.35)"},
            {"range": [thresholds[2], max_value], "color": "rgba(230,57,70,0.35)"},
        ]
        bar_color = DANGER if value >= thresholds[2] else (WARNING if value >= thresholds[1] else (NEUTRAL if value >= thresholds[0] else SUCCESS))
    else:
        steps = [
            {"range": [0, thresholds[0]], "color": "rgba(230,57,70,0.25)"},
            {"range": [thresholds[0], thresholds[1]], "color": "rgba(244,162,97,0.25)"},
            {"range": [thresholds[1], max_value], "color": "rgba(42,157,143,0.25)"},
        ]
        bar_color = PRIMARY

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"suffix": suffix, "font": {"size": 30}},
        title={"text": title, "font": {"size": 15}},
        gauge={
            "axis": {"range": [0, max_value]},
            "bar": {"color": bar_color, "thickness": 0.3},
            "steps": steps,
            "threshold": {
                "line": {"color": "black", "width": 3},
                "thickness": 0.8,
                "value": value,
            },
        },
    ))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=45, b=10))
    return fig


def band_series(series, bins, labels):
    return pd.cut(series, bins=bins, labels=labels, include_lowest=True)


# ==============================================================================
# 2. LOAD DATA & FEATURE ENGINEERING
# ==============================================================================

@st.cache_data(show_spinner="Memuat dataset...")
def load_raw_data(uploaded_file):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    return pd.read_csv(DEFAULT_PATH)


@st.cache_data(show_spinner=False)
def engineer_features(df_in):
    df = df_in.copy()

    df["Risk_Flag"] = (df["SLIK_Collectibility"] != "Kol-1 (Lancar)").astype(int)
    df["NPL_Flag"] = (df["SLIK_Collectibility"] == "Kol-3 (Kurang Lancar)").astype(int)
    df["LTV"] = df["Loan_Amount_IDR"] / df["Collateral_Value_IDR"]
    df["Total_Installment_IDR"] = df["Monthly_Installment_IDR"] + df["Other_Installments_IDR"]

    df["Age_Band"] = band_series(df["Age"], [20, 30, 40, 50, 60], ["21-30", "31-40", "41-50", "51-60"])
    df["Income_Band"] = band_series(
        df["Monthly_Income_IDR"], [0, 5e6, 10e6, 15e6, 20e6, np.inf],
        ["<5 Jt", "5-10 Jt", "10-15 Jt", "15-20 Jt", ">20 Jt"]
    )
    df["DTI_Band"] = band_series(
        df["Debt_to_Income_Ratio"], [0, 0.3, 0.5, 0.7, np.inf],
        ["<0.3 (Sehat)", "0.3-0.5 (Moderat)", "0.5-0.7 (Tinggi)", ">0.7 (Sangat Tinggi)"]
    )
    df["LTV_Band"] = band_series(
        df["LTV"], [0, 0.6, 0.7, 0.8, np.inf],
        ["<60%", "60-70%", "70-80%", ">80%"]
    )
    df["Loan_Band"] = band_series(
        df["Loan_Amount_IDR"], [0, 50e6, 100e6, 200e6, 300e6, np.inf],
        ["<50 Jt", "50-100 Jt", "100-200 Jt", "200-300 Jt", ">300 Jt"]
    )
    df["DPD_Band"] = band_series(
        df["Days_Past_Due"], [-1, 0, 30, 90, np.inf],
        ["Current (0)", "1-30 Hari", "31-90 Hari", ">90 Hari"]
    )
    return df


@st.cache_resource(show_spinner="Melatih model credit scoring (Logistic Regression & Random Forest)...")
def train_models(df):
    X = df[FEATURE_COLS].copy()
    emp_dummies = pd.get_dummies(df["Employment_Type"], prefix="Emp", drop_first=True)
    X = pd.concat([X, emp_dummies], axis=1)
    feature_names = X.columns.tolist()
    y = df["Risk_Flag"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # --- Model evaluasi (holdout) ---
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    lr_eval = LogisticRegression(max_iter=2000)
    lr_eval.fit(X_train_s, y_train)
    proba_test = lr_eval.predict_proba(X_test_s)[:, 1]

    rf_eval = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42)
    rf_eval.fit(X_train, y_train)
    proba_test_rf = rf_eval.predict_proba(X_test)[:, 1]

    fpr, tpr, thresholds = roc_curve(y_test, proba_test)
    auc = roc_auc_score(y_test, proba_test)
    ks = float(np.max(tpr - fpr))
    gini = 2 * auc - 1

    fpr_rf, tpr_rf, _ = roc_curve(y_test, proba_test_rf)
    auc_rf = roc_auc_score(y_test, proba_test_rf)

    # --- Model produksi (dilatih pada seluruh data, dipakai untuk skoring semua nasabah & simulasi what-if) ---
    scaler_full = StandardScaler()
    X_full_s = scaler_full.fit_transform(X)

    prod_lr = LogisticRegression(max_iter=2000)
    prod_lr.fit(X_full_s, y)
    pd_score_all = prod_lr.predict_proba(X_full_s)[:, 1]

    prod_rf = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42)
    prod_rf.fit(X, y)

    coef_series = pd.Series(prod_lr.coef_[0], index=feature_names).sort_values()
    importance_series = pd.Series(prod_rf.feature_importances_, index=feature_names).sort_values()

    return {
        "feature_names": feature_names,
        "X_test": X_test, "y_test": y_test,
        "proba_test": proba_test, "proba_test_rf": proba_test_rf,
        "fpr": fpr, "tpr": tpr, "thresholds": thresholds, "auc": auc, "ks": ks, "gini": gini,
        "fpr_rf": fpr_rf, "tpr_rf": tpr_rf, "auc_rf": auc_rf,
        "scaler_full": scaler_full, "prod_lr": prod_lr, "prod_rf": prod_rf,
        "pd_score_all": pd_score_all,
        "coef_series": coef_series, "importance_series": importance_series,
    }


def score_hypothetical(feature_names, scaler_full, prod_lr, base_values, employment_type):
    vec = {c: 0.0 for c in feature_names}
    for k, v in base_values.items():
        if k in vec:
            vec[k] = v
    emp_col = f"Emp_{employment_type}"
    if emp_col in vec:
        vec[emp_col] = 1.0
    row = pd.DataFrame([vec])[feature_names]
    row_s = scaler_full.transform(row)
    return float(prod_lr.predict_proba(row_s)[0, 1])


def compute_ews_score(df, w_dpd=40, w_missed=30, w_dti=20, w_ltv=10):
    dpd = df["Days_Past_Due"].values.astype(float)
    dpd_pts = np.select(
        [dpd <= 0, dpd <= 30, dpd <= 90, dpd > 90],
        [0, w_dpd * 0.375, w_dpd * 0.625, w_dpd * 1.0]
    )
    mp = df["Missed_Payments_Last_12M"].values.astype(float)
    mp_pts = np.select(
        [mp == 0, mp <= 2, mp <= 5, mp > 5],
        [0, w_missed * 0.33, w_missed * 0.67, w_missed * 1.0]
    )
    dti = df["Debt_to_Income_Ratio"].values.astype(float)
    dti_pts = np.select(
        [dti < 0.3, dti < 0.5, dti < 0.7, dti >= 0.7],
        [0, w_dti * 0.25, w_dti * 0.5, w_dti * 1.0]
    )
    ltv = df["LTV"].values.astype(float)
    ltv_pts = np.select(
        [ltv < 0.7, ltv < 0.8, ltv < 0.9, ltv >= 0.9],
        [0, w_ltv * 0.3, w_ltv * 0.6, w_ltv * 1.0]
    )
    total = dpd_pts + mp_pts + dti_pts + ltv_pts
    max_total = max(w_dpd + w_missed + w_dti + w_ltv, 1e-9)
    return np.clip(total / max_total * 100, 0, 100)


def ews_tier(score, cut_low=25, cut_mid=50, cut_high=75):
    return np.select(
        [score < cut_low, score < cut_mid, score < cut_high, score >= cut_high],
        ["🟢 Aman", "🟡 Waspada", "🟠 Tinggi", "🔴 Kritis"],
        default="🔴 Kritis"
    )


TIER_ORDER = ["🟢 Aman", "🟡 Waspada", "🟠 Tinggi", "🔴 Kritis"]
TIER_COLOR = {"🟢 Aman": SUCCESS, "🟡 Waspada": "#E9C46A", "🟠 Tinggi": WARNING, "🔴 Kritis": DANGER}


# ==============================================================================
# 3. SIDEBAR — UPLOAD DATA & FILTER GLOBAL
# ==============================================================================

with st.sidebar:
    st.markdown("## 🏦 Risk Management Dashboard")
    st.caption("Credit Scoring Model & Early Warning System")
    st.divider()

    uploaded_file = st.file_uploader("📂 Upload dataset (CSV)", type=["csv"],
                                      help="Kosongkan untuk memakai dataset bawaan (credit_risk_dataset_3500.csv)")

try:
    raw_df = load_raw_data(uploaded_file)
except FileNotFoundError:
    st.error(
        "⚠️ Dataset default `credit_risk_dataset_3500.csv` tidak ditemukan. "
        "Silakan upload file CSV melalui sidebar untuk melanjutkan."
    )
    st.stop()

df_all = engineer_features(raw_df)
model_out = train_models(df_all)
df_all = df_all.copy()
df_all["PD_Score"] = model_out["pd_score_all"]

with st.sidebar:
    st.markdown("### 🔎 Filter Global Portofolio")

    emp_options = sorted(df_all["Employment_Type"].unique().tolist())
    sel_emp = st.multiselect("Jenis Pekerjaan", emp_options, default=emp_options)

    slik_options = sorted(df_all["SLIK_Collectibility"].unique().tolist())
    sel_slik = st.multiselect("Status Kolektibilitas (SLIK)", slik_options, default=slik_options)

    age_min, age_max = int(df_all["Age"].min()), int(df_all["Age"].max())
    sel_age = st.slider("Rentang Usia", age_min, age_max, (age_min, age_max))

    dti_min, dti_max = float(df_all["Debt_to_Income_Ratio"].min()), float(df_all["Debt_to_Income_Ratio"].max())
    sel_dti = st.slider("Rentang Debt-to-Income Ratio", dti_min, dti_max, (dti_min, dti_max), step=0.01)

    dpd_min, dpd_max = int(df_all["Days_Past_Due"].min()), int(df_all["Days_Past_Due"].max())
    sel_dpd = st.slider("Rentang Days Past Due (DPD)", dpd_min, dpd_max, (dpd_min, dpd_max))

    loan_min, loan_max = float(df_all["Loan_Amount_IDR"].min()), float(df_all["Loan_Amount_IDR"].max())
    sel_loan = st.slider(
        "Rentang Plafon Pinjaman (Rp)", loan_min, loan_max, (loan_min, loan_max),
        format="%.0f"
    )

    st.divider()
    st.caption(f"📅 Total data dimuat: **{len(df_all):,}** fasilitas kredit")
    st.caption("Dibangun dengan Streamlit • Plotly • Scikit-Learn")

mask = (
    df_all["Employment_Type"].isin(sel_emp)
    & df_all["SLIK_Collectibility"].isin(sel_slik)
    & df_all["Age"].between(sel_age[0], sel_age[1])
    & df_all["Debt_to_Income_Ratio"].between(sel_dti[0], sel_dti[1])
    & df_all["Days_Past_Due"].between(sel_dpd[0], sel_dpd[1])
    & df_all["Loan_Amount_IDR"].between(sel_loan[0], sel_loan[1])
)
df = df_all[mask].copy()

# ==============================================================================
# 4. HEADER
# ==============================================================================

st.title("🏦 Risk Management — Credit Scoring & Early Warning System")
st.caption(
    f"Menampilkan **{len(df):,}** dari **{len(df_all):,}** fasilitas kredit sesuai filter aktif "
    f"({fmt_rp(df['Loan_Amount_IDR'].sum())} dari total {fmt_rp(df_all['Loan_Amount_IDR'].sum())} eksposur)."
)

if len(df) == 0:
    st.warning("Tidak ada data yang sesuai dengan filter saat ini. Silakan longgarkan filter di sidebar.")
    st.stop()

tabs = st.tabs([
    "🏠 Ringkasan Eksekutif",
    "🔍 Analisis Portofolio",
    "⚠️ Early Warning System",
    "🤖 Model Credit Scoring",
    "🎯 Profil Nasabah",
    "🧪 Simulasi What-If & Stress Test",
    "📁 Data & Ekspor",
])

# ==============================================================================
# TAB 1 — RINGKASAN EKSEKUTIF
# ==============================================================================
with tabs[0]:
    total_loans = len(df)
    total_exposure = df["Loan_Amount_IDR"].sum()
    npl_ratio = df["NPL_Flag"].mean()
    dpk_ratio = (df["SLIK_Collectibility"] == "Kol-2 (DPK)").mean()
    avg_rate = df["Interest_Rate_Pct"].mean()
    avg_dti = df["Debt_to_Income_Ratio"].mean()
    avg_ltv = df["LTV"].mean()
    exposure_at_risk = df.loc[df["Risk_Flag"] == 1, "Loan_Amount_IDR"].sum()
    avg_missed = df["Missed_Payments_Last_12M"].mean()
    avg_pd = df["PD_Score"].mean()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Fasilitas Kredit", f"{total_loans:,}")
    c2.metric("Total Eksposur", fmt_rp(total_exposure))
    c3.metric("NPL Ratio (Kol-3)", fmt_pct(npl_ratio), help="Kurang Lancar / total fasilitas")
    c4.metric("Special Mention (Kol-2)", fmt_pct(dpk_ratio))
    c5.metric("Rata-rata Suku Bunga", f"{avg_rate:,.2f}%")

    c6, c7, c8, c9, c10 = st.columns(5)
    c6.metric("Rata-rata DTI", f"{avg_dti:.2f}")
    c7.metric("Rata-rata LTV", fmt_pct(avg_ltv))
    c8.metric("Eksposur Berisiko (Kol-2+3)", fmt_rp(exposure_at_risk))
    c9.metric("Rata-rata Tunggakan/12bln", f"{avg_missed:.2f}x")
    c10.metric("Rata-rata Predicted PD", fmt_pct(avg_pd))

    st.markdown("---")
    colA, colB, colC = st.columns([1.1, 1.3, 1])

    with colA:
        st.markdown('<p class="section-title">Komposisi Kolektibilitas</p>', unsafe_allow_html=True)
        basis = st.radio("Basis tampilan", ["Jumlah Nasabah", "Total Eksposur"], horizontal=True, key="donut_basis")
        val_col = "Loan_Amount_IDR" if basis == "Total Eksposur" else None
        if val_col:
            pie_df = df.groupby("SLIK_Collectibility", observed=True)[val_col].sum().reset_index()
            fig = px.pie(pie_df, names="SLIK_Collectibility", values=val_col, hole=0.5,
                         color="SLIK_Collectibility", color_discrete_map=RISK_COLOR_MAP)
        else:
            pie_df = df["SLIK_Collectibility"].value_counts().reset_index()
            pie_df.columns = ["SLIK_Collectibility", "count"]
            fig = px.pie(pie_df, names="SLIK_Collectibility", values="count", hole=0.5,
                         color="SLIK_Collectibility", color_discrete_map=RISK_COLOR_MAP)
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.1))
        st.plotly_chart(fig, use_container_width=True)

    with colB:
        st.markdown('<p class="section-title">Eksposur per Jenis Pekerjaan berdasarkan Status</p>', unsafe_allow_html=True)
        grp = df.groupby(["Employment_Type", "SLIK_Collectibility"], observed=True)["Loan_Amount_IDR"].sum().reset_index()
        fig2 = px.bar(grp, x="Employment_Type", y="Loan_Amount_IDR", color="SLIK_Collectibility",
                      color_discrete_map=RISK_COLOR_MAP, barmode="stack")
        fig2.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Total Eksposur (Rp)",
                            xaxis_title="", legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig2, use_container_width=True)

    with colC:
        st.markdown('<p class="section-title">Skor Risiko Portofolio</p>', unsafe_allow_html=True)
        fig3 = make_gauge(avg_pd * 100, "Rata-rata Predicted PD (%)", max_value=100,
                           thresholds=(10, 25, 40), suffix="%")
        st.plotly_chart(fig3, use_container_width=True)

    st.markdown("---")
    st.markdown('<p class="section-title">💡 Insight Otomatis</p>', unsafe_allow_html=True)

    worst_emp = df.groupby("Employment_Type", observed=True)["Risk_Flag"].mean().idxmax()
    worst_emp_rate = df.groupby("Employment_Type", observed=True)["Risk_Flag"].mean().max()
    worst_dti_band = df.groupby("DTI_Band", observed=True)["Risk_Flag"].mean().idxmax()
    worst_dti_rate = df.groupby("DTI_Band", observed=True)["Risk_Flag"].mean().max()
    top_loan_band_exposure = df.groupby("Loan_Band", observed=True)["Loan_Amount_IDR"].sum().idxmax()

    insight_lines = [
        f"Segmen **{worst_emp}** memiliki tingkat risiko (Kol-2/Kol-3) tertinggi sebesar **{fmt_pct(worst_emp_rate)}** dari total fasilitas pada segmen tersebut.",
        f"Kelompok DTI **{worst_dti_band}** menunjukkan tingkat risiko tertinggi sebesar **{fmt_pct(worst_dti_rate)}** — mengindikasikan beban cicilan terhadap pendapatan sangat memengaruhi kualitas kredit.",
        f"Konsentrasi eksposur terbesar berada pada kelompok plafon **{top_loan_band_exposure}**.",
        f"Total eksposur yang berpotensi bermasalah (Kol-2 & Kol-3) mencapai **{fmt_rp(exposure_at_risk)}** atau **{fmt_pct(exposure_at_risk/total_exposure if total_exposure else 0)}** dari total portofolio yang difilter.",
    ]
    for line in insight_lines:
        st.markdown(f'<div class="insight-box">📌 {line}</div>', unsafe_allow_html=True)

# ==============================================================================
# TAB 2 — ANALISIS PORTOFOLIO
# ==============================================================================
with tabs[1]:
    st.markdown('<p class="section-title">Distribusi Variabel Numerik vs Status Risiko</p>', unsafe_allow_html=True)
    col1, col2 = st.columns([1, 3])
    with col1:
        num_var = st.selectbox(
            "Pilih variabel",
            ["Age", "Monthly_Income_IDR", "Loan_Amount_IDR", "Debt_to_Income_Ratio",
             "LTV", "Interest_Rate_Pct", "Tenor_Months", "Missed_Payments_Last_12M"],
            key="dist_var"
        )
        nbins = st.slider("Jumlah bins histogram", 10, 60, 30, key="nbins_hist")
        overlay_mode = st.radio("Mode tampilan", ["overlay", "group"], horizontal=True, key="hist_mode")
    with col2:
        fig = px.histogram(df, x=num_var, color="SLIK_Collectibility", nbins=nbins,
                            color_discrete_map=RISK_COLOR_MAP, barmode=overlay_mode, opacity=0.75)
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    col3, col4 = st.columns(2)
    with col3:
        st.markdown('<p class="section-title">Peta Panas Tingkat Risiko (Bad Rate %)</p>', unsafe_allow_html=True)
        dim_options = {
            "Kelompok Usia": "Age_Band", "Jenis Pekerjaan": "Employment_Type",
            "Kelompok DTI": "DTI_Band", "Kelompok LTV": "LTV_Band",
            "Kelompok Pendapatan": "Income_Band", "Kelompok Plafon": "Loan_Band",
        }
        dim1 = st.selectbox("Dimensi baris", list(dim_options.keys()), index=0, key="heat_dim1")
        dim2 = st.selectbox("Dimensi kolom", list(dim_options.keys()), index=2, key="heat_dim2")
        pivot = df.pivot_table(values="Risk_Flag", index=dim_options[dim1], columns=dim_options[dim2],
                                aggfunc="mean", observed=True) * 100
        fig_hm = px.imshow(pivot, text_auto=".1f", color_continuous_scale="RdYlGn_r", aspect="auto")
        fig_hm.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), coloraxis_colorbar_title="Bad Rate %")
        st.plotly_chart(fig_hm, use_container_width=True)

    with col4:
        st.markdown('<p class="section-title">Korelasi Antar Variabel Numerik</p>', unsafe_allow_html=True)
        corr_cols = ["Age", "Monthly_Income_IDR", "Loan_Amount_IDR", "Tenor_Months",
                     "Interest_Rate_Pct", "Debt_to_Income_Ratio", "LTV",
                     "Missed_Payments_Last_12M", "Days_Past_Due", "Risk_Flag"]
        corr = df[corr_cols].corr()
        fig_corr = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
        fig_corr.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_corr, use_container_width=True)

    st.markdown("---")
    col5, col6 = st.columns([1.4, 1])
    with col5:
        st.markdown('<p class="section-title">Scatter Plot Interaktif: DTI vs LTV</p>', unsafe_allow_html=True)
        size_var = st.selectbox("Ukuran bubble berdasarkan", ["Loan_Amount_IDR", "Monthly_Income_IDR"], key="scatter_size")
        fig_sc = px.scatter(
            df, x="Debt_to_Income_Ratio", y="LTV", color="SLIK_Collectibility",
            size=size_var, size_max=28, opacity=0.65, color_discrete_map=RISK_COLOR_MAP,
            hover_data=["Loan_ID", "Customer_ID", "Employment_Type", "Age", "PD_Score"]
        )
        fig_sc.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_sc, use_container_width=True)

    with col6:
        st.markdown('<p class="section-title">Boxplot Variabel per Status SLIK</p>', unsafe_allow_html=True)
        box_var = st.selectbox(
            "Pilih variabel", ["Debt_to_Income_Ratio", "LTV", "Monthly_Income_IDR",
                                "Interest_Rate_Pct", "Loan_Amount_IDR"], key="box_var"
        )
        fig_box = px.box(df, x="SLIK_Collectibility", y=box_var, color="SLIK_Collectibility",
                          color_discrete_map=RISK_COLOR_MAP, points="outliers")
        fig_box.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

# ==============================================================================
# TAB 3 — EARLY WARNING SYSTEM
# ==============================================================================
with tabs[2]:
    st.markdown(
        '<div class="insight-box">Early Warning System (EWS) di sini menggunakan pendekatan '
        '<b>rule-based scoring</b> (0-100) yang menggabungkan 4 indikator utama: keterlambatan '
        'pembayaran berjalan (DPD), riwayat tunggakan 12 bulan terakhir, rasio DTI, dan LTV. '
        'Bobot masing-masing indikator dapat disesuaikan di bawah untuk simulasi kebijakan.</div>',
        unsafe_allow_html=True
    )

    with st.expander("⚙️ Kustomisasi Bobot & Ambang Batas EWS", expanded=False):
        wc1, wc2, wc3, wc4 = st.columns(4)
        w_dpd = wc1.slider("Bobot DPD", 0, 60, 40, key="w_dpd")
        w_missed = wc2.slider("Bobot Tunggakan 12bln", 0, 60, 30, key="w_missed")
        w_dti = wc3.slider("Bobot DTI", 0, 60, 20, key="w_dti")
        w_ltv = wc4.slider("Bobot LTV", 0, 60, 10, key="w_ltv")

        tc1, tc2, tc3 = st.columns(3)
        cut_low = tc1.slider("Ambang Waspada (≥)", 0, 100, 25, key="cut_low")
        cut_mid = tc2.slider("Ambang Tinggi (≥)", 0, 100, 50, key="cut_mid")
        cut_high = tc3.slider("Ambang Kritis (≥)", 0, 100, 75, key="cut_high")

    df["EWS_Score"] = compute_ews_score(df, w_dpd, w_missed, w_dti, w_ltv)
    df["EWS_Tier"] = ews_tier(df["EWS_Score"], cut_low, cut_mid, cut_high)

    tier_stats = df.groupby("EWS_Tier", observed=True).agg(
        Jumlah=("Loan_ID", "count"), Eksposur=("Loan_Amount_IDR", "sum")
    ).reindex(TIER_ORDER).fillna(0)

    cols = st.columns(4)
    for i, tier in enumerate(TIER_ORDER):
        jumlah = int(tier_stats.loc[tier, "Jumlah"]) if tier in tier_stats.index else 0
        eksposur = tier_stats.loc[tier, "Eksposur"] if tier in tier_stats.index else 0
        cols[i].metric(f"{tier}", f"{jumlah:,} nasabah", fmt_rp(eksposur))

    st.markdown("---")
    colL, colR = st.columns([1, 1.4])
    with colL:
        st.markdown('<p class="section-title">Distribusi Skor EWS</p>', unsafe_allow_html=True)
        fig_ews = px.histogram(df, x="EWS_Score", color="EWS_Tier", nbins=40,
                                color_discrete_map=TIER_COLOR)
        fig_ews.update_layout(height=350, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_ews, use_container_width=True)

    with colR:
        st.markdown('<p class="section-title">Proporsi Tier terhadap Eksposur</p>', unsafe_allow_html=True)
        fig_tier = px.bar(tier_stats.reset_index(), x="EWS_Tier", y="Eksposur", color="EWS_Tier",
                           color_discrete_map=TIER_COLOR, text_auto=".2s")
        fig_tier.update_layout(height=350, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
                                yaxis_title="Total Eksposur (Rp)")
        st.plotly_chart(fig_tier, use_container_width=True)

    st.markdown("---")
    st.markdown('<p class="section-title">📋 Watchlist Nasabah</p>', unsafe_allow_html=True)
    wl1, wl2 = st.columns([1, 3])
    with wl1:
        sel_tiers = st.multiselect("Tampilkan tier", TIER_ORDER, default=["🟠 Tinggi", "🔴 Kritis"], key="wl_tier")
        top_n = st.slider("Jumlah baris ditampilkan", 5, 200, 25, key="wl_topn")

    watchlist = df[df["EWS_Tier"].isin(sel_tiers)].sort_values("EWS_Score", ascending=False).head(top_n)
    display_cols = ["Loan_ID", "Customer_ID", "Employment_Type", "Age", "EWS_Score", "EWS_Tier",
                     "PD_Score", "Debt_to_Income_Ratio", "LTV", "Days_Past_Due",
                     "Missed_Payments_Last_12M", "Loan_Amount_IDR", "SLIK_Collectibility"]

    with wl2:
        st.dataframe(
            watchlist[display_cols],
            column_config={
                "EWS_Score": st.column_config.ProgressColumn("Skor EWS", min_value=0, max_value=100, format="%.0f"),
                "PD_Score": st.column_config.ProgressColumn("Predicted PD", min_value=0, max_value=1, format="%.2f"),
                "Loan_Amount_IDR": st.column_config.NumberColumn("Plafon (Rp)", format="Rp %d"),
                "Debt_to_Income_Ratio": st.column_config.NumberColumn("DTI", format="%.2f"),
                "LTV": st.column_config.NumberColumn("LTV", format="%.2f"),
            },
            use_container_width=True, height=380, hide_index=True,
        )

    csv_watchlist = watchlist[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Unduh Watchlist (CSV)", csv_watchlist, "watchlist_ews.csv", "text/csv")

# ==============================================================================
# TAB 4 — MODEL CREDIT SCORING (ML)
# ==============================================================================
with tabs[3]:
    st.markdown(
        '<div class="insight-box">Model credit scoring dilatih menggunakan <b>Logistic Regression</b> '
        '(model utama, interpretable — cocok untuk scorecard) dan <b>Random Forest</b> (model pembanding/challenger). '
        'Target model adalah <b>Risk Flag</b> = 1 jika status SLIK Kol-2 (DPK) atau Kol-3 (Kurang Lancar). '
        'Evaluasi dilakukan pada data holdout (25% data, tidak dipakai saat pelatihan).</div>',
        unsafe_allow_html=True
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("AUC — Logistic Regression", f"{model_out['auc']:.3f}")
    m2.metric("AUC — Random Forest", f"{model_out['auc_rf']:.3f}")
    m3.metric("KS Statistic", f"{model_out['ks']:.3f}")
    m4.metric("Gini Coefficient", f"{model_out['gini']:.3f}")

    st.markdown("---")
    thr = st.slider("🎚️ Ambang Batas Klasifikasi (Threshold Probability)", 0.0, 1.0, 0.5, 0.01, key="model_thr")
    y_test = model_out["y_test"]
    proba_test = model_out["proba_test"]
    y_pred = (proba_test >= thr).astype(int)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Accuracy", f"{acc:.3f}")
    p2.metric("Precision", f"{prec:.3f}")
    p3.metric("Recall (Sensitivity)", f"{rec:.3f}")
    p4.metric("F1-Score", f"{f1:.3f}")

    colA, colB, colC = st.columns(3)
    with colA:
        st.markdown('<p class="section-title">ROC Curve</p>', unsafe_allow_html=True)
        idx_thr = int(np.argmin(np.abs(model_out["thresholds"] - thr)))
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=model_out["fpr"], y=model_out["tpr"], mode="lines",
                                      name=f"Logistic (AUC={model_out['auc']:.3f})", line=dict(color=PRIMARY, width=3)))
        fig_roc.add_trace(go.Scatter(x=model_out["fpr_rf"], y=model_out["tpr_rf"], mode="lines",
                                      name=f"Random Forest (AUC={model_out['auc_rf']:.3f})",
                                      line=dict(color=NEUTRAL, width=2, dash="dot")))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Guess",
                                      line=dict(color="lightgray", dash="dash")))
        fig_roc.add_trace(go.Scatter(
            x=[model_out["fpr"][idx_thr]], y=[model_out["tpr"][idx_thr]], mode="markers",
            marker=dict(size=12, color=DANGER), name=f"Threshold={thr:.2f}"
        ))
        fig_roc.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                               xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                               legend=dict(orientation="h", y=-0.3))
        st.plotly_chart(fig_roc, use_container_width=True)

    with colB:
        st.markdown('<p class="section-title">Confusion Matrix</p>', unsafe_allow_html=True)
        cm = confusion_matrix(y_test, y_pred)
        fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                            labels=dict(x="Prediksi", y="Aktual", color="Jumlah"),
                            x=["Lancar (0)", "Berisiko (1)"], y=["Lancar (0)", "Berisiko (1)"])
        fig_cm.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_cm, use_container_width=True)

    with colC:
        st.markdown('<p class="section-title">Kurva KS (Kolmogorov-Smirnov)</p>', unsafe_allow_html=True)
        fig_ks = go.Figure()
        fig_ks.add_trace(go.Scatter(x=model_out["thresholds"], y=model_out["tpr"], mode="lines",
                                     name="TPR (Sensitivity)", line=dict(color=DANGER)))
        fig_ks.add_trace(go.Scatter(x=model_out["thresholds"], y=model_out["fpr"], mode="lines",
                                     name="FPR (1-Specificity)", line=dict(color=SUCCESS)))
        fig_ks.update_xaxes(range=[0, 1])
        fig_ks.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                              xaxis_title="Threshold Skor", yaxis_title="Rate",
                              legend=dict(orientation="h", y=-0.3))
        st.plotly_chart(fig_ks, use_container_width=True)

    st.markdown("---")
    colD, colE = st.columns(2)
    with colD:
        st.markdown('<p class="section-title">Koefisien Logistic Regression (Arah Pengaruh)</p>', unsafe_allow_html=True)
        coef = model_out["coef_series"]
        colors = [DANGER if v > 0 else SUCCESS for v in coef.values]
        fig_coef = go.Figure(go.Bar(x=coef.values, y=coef.index, orientation="h", marker_color=colors))
        fig_coef.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10),
                                xaxis_title="Koefisien (standardized) — Merah: menaikkan risiko, Hijau: menurunkan risiko")
        st.plotly_chart(fig_coef, use_container_width=True)

    with colE:
        st.markdown('<p class="section-title">Feature Importance — Random Forest</p>', unsafe_allow_html=True)
        imp = model_out["importance_series"]
        fig_imp = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=PRIMARY))
        fig_imp.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Importance")
        st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown("---")
    st.markdown('<p class="section-title">🎓 Pemetaan Skor ke Grade Kredit (Kalibrasi Model)</p>', unsafe_allow_html=True)
    grade_df = df.copy()
    try:
        grade_df["Grade"] = pd.qcut(grade_df["PD_Score"], q=6, labels=["A (Terbaik)", "B", "C", "D", "E", "F (Terburuk)"])
    except ValueError:
        grade_df["Grade"] = pd.cut(grade_df["PD_Score"], bins=6, labels=["A (Terbaik)", "B", "C", "D", "E", "F (Terburuk)"])
    grade_summary = grade_df.groupby("Grade", observed=True).agg(
        Jumlah_Nasabah=("Loan_ID", "count"),
        Rata2_PD=("PD_Score", "mean"),
        Bad_Rate_Aktual=("Risk_Flag", "mean"),
        Total_Eksposur=("Loan_Amount_IDR", "sum"),
    ).reset_index()
    grade_summary["Rata2_PD"] = grade_summary["Rata2_PD"].apply(fmt_pct)
    grade_summary["Bad_Rate_Aktual"] = grade_summary["Bad_Rate_Aktual"].apply(fmt_pct)
    grade_summary["Total_Eksposur"] = grade_summary["Total_Eksposur"].apply(lambda x: fmt_rp(x))
    st.dataframe(grade_summary, use_container_width=True, hide_index=True)
    st.caption("Semakin tinggi grade (mendekati F), semakin tinggi rata-rata predicted PD **dan** semakin tinggi pula bad rate aktual — mengindikasikan model terkalibrasi dengan baik terhadap data historis.")

# ==============================================================================
# TAB 5 — PROFIL NASABAH INDIVIDUAL
# ==============================================================================
with tabs[4]:
    st.markdown('<p class="section-title">🔍 Cari Nasabah</p>', unsafe_allow_html=True)
    search_col1, search_col2 = st.columns([1, 2])
    with search_col1:
        search_text = st.text_input("Cari berdasarkan Loan ID / Customer ID", "")
    candidates = df_all
    if search_text.strip():
        candidates = df_all[
            df_all["Loan_ID"].str.contains(search_text, case=False, na=False)
            | df_all["Customer_ID"].str.contains(search_text, case=False, na=False)
        ]
    if len(candidates) == 0:
        st.warning("Tidak ditemukan nasabah dengan kata kunci tersebut.")
        st.stop()

    with search_col2:
        loan_choice = st.selectbox("Pilih Loan ID", candidates["Loan_ID"].tolist())

    cust = df_all[df_all["Loan_ID"] == loan_choice].iloc[0]

    st.markdown("---")
    colP1, colP2, colP3 = st.columns([1.3, 1, 1])
    with colP1:
        st.markdown(f"### 👤 {cust['Loan_ID']} · {cust['Customer_ID']}")
        st.markdown(f"**Status SLIK:** :{'green' if cust['SLIK_Collectibility']=='Kol-1 (Lancar)' else ('orange' if cust['SLIK_Collectibility']=='Kol-2 (DPK)' else 'red')}[{cust['SLIK_Collectibility']}]")
        info_grid = {
            "Usia": f"{cust['Age']} tahun", "Jenis Pekerjaan": cust["Employment_Type"],
            "Pendapatan Bulanan": fmt_rp(cust["Monthly_Income_IDR"]),
            "Plafon Pinjaman": fmt_rp(cust["Loan_Amount_IDR"]),
            "Tenor": f"{cust['Tenor_Months']} bulan", "Suku Bunga": f"{cust['Interest_Rate_Pct']:.2f}%",
            "Cicilan Bulanan": fmt_rp(cust["Monthly_Installment_IDR"]),
            "Cicilan Lain": fmt_rp(cust["Other_Installments_IDR"]),
            "DTI": f"{cust['Debt_to_Income_Ratio']:.2f}", "LTV": fmt_pct(cust["LTV"]),
            "Nilai Agunan": fmt_rp(cust["Collateral_Value_IDR"]),
            "Days Past Due": f"{cust['Days_Past_Due']} hari",
            "Tunggakan 12 Bulan Terakhir": f"{cust['Missed_Payments_Last_12M']}x",
        }
        info_df = pd.DataFrame(list(info_grid.items()), columns=["Atribut", "Nilai"])
        st.table(info_df.set_index("Atribut"))

    with colP2:
        st.plotly_chart(make_gauge(cust["PD_Score"] * 100, "Predicted PD (%)", 100, (10, 25, 40), "%"),
                         use_container_width=True)
        ews_val = compute_ews_score(pd.DataFrame([cust]), 40, 30, 20, 10)[0]
        st.plotly_chart(make_gauge(ews_val, "Skor Early Warning", 100, (25, 50, 75)), use_container_width=True)

    with colP3:
        st.markdown('<p class="section-title">Profil vs Rata-rata Portofolio</p>', unsafe_allow_html=True)
        segment_df = df_all[df_all["Employment_Type"] == cust["Employment_Type"]]

        def norm(val, colname):
            lo, hi = df_all[colname].min(), df_all[colname].max()
            return 0 if hi == lo else float((val - lo) / (hi - lo) * 100)

        radar_cols = ["Debt_to_Income_Ratio", "LTV", "Missed_Payments_Last_12M", "Interest_Rate_Pct", "PD_Score"]
        radar_labels = ["DTI", "LTV", "Tunggakan 12bln", "Suku Bunga", "Predicted PD"]
        cust_vals = [norm(cust[c], c) for c in radar_cols]
        port_vals = [norm(df_all[c].mean(), c) for c in radar_cols]
        seg_vals = [norm(segment_df[c].mean(), c) for c in radar_cols]

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(r=cust_vals + [cust_vals[0]], theta=radar_labels + [radar_labels[0]],
                                             fill="toself", name="Nasabah Ini", line_color=DANGER))
        fig_radar.add_trace(go.Scatterpolar(r=seg_vals + [seg_vals[0]], theta=radar_labels + [radar_labels[0]],
                                             fill="toself", name=f"Rata-rata {cust['Employment_Type']}", line_color=WARNING, opacity=0.6))
        fig_radar.add_trace(go.Scatterpolar(r=port_vals + [port_vals[0]], theta=radar_labels + [radar_labels[0]],
                                             fill="toself", name="Rata-rata Portofolio", line_color=PRIMARY, opacity=0.4))
        fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                                 height=430, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig_radar, use_container_width=True)

    st.markdown("---")
    st.markdown('<p class="section-title">📝 Narasi & Rekomendasi Otomatis</p>', unsafe_allow_html=True)
    notes = []
    if cust["Days_Past_Due"] > 0:
        notes.append(f"Nasabah saat ini memiliki tunggakan berjalan selama **{cust['Days_Past_Due']} hari**.")
    if cust["Missed_Payments_Last_12M"] >= 3:
        notes.append(f"Riwayat tunggakan dalam 12 bulan terakhir tergolong **tinggi** ({cust['Missed_Payments_Last_12M']}x).")
    if cust["Debt_to_Income_Ratio"] > 0.5:
        notes.append(f"Rasio DTI sebesar **{cust['Debt_to_Income_Ratio']:.2f}** berada di atas ambang batas sehat (0.5), menandakan beban cicilan cukup besar terhadap pendapatan.")
    if cust["LTV"] > 0.8:
        notes.append(f"LTV sebesar **{fmt_pct(cust['LTV'])}** tergolong tinggi, mengurangi bantalan (buffer) nilai agunan terhadap outstanding pinjaman.")
    if not notes:
        notes.append("Tidak ditemukan indikator peringatan dini yang signifikan pada profil nasabah ini — profil tergolong **sehat**.")

    box_class = "warn-box" if cust["Risk_Flag"] == 1 else "insight-box"
    for n in notes:
        st.markdown(f'<div class="{box_class}">📌 {n}</div>', unsafe_allow_html=True)

# ==============================================================================
# TAB 6 — SIMULASI WHAT-IF & STRESS TEST
# ==============================================================================
with tabs[5]:
    sub1, sub2 = st.tabs(["🧪 What-If Individual", "🌪️ Stress Test Portofolio"])

    with sub1:
        st.markdown(
            '<div class="insight-box">Ubah parameter nasabah hipotetis di bawah untuk melihat perkiraan '
            'probability of default (PD) secara real-time menggunakan model produksi (Logistic Regression).</div>',
            unsafe_allow_html=True
        )
        prefill_choice = st.selectbox(
            "Mulai dari profil nasabah (opsional)",
            ["— Kosongkan / Custom —"] + df_all["Loan_ID"].tolist()[:200], key="whatif_prefill"
        )
        if prefill_choice != "— Kosongkan / Custom —":
            base = df_all[df_all["Loan_ID"] == prefill_choice].iloc[0]
        else:
            base = df_all.iloc[0]

        wc1, wc2, wc3 = st.columns(3)
        with wc1:
            wi_age = st.slider("Usia", 21, 60, int(base["Age"]), key="wi_age")
            wi_income = st.number_input("Pendapatan Bulanan (Rp)", 1_000_000, 100_000_000,
                                         int(base["Monthly_Income_IDR"]), step=500_000, key="wi_income")
            wi_emp = st.selectbox("Jenis Pekerjaan", emp_options,
                                   index=emp_options.index(base["Employment_Type"]) if base["Employment_Type"] in emp_options else 0,
                                   key="wi_emp")
        with wc2:
            wi_loan = st.number_input("Plafon Pinjaman (Rp)", 5_000_000, 600_000_000,
                                       int(base["Loan_Amount_IDR"]), step=1_000_000, key="wi_loan")
            wi_tenor = st.slider("Tenor (bulan)", 12, 60, int(base["Tenor_Months"]), step=6, key="wi_tenor")
            wi_rate = st.slider("Suku Bunga (%)", 8.0, 20.0, float(base["Interest_Rate_Pct"]), step=0.25, key="wi_rate")
        with wc3:
            wi_dti = st.slider("Debt-to-Income Ratio", 0.05, 2.0, float(base["Debt_to_Income_Ratio"]), step=0.01, key="wi_dti")
            wi_ltv = st.slider("Loan-to-Value Ratio", 0.3, 1.2, float(base["LTV"]), step=0.01, key="wi_ltv")
            wi_missed = st.slider("Tunggakan 12 Bulan Terakhir", 0, 12, int(base["Missed_Payments_Last_12M"]), key="wi_missed")

        base_inputs = {
            "Age": wi_age, "Monthly_Income_IDR": wi_income, "Loan_Amount_IDR": wi_loan,
            "Tenor_Months": wi_tenor, "Interest_Rate_Pct": wi_rate, "Debt_to_Income_Ratio": wi_dti,
            "LTV": wi_ltv, "Missed_Payments_Last_12M": wi_missed,
        }
        pd_hypo = score_hypothetical(model_out["feature_names"], model_out["scaler_full"], model_out["prod_lr"],
                                      base_inputs, wi_emp)
        ews_hypo_input = pd.DataFrame([{
            "Days_Past_Due": 0 if wi_missed == 0 else min(wi_missed * 10, 95),
            "Missed_Payments_Last_12M": wi_missed, "Debt_to_Income_Ratio": wi_dti, "LTV": wi_ltv,
        }])
        ews_hypo = compute_ews_score(ews_hypo_input)[0]

        rc1, rc2, rc3 = st.columns(3)
        with rc1:
            st.plotly_chart(make_gauge(pd_hypo * 100, "Predicted PD Hipotetis (%)", 100, (10, 25, 40), "%"),
                             use_container_width=True)
        with rc2:
            st.plotly_chart(make_gauge(ews_hypo, "Estimasi Skor EWS", 100, (25, 50, 75)), use_container_width=True)
        with rc3:
            st.markdown('<p class="section-title">Interpretasi</p>', unsafe_allow_html=True)
            if pd_hypo < 0.10:
                verdict, color = "RISIKO RENDAH — Layak dipertimbangkan untuk approval standar.", SUCCESS
            elif pd_hypo < 0.25:
                verdict, color = "RISIKO MODERAT — Perlu mitigasi tambahan (agunan/penjamin) atau penyesuaian tenor.", WARNING
            elif pd_hypo < 0.40:
                verdict, color = "RISIKO TINGGI — Disarankan penurunan plafon atau syarat lebih ketat.", "#E67646"
            else:
                verdict, color = "RISIKO SANGAT TINGGI — Disarankan untuk ditolak atau memerlukan review komite kredit.", DANGER
            st.markdown(f'<div class="warn-box" style="border-left-color:{color}">📌 {verdict}</div>', unsafe_allow_html=True)
            st.caption("Interpretasi bersifat indikatif berdasarkan ambang batas PD yang umum dipakai dalam credit scoring, bukan keputusan final.")

    with sub2:
        st.markdown(
            '<div class="insight-box">Simulasikan skenario makro (pelemahan pendapatan, kenaikan suku bunga, '
            'kenaikan DTI) terhadap seluruh portofolio yang sedang difilter, lalu bandingkan proyeksi tingkat '
            'risiko sebelum dan sesudah skenario.</div>', unsafe_allow_html=True
        )
        sc1, sc2, sc3 = st.columns(3)
        shock_income = sc1.slider("Penurunan Pendapatan (%)", 0, 50, 10, key="shock_income")
        shock_rate = sc2.slider("Kenaikan Suku Bunga (bps)", 0, 500, 100, key="shock_rate")
        shock_missed = sc3.slider("Tambahan Tunggakan (kali/12bln)", 0, 5, 1, key="shock_missed")

        df_stress = df.copy()
        df_stress["Monthly_Income_IDR"] = df_stress["Monthly_Income_IDR"] * (1 - shock_income / 100)
        df_stress["Interest_Rate_Pct"] = df_stress["Interest_Rate_Pct"] + shock_rate / 100
        df_stress["Debt_to_Income_Ratio"] = df_stress["Debt_to_Income_Ratio"] * (1 + shock_income / 100)
        df_stress["Missed_Payments_Last_12M"] = df_stress["Missed_Payments_Last_12M"] + shock_missed

        X_stress = df_stress[FEATURE_COLS].copy()
        emp_dummies_stress = pd.get_dummies(df_stress["Employment_Type"], prefix="Emp", drop_first=True)
        X_stress = pd.concat([X_stress, emp_dummies_stress], axis=1)
        X_stress = X_stress.reindex(columns=model_out["feature_names"], fill_value=0)
        X_stress_s = model_out["scaler_full"].transform(X_stress)
        pd_stress = model_out["prod_lr"].predict_proba(X_stress_s)[:, 1]

        before_avg = df["PD_Score"].mean()
        after_avg = pd_stress.mean()
        before_high = (df["PD_Score"] >= 0.25).mean()
        after_high = (pd_stress >= 0.25).mean()
        before_exposure_risk = df.loc[df["PD_Score"] >= 0.25, "Loan_Amount_IDR"].sum()
        after_exposure_risk = df_stress.loc[pd_stress >= 0.25, "Loan_Amount_IDR"].sum()

        sm1, sm2, sm3 = st.columns(3)
        sm1.metric("Rata-rata Predicted PD", fmt_pct(after_avg), delta=fmt_pct(after_avg - before_avg))
        sm2.metric("Persentase Nasabah Risiko Tinggi (PD≥25%)", fmt_pct(after_high), delta=fmt_pct(after_high - before_high))
        sm3.metric("Eksposur Berisiko Tinggi", fmt_rp(after_exposure_risk),
                   delta=fmt_rp(after_exposure_risk - before_exposure_risk))

        colX, colY = st.columns(2)
        with colX:
            st.markdown('<p class="section-title">Distribusi PD: Sebelum vs Sesudah Skenario</p>', unsafe_allow_html=True)
            hist_df = pd.concat([
                pd.DataFrame({"PD": df["PD_Score"], "Skenario": "Sebelum"}),
                pd.DataFrame({"PD": pd_stress, "Skenario": "Sesudah Stress Test"}),
            ])
            fig_stress = px.histogram(hist_df, x="PD", color="Skenario", barmode="overlay", nbins=40,
                                       color_discrete_map={"Sebelum": PRIMARY, "Sesudah Stress Test": DANGER}, opacity=0.6)
            fig_stress.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_stress, use_container_width=True)

        with colY:
            st.markdown('<p class="section-title">Perbandingan NPL Proyeksi per Segmen</p>', unsafe_allow_html=True)
            comp_df = pd.DataFrame({
                "Employment_Type": df_stress["Employment_Type"].values,
                "Sebelum": df["PD_Score"].values, "Sesudah": pd_stress,
            })
            comp_grp = comp_df.groupby("Employment_Type").mean(numeric_only=True).reset_index().melt(
                id_vars="Employment_Type", var_name="Skenario", value_name="Rata2_PD"
            )
            fig_comp = px.bar(comp_grp, x="Employment_Type", y="Rata2_PD", color="Skenario", barmode="group",
                               color_discrete_map={"Sebelum": PRIMARY, "Sesudah": DANGER})
            fig_comp.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Rata-rata Predicted PD")
            st.plotly_chart(fig_comp, use_container_width=True)

        st.caption(
            "Catatan metodologi: skenario stress test bersifat simulatif (deterministic shock) yang diterapkan pada "
            "fitur input model, lalu skor ulang dihitung menggunakan model produksi yang sama. Hasil ini adalah alat "
            "bantu analisis manajemen risiko, bukan proyeksi keuangan resmi."
        )

# ==============================================================================
# TAB 7 — DATA & EKSPOR
# ==============================================================================
with tabs[6]:
    st.markdown('<p class="section-title">📁 Data Tervalidasi (sesuai filter aktif)</p>', unsafe_allow_html=True)

    default_cols = ["Loan_ID", "Customer_ID", "Age", "Employment_Type", "Monthly_Income_IDR",
                     "Loan_Amount_IDR", "Tenor_Months", "Interest_Rate_Pct", "Debt_to_Income_Ratio",
                     "LTV", "Days_Past_Due", "Missed_Payments_Last_12M", "SLIK_Collectibility",
                     "PD_Score"]
    all_cols = df.columns.tolist()
    sel_cols = st.multiselect("Pilih kolom yang ditampilkan", all_cols, default=default_cols)

    st.dataframe(df[sel_cols], use_container_width=True, height=420, hide_index=True)

    st.markdown("---")
    colE1, colE2, colE3 = st.columns(3)
    with colE1:
        csv_filtered = df[sel_cols].to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Unduh Data Terfilter (CSV)", csv_filtered, "data_terfilter.csv", "text/csv")
    with colE2:
        csv_full_scored = df_all.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Unduh Seluruh Data + Skor PD (CSV)", csv_full_scored, "data_lengkap_dengan_skor.csv", "text/csv")
    with colE3:
        summary_stats = df.describe(include="all").transpose()
        csv_summary = summary_stats.to_csv().encode("utf-8")
        st.download_button("⬇️ Unduh Ringkasan Statistik (CSV)", csv_summary, "ringkasan_statistik.csv", "text/csv")

    st.markdown("---")
    st.markdown('<p class="section-title">📊 Ringkasan Statistik Deskriptif</p>', unsafe_allow_html=True)
    st.dataframe(df.describe(include="all").transpose(), use_container_width=True)

st.markdown("---")
st.caption(
    "⚠️ **Disclaimer**: Dashboard ini merupakan alat bantu analisis internal untuk fungsi manajemen risiko "
    "dan tidak menggantikan kebijakan kredit resmi, proses persetujuan, maupun pelaporan regulasi (OJK/SLIK). "
    "Seluruh skor (PD, EWS) bersifat estimatif berdasarkan data historis yang tersedia."
)
