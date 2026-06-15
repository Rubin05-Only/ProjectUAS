
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.graph_objects as go

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

# ─────────────────────────────────────────────
# LOAD ASSETS
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    model  = joblib.load("best_model_churn.pkl")
    scaler = joblib.load("scaler.pkl")
    with open("feature_names.json") as f:
        feature_names = json.load(f)
    with open("top_features.json") as f:
        top_features = json.load(f)
    return model, scaler, feature_names, top_features

model, scaler, feature_names, top_features = load_model()

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.title("📊 Customer Churn Prediction")
st.markdown("### Prediksi apakah pelanggan akan **Churn** atau tidak")
st.markdown("---")

# ─────────────────────────────────────────────
# SIDEBAR — INPUT FITUR
# ─────────────────────────────────────────────
st.sidebar.header("🔧 Input Data Pelanggan")
st.sidebar.markdown("Isi informasi pelanggan di bawah ini:")

def user_input():
    gender            = st.sidebar.selectbox("Gender", ["Male", "Female"])
    age               = st.sidebar.slider("Usia (tahun)", 18, 80, 35)
    subscription_type = st.sidebar.selectbox("Subscription Type", ["Free", "Basic", "Premium"])
    is_premium_user   = st.sidebar.selectbox("Premium User?", [0, 1])
    total_visits      = st.sidebar.slider("Total Kunjungan", 0, 500, 50)
    avg_session_time  = st.sidebar.slider("Avg Session Time (menit)", 0.0, 120.0, 15.0)
    pages_per_session = st.sidebar.slider("Pages per Session", 0.0, 30.0, 5.0)
    email_open_rate   = st.sidebar.slider("Email Open Rate (%)", 0.0, 1.0, 0.3)
    email_click_rate  = st.sidebar.slider("Email Click Rate (%)", 0.0, 1.0, 0.1)
    total_spent       = st.sidebar.number_input("Total Spent ($)", 0.0, 10000.0, 500.0)
    avg_order_value   = st.sidebar.number_input("Avg Order Value ($)", 0.0, 1000.0, 100.0)
    discount_used     = st.sidebar.selectbox("Discount Used?", [0, 1])
    support_tickets   = st.sidebar.slider("Support Tickets", 0, 20, 2)
    refund_requested  = st.sidebar.selectbox("Refund Requested?", [0, 1])
    delivery_delay_days = st.sidebar.slider("Delivery Delay (hari)", 0, 30, 3)
    satisfaction_score  = st.sidebar.slider("Satisfaction Score", 1.0, 5.0, 3.5)
    nps_score         = st.sidebar.slider("NPS Score", -100, 100, 20)
    marketing_spend   = st.sidebar.number_input("Marketing Spend/User ($)", 0.0, 500.0, 50.0)
    lifetime_value    = st.sidebar.number_input("Lifetime Value ($)", 0.0, 50000.0, 2000.0)
    last_3_month_freq = st.sidebar.slider("Pembelian 3 Bulan Terakhir", 0, 30, 5)
    days_since_signup   = st.sidebar.slider("Hari Sejak Signup", 0, 3000, 365)
    days_since_purchase = st.sidebar.slider("Hari Sejak Pembelian Terakhir", 0, 1000, 30)

    # Encode kategorikal
    gender_enc   = 1 if gender == "Male" else 0
    sub_map      = {"Free": 0, "Basic": 1, "Premium": 2}
    sub_enc      = sub_map[subscription_type]

    data = {
        "gender": gender_enc,
        "age": age,
        "subscription_type": sub_enc,
        "is_premium_user": is_premium_user,
        "total_visits": total_visits,
        "avg_session_time": avg_session_time,
        "pages_per_session": pages_per_session,
        "email_open_rate": email_open_rate,
        "email_click_rate": email_click_rate,
        "total_spent": total_spent,
        "avg_order_value": avg_order_value,
        "discount_used": discount_used,
        "support_tickets": support_tickets,
        "refund_requested": refund_requested,
        "delivery_delay_days": delivery_delay_days,
        "satisfaction_score": satisfaction_score,
        "nps_score": nps_score,
        "marketing_spend_per_user": marketing_spend,
        "lifetime_value": lifetime_value,
        "last_3_month_purchase_freq": last_3_month_freq,
        "days_since_signup": days_since_signup,
        "days_since_purchase": days_since_purchase
    }
    return pd.DataFrame([data])

input_df = user_input()

# ─────────────────────────────────────────────
# MAIN — TAMPILAN INPUT & PREDIKSI
# ─────────────────────────────────────────────
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📋 Data Input Pelanggan")
    st.dataframe(input_df.T.rename(columns={0: "Nilai"}), use_container_width=True)

with col2:
    st.subheader("🎯 Hasil Prediksi")

    # Prepare input sesuai feature_names lalu pilih top_features
    input_aligned = pd.DataFrame(columns=feature_names)
    for col in input_df.columns:
        if col in feature_names:
            input_aligned[col] = input_df[col].values

    input_aligned = input_aligned.fillna(0)

    # Scale
    input_scaled = scaler.transform(input_aligned)

    # Pilih top features
    feat_idx = [feature_names.index(f) for f in top_features if f in feature_names]
    input_final = input_scaled[:, feat_idx]

    # Prediksi
    pred       = model.predict(input_final)[0]
    pred_proba = model.predict_proba(input_final)[0]

    # Tampilkan hasil
    if pred == 1:
        st.error("### 🔴 CHURN — Pelanggan berpotensi BERHENTI!")
        st.metric("Probabilitas Churn", f"{pred_proba[1]*100:.1f}%", 
                  delta=f"+{(pred_proba[1]-0.5)*100:.1f}% dari baseline")
    else:
        st.success("### 🟢 TIDAK CHURN — Pelanggan kemungkinan BERTAHAN!")
        st.metric("Probabilitas Tidak Churn", f"{pred_proba[0]*100:.1f}%",
                  delta=f"+{(pred_proba[0]-0.5)*100:.1f}% dari baseline")

    # Gauge Chart Probabilitas
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=pred_proba[1] * 100,
        title={"text": "Probabilitas Churn (%)", "font": {"size": 14}},
        delta={"reference": 50},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": "crimson" if pred == 1 else "green"},
            "steps": [
                {"range": [0, 30],  "color": "#d4edda"},
                {"range": [30, 70], "color": "#fff3cd"},
                {"range": [70, 100],"color": "#f8d7da"}
            ],
            "threshold": {
                "line": {"color": "black", "width": 3},
                "thickness": 0.75,
                "value": 50
            }
        }
    ))
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ─────────────────────────────────────────────
# INFO FITUR
# ─────────────────────────────────────────────
with st.expander("ℹ️ Penjelasan Fitur Utama"):
    st.markdown("""
    | Fitur | Keterangan |
    |-------|-----------|
    | satisfaction_score | Skor kepuasan pelanggan (1-5) |
    | nps_score | Net Promoter Score (-100 s/d 100) |
    | total_spent | Total pengeluaran pelanggan ($) |
    | lifetime_value | Nilai total pelanggan selama berlangganan |
    | support_tickets | Jumlah tiket dukungan yang dibuat |
    | days_since_purchase | Berapa hari sejak transaksi terakhir |
    | delivery_delay_days | Rata-rata keterlambatan pengiriman |
    | email_open_rate | Tingkat pembukaan email marketing |
    | refund_requested | Apakah pernah meminta refund |
    """)

st.caption("🎓 UAS Bengkel Koding Data Science — Universitas Dian Nuswantoro")
