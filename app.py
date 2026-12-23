import streamlit as st
import pandas as pd
import torch

st.set_page_config(
    page_title="Prediksi Customer Churn - Telco",
    page_icon="📊",
    layout="wide",
)

@st.cache_resource
def load_model_bundle(path: str = "model_churn.pth"):
    return torch.load(path, map_location="cpu", weights_only=False)


st.title("Sistem Prediksi Customer Churn (Telco)")
st.caption("Tugas Besar Machine Learning - Part 3 | Alsya Hamdu Kusuma (202343501502)")

try:
    bundle = load_model_bundle("model_churn.pth")
    model = bundle["model"]
    scaler = bundle["scaler"]
    feature_columns = bundle["columns"]
    num_cols = bundle["num_cols"]
except FileNotFoundError:
    st.error(
        "File `model_churn.pth` tidak ditemukan. "
        "Pastikan `model_churn.pth` berada di folder yang sama dengan `app.py`."
    )
    st.stop()

st.subheader("Masukkan Data Pelanggan")

with st.form("churn_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Profil Pelanggan**")
        gender = st.selectbox("Jenis Kelamin (gender)", ["Female", "Male"])
        senior = st.selectbox("Lansia (SeniorCitizen)", [0, 1], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")
        partner = st.selectbox("Memiliki Pasangan (Partner)", ["Yes", "No"])
        dependents = st.selectbox("Memiliki Tanggungan (Dependents)", ["Yes", "No"])
        tenure = st.number_input("Lama Berlangganan / bulan (tenure)", min_value=0, max_value=120, value=12)

    with col2:
        st.markdown("**Layanan Telepon & Internet**")
        phone_service = st.selectbox("PhoneService", ["Yes", "No"])
        multiple_lines = st.selectbox("MultipleLines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("InternetService", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("OnlineSecurity", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("OnlineBackup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox("DeviceProtection", ["No", "Yes", "No internet service"])

    with col3:
        st.markdown("**Tambahan & Pembayaran**")
        tech_support = st.selectbox("TechSupport", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("StreamingTV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("StreamingMovies", ["No", "Yes", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("PaperlessBilling", ["Yes", "No"])
        payment_method = st.selectbox(
            "PaymentMethod",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = st.number_input("Biaya Bulanan (MonthlyCharges)", min_value=0.0, value=70.0, step=0.5)
        total_charges = st.number_input("Total Biaya (TotalCharges)", min_value=0.0, value=840.0, step=1.0)

    submitted = st.form_submit_button("Prediksi Churn", use_container_width=True)

if submitted:
    raw_input = pd.DataFrame(
        [
            {
                "gender": gender,
                "SeniorCitizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless_billing,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
            }
        ]
    )

    input_encoded = pd.get_dummies(raw_input)
    input_aligned = input_encoded.reindex(columns=feature_columns, fill_value=0)
    input_aligned[num_cols] = scaler.transform(input_aligned[num_cols])

    pred = model.predict(input_aligned)[0]
    prob = model.predict_proba(input_aligned)[0][1]

    st.divider()
    st.subheader("Hasil Prediksi")
    if pred == 1:
        st.error(f"Pelanggan berpotensi **CHURN** (Probabilitas: {prob * 100:.2f}%)")
    else:
        st.success(f"Pelanggan diprediksi **TIDAK CHURN** (Probabilitas Churn: {prob * 100:.2f}%)")