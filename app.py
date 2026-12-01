import streamlit as st
import pandas as pd
import joblib

# Memuat model dan fitur
model = joblib.load('model_harga_emas.pkl')
fitur = joblib.load('fitur_harga_emas.pkl')
nilai_default = joblib.load('nilai_default.pkl')

st.set_page_config(
    page_title="Prediksi Harga Emas",
    page_icon="🪙",
    layout="wide"
)

st.title("🪙 Aplikasi Prediksi Harga Emas")
st.write(
    "Prediksi arah pergerakan harga emas berdasarkan "
    "faktor ekonomi global menggunakan Machine Learning."
)

st.subheader("Masukkan Data Faktor Ekonomi")

# Input faktor ekonomi utama
kolom_input = [
    'gold_close',
    'silver_close',
    'dxy_close',
    'us_10y_yield',
    'vix_close',
    'wti_close',
    'sp500_close'
]

data_input = nilai_default.copy()

for kolom in kolom_input:
    if kolom in fitur:
        data_input[kolom] = st.number_input(
            kolom,
            value=float(nilai_default[kolom]),
            format="%.4f"
        )

if st.button("Prediksi Harga Emas"):
    input_df = pd.DataFrame([data_input], columns=fitur)

    hasil = model.predict(input_df)[0]

    st.subheader("Hasil Prediksi")

    if hasil == 1:
        st.success("Prediksi: Harga emas BESOK NAIK 📈")
    else:
        st.warning("Prediksi: Harga emas BESOK TURUN atau TETAP 📉")

    st.caption(
        "Hasil merupakan prediksi model, bukan jaminan pergerakan harga."
    )
