from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
DATA = pd.read_csv(BASE / "mobile_prices.csv")
@st.cache_resource
def load_model():
    return joblib.load(BASE / "mobile_price_classification_model.joblib")
model = load_model()
features = list(model.feature_names_in_)
st.set_page_config(page_title="Mobile Price", page_icon="📱")
st.title("Mobile Price Classification")
st.write("Telefon ozelliklerini gir; model fiyat araligini tahmin etsin.")
with st.form("mobile_form"):
    cols = st.columns(2)
    row = {}
    for i, name in enumerate(features):
        median = float(DATA[name].median())
        low, high = float(DATA[name].min()), float(DATA[name].max())
        with cols[i % 2]:
            row[name] = st.number_input(name.replace("_", " "), min_value=low, max_value=high, value=median)
    submit = st.form_submit_button("Fiyat araligini tahmin et", type="primary")
if submit:
    pred = int(model.predict(pd.DataFrame([row], columns=features))[0])
    st.success(f"Tahmini fiyat sinifi: {pred}")
    st.caption("0 en dusuk, 3 en yuksek fiyat araligini gosterir.")
with st.expander("Veri setini incele"):
    st.write("Kayit sayisi:", len(DATA))
    st.dataframe(DATA.head(10), use_container_width=True)

