from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).with_name("best_engine_model.joblib")
THRESHOLD = 0.50
SENSORS = {
    "engine_rpm": ("Engine speed (RPM)", 800.0),
    "lub_oil_pressure": ("Lubricating oil pressure", 3.0),
    "fuel_pressure": ("Fuel pressure", 6.0),
    "coolant_pressure": ("Coolant pressure", 2.0),
    "lub_oil_temp": ("Lubricating oil temperature", 78.0),
    "coolant_temp": ("Coolant temperature", 78.0),
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("Engine Maintenance Screening")
st.write("Enter six engine sensor readings in the same units as the training dataset.")
if not MODEL_PATH.is_file():
    st.info("Run the GitHub Actions training workflow to publish the model first.")
    st.stop()

model = load_model()
with st.form("engine_readings"):
    values = {
        name: st.number_input(label, value=default)
        for name, (label, default) in SENSORS.items()
    }
    submitted = st.form_submit_button("Predict")

if submitted:
    positive_sensors = ("engine_rpm", "lub_oil_pressure", "fuel_pressure", "coolant_pressure")
    if any(values[name] <= 0 for name in positive_sensors):
        st.error("Engine speed and all pressure readings must be greater than zero.")
        st.stop()
    inputs = pd.DataFrame([values], columns=list(model.feature_names_in_))
    label_one_index = list(model.classes_).index(1)
    score = float(model.predict_proba(inputs)[0, label_one_index])
    decision = "Flag for inspection" if score >= THRESHOLD else "Below inspection cutoff"
    st.metric("Maintenance score", f"{score:.1%}")
    st.write(f"**{decision}** at the {THRESHOLD:.2f} cutoff.")
    st.caption("Use this score to prioritize inspections during the supervised pilot.")
    st.dataframe(inputs, hide_index=True)
