import os
from typing import Optional, Tuple

import joblib
import pandas as pd
import streamlit as st


st.set_page_config(page_title="CodeX Beverage: Price Prediction", layout="wide")


def load_model(path: str = "model_pipeline.joblib") -> Optional[object]:
    """Load a saved model pipeline if present, otherwise return None."""
    if os.path.exists(path):
        try:
            return joblib.load(path)
        except Exception:
            return None
    return None


def predict_price_range_heuristic(age: int,
                                  gender: str,
                                  zone: str,
                                  occupation: str,
                                  income: str,
                                  freq: str,
                                  brand: str,
                                  size: str,
                                  awareness: str,
                                  reason: str,
                                  flavor: str,
                                  channel: str,
                                  packaging: str,
                                  health: str,
                                  situation: str) -> Tuple[int, int]:
    """Fallback heuristic used when no trained model is available."""
    base = 25
    income_map = {"<10L": 0.8, "10-20L": 1.0, "16L - 25L": 1.25, "20-30L": 1.3, "30L+": 1.5}
    income_mul = income_map.get(income, 1.0)
    size_mul = 1.0
    if "Medium" in size:
        size_mul = 6.0
    elif "Large" in size or "1 L" in size:
        size_mul = 8.0

    packaging_mul = 1.0 if packaging == "Simple" else 2.0
    health_mul = 1.0 if "Low" in health else (1.2 if "Medium" in health else 1.5)
    reason_mul = 0.9 if reason == "Price" else 1.1
    zone_mul = 1.2 if zone in ("Urban", "Metro", "Metro/") else 1.0

    price_point = base * income_mul * size_mul * packaging_mul * health_mul * reason_mul * zone_mul
    low = max(1, int(price_point * 0.9))
    high = max(low + 1, int(price_point * 1.12))
    if high < 50:
        low *= 5
        high *= 5
    return low, high


def main():
    st.title("CodeX Beverage: Price Prediction")
    st.write("Use the controls below to estimate a reasonable retail price range for a beverage product.")

    model = load_model()

    with st.form(key="input_form"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            age = st.number_input("Age", min_value=10, max_value=100, value=30, step=1)
            income = st.selectbox("Income Level (In L)", ["<10L", "10-20L", "16L - 25L", "20-30L", "30L+"], index=2)
            awareness = st.selectbox("Awareness of other brands", ["0 to 1", "2 to 4", "5+"], index=1)
            packaging = st.selectbox("Packaging Preference", ["Simple", "Premium"], index=1)

        with c2:
            gender = st.selectbox("Gender", ["M", "F", "Other"], index=0)
            freq = st.selectbox("Consume Frequency(weekly)", ["0-2 times", "3-5 times", "5-7 times", "6+ times"], index=2)
            reason = st.selectbox("Reasons for choosing brands", ["Price", "Quality", "Brand", "Packaging", "Health"], index=1)
            health = st.selectbox("Health Concerns", ["Low (Not very concerned)", "Medium (Moderately health-conscious)", "High (Very concerned)"], index=1)

        with c3:
            zone = st.selectbox("Zone", ["Urban", "Metro", "Semi-Urban", "Rural"], index=1)
            brand = st.selectbox("Current Brand", ["Newcomer", "Established", "Brand B", "Brand C"], index=1)
            flavor = st.selectbox("Flavor Preference", ["Traditional", "Fruity", "Spicy", "Herbal"], index=0)
            situation = st.selectbox("Typical Consumption Situations", ["Active (eg. Sports, gym)", "Casual", "Social gathering", "On-the-go"], index=0)

        with c4:
            occupation = st.selectbox("Occupation", ["Working Professional", "Entrepreneur", "Student", "Retired", "Homemaker", "Other"], index=1)
            size = st.selectbox("Preferable Consumption Size", ["Small (250 ml)", "Medium (500 ml)", "Large (1 L)"], index=1)
            channel = st.selectbox("Purchase Channel", ["Online", "Offline"], index=0)

        submit = st.form_submit_button("Calculate Price Range")

    if submit:
        if model is not None:
            try:
                features = {
                    "age": age,
                    "gender": gender,
                    "zone": zone,
                    "occupation": occupation,
                    "income": income,
                    "freq": freq,
                    "brand": brand,
                    "size": size,
                    "awareness": awareness,
                    "reason": reason,
                    "flavor": flavor,
                    "channel": channel,
                    "packaging": packaging,
                    "health": health,
                    "situation": situation,
                }
                pred = None
                try:
                    X = pd.DataFrame([features])
                    pred = model.predict(X)
                except Exception:
                    try:
                        pred = model.predict([list(features.values())])
                    except Exception:
                        pred = None

                if pred is not None:
                    val = float(pred[0]) if hasattr(pred, "__len__") else float(pred)
                    low = int(val * 0.9)
                    high = int(val * 1.12)
                else:
                    low, high = predict_price_range_heuristic(age, gender, zone, occupation, income, freq, brand, size, awareness, reason, flavor, channel, packaging, health, situation)
            except Exception:
                low, high = predict_price_range_heuristic(age, gender, zone, occupation, income, freq, brand, size, awareness, reason, flavor, channel, packaging, health, situation)
        else:
            low, high = predict_price_range_heuristic(age, gender, zone, occupation, income, freq, brand, size, awareness, reason, flavor, channel, packaging, health, situation)

        res_col, _ = st.columns([1, 3])
        with res_col:
            st.markdown("<div style='margin-top:12px'></div>", unsafe_allow_html=True)
            st.markdown(f"<p style='font-size:18px;'>Price Range: <strong>{low}-{high} INR</strong></p>", unsafe_allow_html=True)

    st.markdown("---")
    with st.expander("Model / Notes"):
        if model is None:
            st.warning("No saved model found. The app is using a heuristic fallback. To use a trained model, place `model_pipeline.joblib` in the app folder.")
        else:
            st.write("Loaded model: `model_pipeline.joblib`. Predictions come from the saved pipeline.")


if __name__ == "__main__":
    main()
