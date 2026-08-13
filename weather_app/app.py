import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# PAGE CONFIGURATION

st.set_page_config(
    page_title="Weather Rain Prediction",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CUSTOM CSS

st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.main-title {
    font-size: 42px;
    font-weight: 700;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #666666;
    margin-bottom: 30px;
}

.section-title {
    font-size: 25px;
    font-weight: 600;
    margin-top: 20px;
    margin-bottom: 15px;
}

.result-box {
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    margin-top: 20px;
}

.rain-result {
    background-color: #ffe5e5;
    border: 2px solid #ff6b6b;
}

.no-rain-result {
    background-color: #e5f7e9;
    border: 2px solid #4caf50;
}

.result-title {
    font-size: 30px;
    font-weight: 700;
}

.probability {
    font-size: 40px;
    font-weight: 700;
}

.info-box {
    padding: 15px;
    border-radius: 10px;
    background-color: #eef4ff;
    border-left: 5px solid #4c78ff;
    margin-top: 15px;
}

</style>
""", unsafe_allow_html=True)

# LOAD TRAINED MODEL

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(
    os.path.join(BASE_DIR, "final_xgboost_model.pkl")
)

feature_columns = joblib.load(
    os.path.join(BASE_DIR, "feature_columns.pkl")
)

threshold = joblib.load(
    os.path.join(BASE_DIR, "prediction_threshold.pkl")
)

# ============================================================
# HEADER
# ============================================================

st.markdown(
    "<h1 style='text-align:center;'>🌦️ Weather Rain Prediction System</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center; font-size:19px;'>"
    "Machine Learning based prediction of rainfall for tomorrow"
    "</p>",
    unsafe_allow_html=True
)

st.markdown("---")

# Model status
status_col1, status_col2, status_col3 = st.columns(3)

with status_col1:
    st.success("✅ Model Loaded")

with status_col2:
    st.info("🤖 XGBoost Classifier")

with status_col3:
    st.warning(f"🎯 Threshold: {threshold:.2f}")

# SIDEBAR

with st.sidebar:

    st.header("📊 About the Model")

    st.write(
        """
        This application uses a trained **XGBoost classification model**
        to predict whether it will rain tomorrow.
        """
    )

    st.markdown("---")

    st.write("**Prediction Threshold**")

    st.info(f"{threshold:.2f}")

    st.markdown("---")

    st.write(
        """
        **Prediction Classes**

        🌧️ Rain Tomorrow

        ☀️ No Rain Tomorrow
        """
    )


# WEATHER INPUT FORM

st.subheader("🌤️ Weather Information")

st.caption(
    "Enter the weather conditions below. "
    "The trained XGBoost model will use these values to predict rainfall tomorrow."
)

col1, col2 = st.columns(2)


# COLUMN 1

with col1:

    # Location
    location_options = sorted([
        c.replace("Location_", "")
        for c in feature_columns
        if c.startswith("Location_")
    ])

    location = st.selectbox(
        "📍 Location",
        location_options
    )

    min_temp = st.number_input(
        "🌡️ Minimum Temperature (°C)",
        value=15.0
    )

    max_temp = st.number_input(
        "🌡️ Maximum Temperature (°C)",
        value=25.0
    )

    rainfall = st.number_input(
        "🌧️ Rainfall (mm)",
        value=2.0,
        min_value=0.0
    )

    evaporation = st.number_input(
        "💧 Evaporation",
        value=5.0,
        min_value=0.0
    )

    sunshine = st.number_input(
        "☀️ Sunshine (hours)",
        value=7.0,
        min_value=0.0
    )

    wind_gust_speed = st.number_input(
        "💨 Wind Gust Speed (km/h)",
        value=40.0,
        min_value=0.0
    )

    wind_speed_9am = st.number_input(
        "💨 Wind Speed at 9am (km/h)",
        value=15.0,
        min_value=0.0
    )

    wind_speed_3pm = st.number_input(
        "💨 Wind Speed at 3pm (km/h)",
        value=20.0,
        min_value=0.0
    )

    humidity_9am = st.number_input(
        "💧 Humidity at 9am (%)",
        value=70.0,
        min_value=0.0,
        max_value=100.0
    )

    humidity_3pm = st.number_input(
        "💧 Humidity at 3pm (%)",
        value=60.0,
        min_value=0.0,
        max_value=100.0
    )


# COLUMN 2

with col2:

    pressure_9am = st.number_input(
        "📈 Pressure at 9am",
        value=1015.0
    )

    pressure_3pm = st.number_input(
        "📈 Pressure at 3pm",
        value=1010.0
    )

    cloud_9am = st.number_input(
        "☁️ Cloud at 9am",
        value=5.0,
        min_value=0.0,
        max_value=9.0
    )

    cloud_3pm = st.number_input(
        "☁️ Cloud at 3pm",
        value=6.0,
        min_value=0.0,
        max_value=9.0
    )

    temp_9am = st.number_input(
        "🌡️ Temperature at 9am (°C)",
        value=18.0
    )

    temp_3pm = st.number_input(
        "🌡️ Temperature at 3pm (°C)",
        value=24.0
    )

    # Wind direction categories
    wind_gust_options = sorted([
        c.replace("WindGustDir_", "")
        for c in feature_columns
        if c.startswith("WindGustDir_")
    ])

    wind_9am_options = sorted([
        c.replace("WindDir9am_", "")
        for c in feature_columns
        if c.startswith("WindDir9am_")
    ])

    wind_3pm_options = sorted([
        c.replace("WindDir3pm_", "")
        for c in feature_columns
        if c.startswith("WindDir3pm_")
    ])

    wind_gust_dir = st.selectbox(
        "🧭 Wind Gust Direction",
        wind_gust_options
    )

    wind_dir_9am = st.selectbox(
        "🧭 Wind Direction at 9am",
        wind_9am_options
    )

    wind_dir_3pm = st.selectbox(
        "🧭 Wind Direction at 3pm",
        wind_3pm_options
    )

# ============================================================
# INPUT SUMMARY
# ============================================================

st.markdown("---")

st.subheader("📋 Input Summary")

summary1, summary2, summary3, summary4 = st.columns(4)

with summary1:
    st.metric(
        "🌡️ Max Temperature",
        f"{max_temp:.1f} °C"
    )

with summary2:
    st.metric(
        "💧 Humidity 3pm",
        f"{humidity_3pm:.1f}%"
    )

with summary3:
    st.metric(
        "🌧️ Rainfall",
        f"{rainfall:.1f} mm"
    )

with summary4:
    st.metric(
        "☀️ Sunshine",
        f"{sunshine:.1f} hrs"
    )
# PREDICTION BUTTON

st.markdown("---")

if st.button(
    "🌧️ Predict Rain Tomorrow",
    type="primary",
    use_container_width=True
):

   
    # CREATE INPUT DICTIONARY

    input_data = {
        "Location": location,
        "MinTemp": min_temp,
        "MaxTemp": max_temp,
        "Rainfall": rainfall,
        "Evaporation": evaporation,
        "Sunshine": sunshine,
        "WindGustDir": wind_gust_dir,
        "WindGustSpeed": wind_gust_speed,
        "WindDir9am": wind_dir_9am,
        "WindDir3pm": wind_dir_3pm,
        "WindSpeed9am": wind_speed_9am,
        "WindSpeed3pm": wind_speed_3pm,
        "Humidity9am": humidity_9am,
        "Humidity3pm": humidity_3pm,
        "Pressure9am": pressure_9am,
        "Pressure3pm": pressure_3pm,
        "Cloud9am": cloud_9am,
        "Cloud3pm": cloud_3pm,
        "Temp9am": temp_9am,
        "Temp3pm": temp_3pm
    }

    # CONVERT TO DATAFRAME

    input_df = pd.DataFrame([input_data])

    # ONE-HOT ENCODING

    input_df = pd.get_dummies(
        input_df,
        columns=[
            "Location",
            "WindGustDir",
            "WindDir9am",
            "WindDir3pm"
        ]
    )

    # ARRANGE FEATURES EXACTLY AS TRAINING

    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # PREDICT PROBABILITY

    probability = model.predict_proba(input_df)[0, 1]

    # APPLY THRESHOLD

    prediction = int(probability >= threshold)

    # DISPLAY RESULT

    st.markdown("---")

    st.subheader("🔮 Prediction Result")

    if prediction == 1:

        st.error("🌧️ Rain is likely tomorrow")

    else:

        st.success("☀️ Rain is unlikely tomorrow")

    # PROBABILITY

    st.metric(
        "🌧️ Rain Probability",
        f"{probability * 100:.2f}%"
    )

    # PREDICTION DETAILS

    st.info(
        f"""
📊 **Prediction Details**

**Rain Probability:** {probability * 100:.2f}%

**Decision Threshold:** {threshold:.2f}

**Model:** XGBoost Classifier
"""
    )