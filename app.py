import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ----------------------------
# Page Configuration
# ----------------------------
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="wide"
)

# ----------------------------
# Custom CSS
# ----------------------------
st.markdown("""
<style>
.main {
    background-color: #0E1117;
}
.title {
    text-align:center;
    font-size:42px;
    font-weight:bold;
    color:#00BFFF;
}
.subtitle {
    text-align:center;
    color:white;
    font-size:18px;
}
.pred-box {
    padding:20px;
    border-radius:15px;
    text-align:center;
    font-size:24px;
    font-weight:bold;
}
</style>
""", unsafe_allow_html=True)

# ----------------------------
# Load Model
# ----------------------------
@st.cache_resource
def load_model():
    return joblib.load("Titanic_model")

model = load_model()

# ----------------------------
# Header
# ----------------------------
st.markdown('<p class="title">🚢 Titanic Survival Prediction</p>',
            unsafe_allow_html=True)

st.markdown(
    '<p class="subtitle">Predict whether a passenger would survive the Titanic disaster.</p>',
    unsafe_allow_html=True
)

st.divider()

# ----------------------------
# Input Section
# ----------------------------
col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3])

    sex = st.selectbox("Gender", ["Male", "Female"])

    age = st.slider("Age", 1, 80, 25)

    fare = st.number_input("Fare", 0.0, 600.0, 50.0)

with col2:
    sibsp = st.number_input("Siblings / Spouses Aboard", 0, 10, 0)

    parch = st.number_input("Parents / Children Aboard", 0, 10, 0)

    embark = st.selectbox(
        "Embark Town",
        ["Cherbourg", "Queenstown", "Southampton"]
    )

    alone = st.selectbox("Traveling Alone?", ["Yes", "No"])

# ----------------------------
# Feature Engineering
# ----------------------------
sex_male = 1 if sex == "Male" else 0

embark_town_Queenstown = 1 if embark == "Queenstown" else 0
embark_town_Southampton = 1 if embark == "Southampton" else 0

alone_true = 1 if alone == "Yes" else 0

# ----------------------------
# Prediction
# ----------------------------
if st.button("🔍 Predict Survival", use_container_width=True):

    input_data = pd.DataFrame({
        "pclass": [pclass],
        "age": [age],
        "sibsp": [sibsp],
        "parch": [parch],
        "fare": [fare],
        "sex_male": [sex_male],
        "embark_town_Queenstown": [embark_town_Queenstown],
        "embark_town_Southampton": [embark_town_Southampton],
        "alone_True": [alone_true]
    })

    prediction = model.predict(input_data)[0]

    try:
        probability = model.predict_proba(input_data)[0][1]
    except:
        probability = None

    st.divider()

    if prediction == 1:
        st.success("🎉 Passenger Would Survive")
    else:
        st.error("💔 Passenger Would Not Survive")

    if probability is not None:
        st.progress(float(probability))
        st.write(f"**Survival Probability:** {probability:.2%}")

# ----------------------------
# Footer
# ----------------------------
st.divider()
st.caption("Built with Streamlit • Titanic Logistic Regression Model")