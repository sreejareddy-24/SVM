import streamlit as st
import joblib
import numpy as np

model = joblib.load("svm_heart_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Heart Disease Prediction Using SVM")

age = st.number_input("Age",20,100)
sex = st.selectbox("Sex",[0,1])

cp = st.slider("Chest Pain Type",0,3)
trestbps = st.number_input("Resting BP",80,200)
chol = st.number_input("Cholesterol",100,600)

fbs = st.selectbox("Fasting Blood Sugar",[0,1])

restecg = st.slider("ECG",0,2)

thalach = st.number_input("Max Heart Rate",60,220)

exang = st.selectbox("Exercise Angina",[0,1])

oldpeak = st.number_input(
    "Old Peak",
    0.0,
    6.0
)

slope = st.slider("Slope",0,2)

ca = st.slider("Major Vessels",0,4)

thal = st.slider("Thal",0,3)

if st.button("Predict"):

    data = np.array([[
        age,sex,cp,trestbps,
        chol,fbs,restecg,
        thalach,exang,
        oldpeak,slope,
        ca,thal
    ]])

    scaled = scaler.transform(data)

    pred = model.predict(scaled)

    if pred[0]==1:
        st.error("Heart Disease Detected")
    else:
        st.success("No Heart Disease")