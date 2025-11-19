import streamlit as st
import pandas as pd
import pickle

st.title("❤️ Heart Disease Prediction App")
st.write("Enter patient details to predict the risk of Heart Disease")

# ----------------------------
# Load Model ONLY
# ----------------------------
model = pickle.load(open("clsf.pkl", "rb"))   # only model

# -------------------------------------
# Feature Input Function
# -------------------------------------
def user_inputs():

    male = st.sidebar.selectbox("Gender", ["Male", "Female"])
    male = 1 if male == "Male" else 0

    age = st.sidebar.number_input("Age", 20, 100, 40)

    currentSmoker = st.sidebar.selectbox("Current Smoker", [0, 1])
    cigsPerDay = st.sidebar.number_input("Cigarettes Per Day", 0, 60, 0)

    BPMeds = st.sidebar.selectbox("On BP Medication", [0, 1])
    prevalentStroke = st.sidebar.selectbox("Prevalent Stroke", [0, 1])
    prevalentHyp = st.sidebar.selectbox("Prevalent Hypertension", [0, 1])
    diabetes = st.sidebar.selectbox("Diabetes", [0, 1])

    totChol = st.sidebar.number_input("Total Cholesterol", 100, 400, 200)
    sysBP = st.sidebar.number_input("Systolic BP", 80, 250, 120)
    diaBP = st.sidebar.number_input("Diastolic BP", 50, 150, 80)

    BMI = st.sidebar.number_input("BMI", 10.0, 60.0, 25.0)
    heartRate = st.sidebar.number_input("Heart Rate", 40, 180, 75)
    glucose = st.sidebar.number_input("Glucose Level", 40, 300, 100)

    data = {
        'male': male,
        'age': age,
        'currentSmoker': currentSmoker,
        'cigsPerDay': cigsPerDay,
        'BPMeds': BPMeds,
        'prevalentStroke': prevalentStroke,
        'prevalentHyp': prevalentHyp,
        'diabetes': diabetes,
        'totChol': totChol,
        'sysBP': sysBP,
        'diaBP': diaBP,
        'BMI': BMI,
        'heartRate': heartRate,
        'glucose': glucose
    }

    df = pd.DataFrame(data, index=[0])
    return df

input_data = user_inputs()

st.subheader("🔍 Input Summary")
st.write(input_data)

# Predict
if st.button("🔮 Predict"):
    pred = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]

    st.subheader("📌 Result")

    if pred == 1:
        st.error("⚠ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")

    st.write(f"**Probability of Heart Disease:** {prob:.2f}")
