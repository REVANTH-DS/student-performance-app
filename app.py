import streamlit as st
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# -----------------------------
# Dataset & Model
# -----------------------------
np.random.seed(42)
n = 200

data = pd.DataFrame({
    "StudyHours": np.random.uniform(1, 10, n),
    "Attendance": np.random.uniform(50, 100, n),
    "PrevScore": np.random.uniform(40, 95, n)
})

data["FinalScore"] = (
    data["StudyHours"] * 5 +
    data["Attendance"] * 0.2 +
    data["PrevScore"] * 0.5
)

X = data.drop("FinalScore", axis=1)
y = data["FinalScore"]

model = RandomForestRegressor()
model.fit(X, y)

# -----------------------------
# Web App UI
# -----------------------------
st.title("🎓 Student Performance Predictor")

st.write("Enter student details to predict final score")

study = st.slider("Study Hours", 1.0, 10.0, 5.0)
attendance = st.slider("Attendance %", 50.0, 100.0, 75.0)
prev = st.slider("Previous Score", 40.0, 95.0, 60.0)

if st.button("Predict Score"):
    prediction = model.predict([[study, attendance, prev]])[0]

    if prediction >= 85:
        category = "Excellent"
    elif prediction >= 70:
        category = "Good"
    elif prediction >= 50:
        category = "Average"
    else:
        category = "At Risk"

    st.success(f"Predicted Score: {round(prediction, 2)}")
    st.info(f"Performance Category: {category}")
