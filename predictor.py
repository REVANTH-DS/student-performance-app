import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

np.random.seed(42)
n = 300

data = pd.DataFrame({
    "StudyHours": np.random.uniform(1, 10, n),
    "Attendance": np.random.uniform(50, 100, n),
    "SleepHours": np.random.uniform(4, 9, n),
    "PrevScore": np.random.uniform(40, 95, n),
    "AssignRate": np.random.uniform(50, 100, n)
})

data["FinalScore"] = (
    data["StudyHours"] * 5 +
    data["Attendance"] * 0.2 +
    data["SleepHours"] * 2 +
    data["PrevScore"] * 0.5 +
    data["AssignRate"] * 0.1 +
    np.random.normal(0, 5, n)
)

data["FinalScore"] = data["FinalScore"].clip(0, 100)

X = data.drop("FinalScore", axis=1)
y = data["FinalScore"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
score = r2_score(y_test, predictions)

print(f"📊 Model R² Score: {round(score, 3)}")

print("\n🎯 Enter Student Details")

study = float(input("Study Hours per day: "))
attendance = float(input("Attendance Percentage: "))
sleep = float(input("Sleep Hours: "))
prev = float(input("Previous Exam Score: "))
assign = float(input("Assignment Completion Rate: "))

student = [[study, attendance, sleep, prev, assign]]
predicted_score = model.predict(student)[0]

if predicted_score >= 85:
    category = "Excellent"
elif predicted_score >= 70:
    category = "Good"
elif predicted_score >= 50:
    category = "Average"
else:
    category = "At Risk"

print("\n✅ Prediction Result")
print("Predicted Final Score:", round(predicted_score, 2))
print("Performance Category:", category)

plt.figure()
plt.scatter(data["StudyHours"], data["FinalScore"])
plt.xlabel("Study Hours")
plt.ylabel("Final Score")
plt.title("Study Hours vs Final Score")
plt.show()
