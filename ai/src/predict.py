import joblib
import numpy as np

model = joblib.load("student_performance_model.pkl")

study_hours = float(input("Enter study hours: "))
attendance = float(input("Enter attendance percentage: "))
previous_marks = float(input("Enter previous marks: "))

data = np.array([[study_hours, attendance, previous_marks]])

prediction = model.predict(data)[0]

print("\n===== AI Prediction =====")
print("Predicted Final Marks:", round(prediction, 2))

if prediction >= 85:
    performance = "Excellent"
elif prediction >= 70:
    performance = "Good"
elif prediction >= 50:
    performance = "Average"
else:
    performance = "Needs Improvement"

print("Performance:", performance)