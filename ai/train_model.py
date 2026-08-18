import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib

data = pd.read_csv("data/student_data.csv")

X = data[["Study_Hours", "Attendance", "Previous_Marks"]]
y = data["Final_Marks"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("Model Training Completed")
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

joblib.dump(model, "student_performance_model.pkl")

print("Model saved successfully.")