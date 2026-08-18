import joblib
import numpy as np

model = joblib.load("student_performance_model.pkl")


def test_high_performance():
    data = np.array([[9, 95, 90]])
    prediction = model.predict(data)[0]

    assert prediction > 80


def test_average_performance():
    data = np.array([[5, 75, 65]])
    prediction = model.predict(data)[0]

    assert 55 < prediction < 80


def test_prediction_is_valid():
    data = np.array([[6, 80, 70]])
    prediction = model.predict(data)[0]

    assert 0 <= prediction <= 100