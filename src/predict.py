
import joblib
import pandas as pd

# Load saved model
model = joblib.load(
    "models/titanic_logistic_regression.joblib"
)

# Example passenger
passenger = pd.DataFrame([{
    "Pclass": 3,
    "Sex": "male",
    "Age": 25,
    "SibSp": 0,
    "Parch": 0,
    "Fare": 7.25,
    "Embarked": "S",
    "Title": "Mr",
    "Deck": "Unknown",
    "FamilySize": 1,
    "IsAlone": 1
}])

# Make prediction
prediction = model.predict(passenger)[0]

probabilities = model.predict_proba(passenger)[0]

print("========== PREDICTION RESULT ==========")

if prediction == 1:
    print("Prediction: Survived")
else:
    print("Prediction: Not Survived")

print(
    f"Probability of Not Survived: {probabilities[0]:.2%}"
)

print(
    f"Probability of Survived: {probabilities[1]:.2%}"
)
