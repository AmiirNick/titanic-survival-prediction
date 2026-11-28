
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay

# Load data
df = pd.read_csv("data/processed/titanic_features.csv")

X = df.drop(columns=["Survived"])
y = df["Survived"]

# Feature groups
numeric_features = [
    "Pclass", "Age", "SibSp", "Parch",
    "Fare", "FamilySize", "IsAlone"
]

categorical_features = [
    "Sex", "Embarked", "Title", "Deck"
]

# Preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train Logistic Regression
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)

# Create output folders
os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/reports", exist_ok=True)

# 1. Confusion Matrix
fig, ax = plt.subplots(figsize=(6, 5))

ConfusionMatrixDisplay.from_estimator(
    model,
    X_test,
    y_test,
    display_labels=["Not Survived", "Survived"],
    cmap="Blues",
    ax=ax
)

ax.set_title("Logistic Regression - Confusion Matrix")
plt.tight_layout()
plt.savefig(
    "outputs/figures/confusion_matrix.png",
    dpi=300
)
plt.close()

# 2. Feature Coefficients
feature_names = model.named_steps[
    "preprocessor"
].get_feature_names_out()

coefficients = model.named_steps[
    "classifier"
].coef_[0]

coef_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

coef_df["Feature"] = (
    coef_df["Feature"]
    .str.replace("num__", "", regex=False)
    .str.replace("cat__", "", regex=False)
)

coef_df["Direction"] = coef_df["Coefficient"].apply(
    lambda x: "Positive" if x > 0 else "Negative"
)

coef_df = coef_df.sort_values(
    "Coefficient",
    key=abs,
    ascending=False
)

# Save coefficients
coef_df.to_csv(
    "outputs/reports/feature_coefficients.csv",
    index=False
)

# Plot top 15 coefficients
top_features = coef_df.head(15).sort_values("Coefficient")

colors = [
    "seagreen" if value > 0 else "indianred"
    for value in top_features["Coefficient"]
]

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Coefficient"],
    color=colors
)

plt.axvline(0, color="black", linewidth=0.8)
plt.title("Top 15 Feature Coefficients - Logistic Regression")
plt.xlabel("Coefficient")
plt.tight_layout()

plt.savefig(
    "outputs/figures/feature_coefficients.png",
    dpi=300
)
plt.close()

print("Model analysis completed successfully!")

print("\nTop 15 features:")
print(
    coef_df[["Feature", "Coefficient", "Direction"]]
    .head(15)
    .to_string(index=False)
)

print("\nGenerated files:")
print("- outputs/figures/confusion_matrix.png")
print("- outputs/figures/feature_coefficients.png")
print("- outputs/reports/feature_coefficients.csv")
