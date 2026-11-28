
import pandas as pd

# Load dataset
df = pd.read_csv("data/raw/titanic.csv")

# 1. Dataset dimensions
print("\n========== DATASET SHAPE ==========")
print(df.shape)

# 2. First five rows
print("\n========== FIRST 5 ROWS ==========")
print(df.head())

# 3. Dataset information
print("\n========== DATASET INFO ==========")
df.info()

# 4. Statistical summary
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

# 5. Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 6. Duplicate rows
print("\n========== DUPLICATE ROWS ==========")
print(df.duplicated().sum())

# 7. Target distribution
print("\n========== SURVIVAL DISTRIBUTION ==========")
print(df["Survived"].value_counts())

# 8. Categorical feature distributions

print("\n========== CATEGORICAL DISTRIBUTIONS ==========")

print("\nSex:")
print(df["Sex"].value_counts())

print("\nPassenger Class:")
print(df["Pclass"].value_counts().sort_index())

print("\nEmbarked:")
print(df["Embarked"].value_counts())


# 9. Age analysis

print("\n========== AGE ANALYSIS ==========")

print("Mean Age:", df["Age"].mean())
print("Median Age:", df["Age"].median())
print("Minimum Age:", df["Age"].min())
print("Maximum Age:", df["Age"].max())


# 10. Missing value percentages

print("\n========== MISSING VALUE PERCENTAGES ==========")

missing_percentage = (df.isnull().sum() / len(df)) * 100

print(missing_percentage.round(2))


# 11. Zero fare records

print("\n========== ZERO FARE RECORDS ==========")

print((df["Fare"] == 0).sum())


# 12. Missing Embarked records

print("\n========== MISSING EMBARKED RECORDS ==========")

print(df[df["Embarked"].isnull()])
