
import pandas as pd

# Load original dataset
df = pd.read_csv("data/raw/titanic.csv")

print("Original shape:", df.shape)

# 1. Extract passenger title from Name
df["Title"] = df["Name"].str.extract(r",\s*([^.]*)\.")

# 2. Extract cabin deck
df["Deck"] = df["Cabin"].str[0].fillna("Unknown")

# 3. Create family size feature
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

# 4. Identify passengers traveling alone
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

# 5. Drop columns not needed in our baseline model
df = df.drop(
    columns=["PassengerId", "Name", "Ticket", "Cabin"]
)

# 6. Display new dataset information
print("\n========== NEW FEATURES ==========")

print(df[["Title", "Deck", "FamilySize", "IsAlone"]].head(10))

print("\n========== NEW DATASET SHAPE ==========")
print(df.shape)

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 7. Save processed dataset
import os

os.makedirs("data/processed", exist_ok=True)

df.to_csv("data/processed/titanic_features.csv", index=False)

print("\nProcessed dataset saved successfully!")
