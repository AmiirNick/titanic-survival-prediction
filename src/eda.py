
import pandas as pd
import matplotlib.pyplot as plt
import os

# Load processed dataset
df = pd.read_csv("data/processed/titanic_features.csv")

# Create output directory
os.makedirs("outputs/figures", exist_ok=True)


# 1. Survival rate by gender
print("\n========== SURVIVAL RATE BY SEX ==========")

sex_survival = df.groupby("Sex")["Survived"].mean() * 100
print(sex_survival.round(2))

sex_survival.plot(kind="bar", title="Survival Rate by Sex")
plt.ylabel("Survival Rate (%)")
plt.xlabel("Sex")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("outputs/figures/survival_by_sex.png")
plt.close()


# 2. Survival rate by passenger class
print("\n========== SURVIVAL RATE BY CLASS ==========")

class_survival = df.groupby("Pclass")["Survived"].mean() * 100
print(class_survival.round(2))

class_survival.plot(kind="bar", title="Survival Rate by Passenger Class")
plt.ylabel("Survival Rate (%)")
plt.xlabel("Passenger Class")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("outputs/figures/survival_by_class.png")
plt.close()


# 3. Age distribution by survival
print("\n========== AGE DISTRIBUTION ==========")

print(df.groupby("Survived")["Age"].median())

plt.figure(figsize=(8, 5))

plt.hist(
    df[df["Survived"] == 0]["Age"].dropna(),
    bins=20,
    alpha=0.6,
    label="Not Survived"
)

plt.hist(
    df[df["Survived"] == 1]["Age"].dropna(),
    bins=20,
    alpha=0.6,
    label="Survived"
)

plt.title("Age Distribution by Survival")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/figures/age_distribution.png")
plt.close()


# 4. Survival rate by family size
print("\n========== SURVIVAL RATE BY FAMILY SIZE ==========")

family_survival = df.groupby("FamilySize")["Survived"].mean() * 100
print(family_survival.round(2))

family_survival.plot(kind="bar", title="Survival Rate by Family Size")
plt.ylabel("Survival Rate (%)")
plt.xlabel("Family Size")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("outputs/figures/survival_by_family_size.png")
plt.close()


# 5. Survival rate by passenger title
print("\n========== SURVIVAL RATE BY TITLE ==========")

title_survival = df.groupby("Title")["Survived"].mean() * 100
print(title_survival.round(2))


print("\nEDA completed successfully!")
print("Charts saved in outputs/figures/")
