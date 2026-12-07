
import pandas as pd

df = pd.read_csv("set1_used_car_price.csv")

print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

print("\n========== FIRST 5 RECORDS ==========")
print(df.head())

print("\n========== DATA TYPES ==========")
print(df.dtypes)

print("\n========== SUMMARY STATISTICS ==========")
print(df.describe(include="all"))

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATES ==========")
print(df.duplicated().sum())

print("\n========== TARGET DISTRIBUTION ==========")
print(df["price_band"].value_counts())


import matplotlib.pyplot as plt
import seaborn as sns

# Graph 1: Price Band Distribution
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("reports", exist_ok=True)


# Graph 1: Price Band Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="price_band", order=["budget", "mid_range", "premium"])
plt.title("Used Car Price Band Distribution")
plt.xlabel("Price Category")
plt.ylabel("Number of Cars")
plt.savefig("reports/price_distribution.png")
plt.close()

# Graph 2: Vehicle Age vs Price Band
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="price_band", y="vehicle_age_years",
            order=["budget", "mid_range", "premium"])
plt.title("Vehicle Age vs Price Band")
plt.xlabel("Price Category")
plt.ylabel("Vehicle Age (Years)")
plt.savefig("reports/vehicle_age_vs_price.png")
plt.close()

print("EDA graphs saved successfully!")