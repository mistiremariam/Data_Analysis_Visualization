# ==========================
# Data Analysis & Visualization
# ==========================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import os

# Set plot style
sns.set(style="whitegrid")

# ==========================
# Task 1: Load Dataset
# ==========================

csv_path = "data/your_dataset.csv"

try:
    if os.path.exists(csv_path):
        print("Loading dataset from CSV...")
        df = pd.read_csv(csv_path)
    else:
        print("CSV not found, loading Iris dataset from sklearn...")
        iris = load_iris(as_frame=True)
        df = iris.frame
        df["species"] = df["target"].map(dict(enumerate(iris.target_names)))

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nDataset info:")
    print(df.info())

    print("\nMissing values per column:")
    print(df.isnull().sum())

    # Drop any missing values (if present)
    df = df.dropna()

except FileNotFoundError as e:
    print("Error: CSV file not found.", e)
    exit()
except Exception as e:
    print("An error occurred while loading dataset:", e)
    exit()

# ==========================
# Task 2: Basic Data Analysis
# ==========================

print("\nBasic statistics:")
print(df.describe())

# Example groupby: only if 'species' exists
if "species" in df.columns:
    print("\nGroup by species, compute mean of numerical columns:")
    grouped = df.groupby("species").mean()
    print(grouped)

print("\nObservations:")
print(" - Compare different categories to identify patterns.")
print(" - Iris-setosa generally has smaller measurements, Iris-virginica larger.")

# ==========================
# Task 3: Visualizations
# ==========================

# 1. Line Chart: sepal length trend (or first numerical column)
num_cols = df.select_dtypes(include="number").columns
plt.figure(figsize=(8,5))
plt.plot(df.index, df[num_cols[0]], label=num_cols[0])
plt.title(f"Line Chart - {num_cols[0]} Trend")
plt.xlabel("Index")
plt.ylabel(num_cols[0])
plt.legend()
plt.show()

# 2. Bar Chart: average of first numerical column per category
if "species" in df.columns:
    plt.figure(figsize=(8,5))
    sns.barplot(x="species", y=num_cols[0], data=df, ci=None)
    plt.title(f"Bar Chart - Avg {num_cols[0]} per Species")
    plt.xlabel("Species")
    plt.ylabel(f"Avg {num_cols[0]}")
    plt.show()

# 3. Histogram: distribution of second numerical column
if len(num_cols) > 1:
    plt.figure(figsize=(8,5))
    plt.hist(df[num_cols[1]], bins=15, color="skyblue", edgecolor="black")
    plt.title(f"Histogram - {num_cols[1]} Distribution")
    plt.xlabel(num_cols[1])
    plt.ylabel("Frequency")
    plt.show()

# 4. Scatter Plot: first vs second numerical column
if len(num_cols) > 1:
    plt.figure(figsize=(8,5))
    if "species" in df.columns:
        sns.scatterplot(x=num_cols[0], y=num_cols[1], hue="species", data=df)
        plt.legend(title="Species")
    else:
        plt.scatter(df[num_cols[0]], df[num_cols[1]], color="purple")
    plt.title(f"Scatter Plot - {num_cols[0]} vs {num_cols[1]}")
    plt.xlabel(num_cols[0])
    plt.ylabel(num_cols[1])
    plt.show()

print("\nAnalysis complete. Visualizations generated successfully.")
