import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load Dataset
df = pd.read_csv("winequality-red.csv", sep=";")

print("\nWINE QUALITY CLASSIFICATION")
print("=" * 40)
print("Dataset loaded:", df.shape)
print("Total records:", len(df))

# 2. Create Categories
df["wine_category"] = np.where(df["quality"] >= 6, 1, 0)

print("\nWine Category Distribution")
print("Good Wine:", (df["wine_category"] == 1).sum())
print("Bad Wine:", (df["wine_category"] == 0).sum())

# 3. Separate Features and Target
X = df.drop(columns=["quality", "wine_category"])
y = df["wine_category"]

# 4. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 5. Build and Train Model
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)

# 6. Predict
y_pred = model.predict(X_test)

# 7. Evaluate Model
print("\nMODEL EVALUATION")
print("=" * 40)
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=["Bad Wine", "Good Wine"],
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nProject completed successfully!")


# 8. VISUALIZATION

import matplotlib.pyplot as plt
import seaborn as sns

# Graph 1: Wine Category Distribution
plt.figure(figsize=(7, 5))

category_counts = df["wine_category"].value_counts().sort_index()

plt.bar(
    ["Bad Wine", "Good Wine"],
    category_counts.values
)

plt.title("Wine Quality Category Distribution")
plt.xlabel("Wine Category")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.show()

# Graph 2: Model Confusion Matrix
plt.figure(figsize=(7, 5))

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Bad Wine", "Good Wine"],
    yticklabels=["Bad Wine", "Good Wine"]
)

plt.title("Wine Quality Prediction - Confusion Matrix")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")
plt.tight_layout()
plt.show()

