import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 1: Load Dataset
df = pd.read_csv("dataset.csv").dropna(subset=["target"])

# Step 2: Separate Features and Target
X = pd.get_dummies(df.drop("target", axis=1), drop_first=True)
X = X.fillna(X.median(numeric_only=True))
y = df["target"]

# Step 3: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Step 4: Standardize Features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 5: Train Logistic Regression Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Step 6: Predict Class Labels and Probabilities
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)

# Step 7: Evaluate Model Performance
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Step 8: Predict for a New Sample
sample = pd.DataFrame([[65, 70]], columns=X.columns)
sample = scaler.transform(sample)

print("New Sample Predicted Class:", model.predict(sample)[0])
print("New Sample Class Probabilities:", model.predict_proba(sample)[0])

# Step 9: Plot Confusion Matrix Heatmap
sns.heatmap(confusion_matrix(y_test, y_pred),
            annot=True, fmt="d", cmap="Blues",
            xticklabels=model.classes_,
            yticklabels=model.classes_)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Logistic Regression: Confusion Matrix")
plt.tight_layout()
plt.show()