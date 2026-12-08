# SVM and Random Forest Classifier Comparison
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# 1. Load dataset
df = pd.read_csv("3.csv")

# 2. Input and output
X = df.drop("Result", axis=1)
y = df["Result"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# 4. Create models
models = {
    "SVM": make_pipeline(StandardScaler(), SVC(kernel="linear")),
    "Random Forest": RandomForestClassifier(n_estimators=10, random_state=42)
}

scores = {}

# 5. Train and predict
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    a = accuracy_score(y_test, pred)
    p = precision_score(y_test, pred, zero_division=0)
    r = recall_score(y_test, pred, zero_division=0)
    f = f1_score(y_test, pred, zero_division=0)

    print("\nModel:", name)
    print("Accuracy:", a)
    print("Precision:", p)
    print("Recall:", r)
    print("F1 Score:", f)
    print("Confusion Matrix:\n", confusion_matrix(y_test, pred))

    scores[name] = [a, p, r, f]

# 6. Graph
pd.DataFrame(scores, index=["Accuracy", "Precision", "Recall", "F1"]).plot(kind="bar")

plt.title("SVM vs Random Forest")
plt.ylabel("Score")
plt.show()