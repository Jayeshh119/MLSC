#LDA 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# Step 1: Load and clean data
df = pd.read_csv("dataset.csv").dropna(subset=["target"])

X = pd.get_dummies(df.drop("target", axis=1), drop_first=True)
X = X.fillna(X.median(numeric_only=True))

encoder = LabelEncoder()
y = encoder.fit_transform(df["target"])

# Step 2: Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 3: Apply supervised LDA
lda = LinearDiscriminantAnalysis(n_components=1)
X_lda = lda.fit_transform(X_scaled, y)

print("Original Shape:", X_scaled.shape)
print("LDA Reduced Shape:", X_lda.shape)
print("Explained Variance Ratio:", lda.explained_variance_ratio_)

# Step 4: Predict new students
test_students = [[65, 70], [35, 40]]

test_df = pd.DataFrame(test_students, columns=X.columns)
test_scaled = scaler.transform(test_df)

print("\n--- LDA Predictions ---")

for student in test_scaled:
    prediction = lda.predict([student])

    if prediction[0] == 1:
        print("Pass")
    else:
        print("Fail")

# Step 5: Plot class separation along LD1
plt.scatter(X_lda[:, 0], np.zeros_like(X_lda[:, 0]),
            c=y, cmap="viridis", edgecolor="k")

plt.xlabel("Linear Discriminant 1 (LD1)")
plt.yticks([])
plt.title("LDA: Supervised Class Separation")
plt.colorbar(label="Class")
plt.tight_layout()
plt.show()