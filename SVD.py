import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error

# Step 1: Load & Clean Data
df = pd.read_csv("dataset.csv").dropna(subset=["target"])

X = pd.get_dummies(df.drop("target", axis=1), drop_first=True)
X = X.fillna(X.median(numeric_only=True))
y = LabelEncoder().fit_transform(df["target"])

# Step 2: Standardize Features
X_scaled = StandardScaler().fit_transform(X)

# Step 3: Apply Truncated SVD
svd = TruncatedSVD(n_components=2, random_state=42)
X_svd = svd.fit_transform(X_scaled)

# Step 4: Reconstruct Original Data & Calculate Error
S = svd.singular_values_
VT = svd.components_
U = X_svd / S

X_reconstructed = svd.inverse_transform(X_svd)

print("Original Shape:", X_scaled.shape)
print("Reduced Shape:", X_svd.shape)
print("Reconstructed Shape:", X_reconstructed.shape)
print("Singular Values:", svd.singular_values_)
print("Reconstruction MSE:", round(mean_squared_error(X_scaled, X_reconstructed), 4))

# Step 5: Plot 2D Scatter Projection
plt.scatter(X_svd[:, 0], X_svd[:, 1], c=y, cmap="viridis", edgecolor="k")
plt.xlabel("SVD Component 1")
plt.ylabel("SVD Component 2")
plt.title("Truncated SVD: 2D Projection")
plt.colorbar(label="Class")
plt.tight_layout()
plt.show()