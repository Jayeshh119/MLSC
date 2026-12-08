import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA

# Step 1: Load & Clean Data (PCA is Unsupervised)
df = pd.read_csv("dataset.csv").dropna(subset=["target"])

X = pd.get_dummies(df.drop("target", axis=1), drop_first=True)
X = X.fillna(X.median(numeric_only=True))
y = LabelEncoder().fit_transform(df["target"])

# Step 2: Standardize Features
X_scaled = StandardScaler().fit_transform(X)

# Step 3: Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("Original Shape:", X_scaled.shape)
print("PCA Reduced Shape:", X_pca.shape)
print("Explained Variance Ratio:", pca.explained_variance_ratio_)
print("Total Variance Retained:", round(sum(pca.explained_variance_ratio_) * 100, 2), "%")

# Step 4: Plot PC1 vs PC2
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap="viridis", edgecolor="k")
plt.xlabel("Principal Component 1 (PC1)")
plt.ylabel("Principal Component 2 (PC2)")
plt.title("PCA: 2D Projection")
plt.colorbar(label="Class")
plt.tight_layout()
plt.show()