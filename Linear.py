import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Step 1: Load Dataset
df = pd.read_csv("linear.csv").dropna(subset=["target"])

# Step 2: Separate Features and Target
X = pd.get_dummies(df.drop("target", axis=1), drop_first=True)
X = X.fillna(X.median(numeric_only=True))
y = df["target"]

# Step 3: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Train Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 5: Generate Predictions
y_pred = model.predict(X_test)

# Step 6: Evaluate Model Performance
print("Intercept (b0):", model.intercept_)
print("Slopes / Coefficients (b1, b2, ...):", model.coef_)
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Step 7: Plot Actual vs. Predicted Graph
plt.scatter(y_test, y_pred, color="blue", edgecolor="k", label="Test Samples")
plt.xlabel("Actual Target Values")
plt.ylabel("Predicted Target Values")
plt.title("Linear Regression: Actual vs. Predicted")
plt.legend()
plt.tight_layout()
plt.show()