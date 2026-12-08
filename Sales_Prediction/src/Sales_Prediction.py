"""
Sales Prediction using Linear Regression
Run from the project root: python src/Sales_Prediction.py
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "advertising.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)
print("First five rows:\n", df.head())
print("\nDataset shape:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum())
print("\nStatistical summary:\n", df.describe())

# EDA
print("\nCorrelation matrix:\n", df.corr(numeric_only=True))
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)
plt.close()

for feature in ["TV", "Radio", "Newspaper"]:
    plt.figure(figsize=(7, 5))
    sns.scatterplot(data=df, x=feature, y="Sales")
    plt.title(f"{feature} Advertising vs Sales")
    plt.xlabel(f"{feature} Advertising Budget")
    plt.ylabel("Sales")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{feature.lower()}_vs_sales.png", dpi=150)
    plt.close()

# Model training
X = df[["TV", "Radio", "Newspaper"]]
y = df["Sales"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel coefficients:")
for name, coefficient in zip(X.columns, model.coef_):
    print(f"{name}: {coefficient:.4f}")
print(f"Intercept: {model.intercept_:.4f}")
print(f"MAE: {mae:.4f}")
print(f"MSE: {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")

# Actual vs predicted
plt.figure(figsize=(7, 5))
sns.scatterplot(x=y_test, y=y_pred)
low = min(y_test.min(), y_pred.min())
high = max(y_test.max(), y_pred.max())
plt.plot([low, high], [low, high], "r--", label="Perfect prediction")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=150)
plt.close()

# Example prediction
sample = pd.DataFrame([[150, 25, 20]], columns=X.columns)
print("\nSample prediction for TV=150, Radio=25, Newspaper=20:",
      f"{model.predict(sample)[0]:.2f}")

# Save metrics and coefficients for reference
metrics = pd.DataFrame({
    "Metric": ["MAE", "MSE", "RMSE", "R2 Score", "Intercept"],
    "Value": [mae, mse, rmse, r2, model.intercept_]
})
metrics.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)
