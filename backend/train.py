import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import matplotlib.pyplot as plt
import json

df = pd.read_csv("dataset.csv")

X = df[["x1", "x2", "x3"]]
y = df["y"]

# 80/20 split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# pipeline: standardise -> ridge regression
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge(alpha=0.1)),
])

pipe.fit(X_train, y_train)

preds = pipe.predict(X_test)

mse = mean_squared_error(y_test, preds)
r2 = r2_score(y_test, preds)

print("Test MSE: ", mse)
print("Test R2: ", r2)

# save the whole pipeline
joblib.dump(pipe, "regression_pipeline.pkl")

with open("metrics.json", "w") as f:
    json.dump({"mse":mse, "r2":r2}, f)

# Plotting

# predictions for train and test
train_preds = pipe.predict(X_train)
test_preds = pipe.predict(X_test)

plt.figure(figsize=(6, 6))

plt.scatter(y_train, train_preds, alpha=0.5, label="train")
plt.scatter(y_test, test_preds, alpha=0.5, label="test")

# diagonal reference line
min_val = min(y.min(), train_preds.min(), test_preds.min())
max_val = max(y.max(), train_preds.max(), test_preds.max())
plt.plot([min_val, max_val], [min_val, max_val])

plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.legend()
plt.title("Model Prediction vs Actual Values")

plt.show()