"""
Model Utilities – Training, Evaluation & Prediction
=====================================================
Random Forest Regressor pipeline for housing price prediction.

Author: Baraa Othman
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


FEATURES = ["squareMeters", "numberOfRooms", "basement", "floors", "garage"]
TARGET = "price"


def train_and_evaluate_model(
    train_data: pd.DataFrame, test_data: pd.DataFrame
) -> np.ndarray:
    """
    Train a Random Forest model on the training set, print evaluation
    metrics on a held-out validation split, and return predictions for
    the test set.
    """
    X = train_data[FEATURES]
    y = train_data[TARGET]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate on validation set
    y_pred = model.predict(X_val)
    _print_metrics(y_val, y_pred)
    _plot_residuals(y_val, y_pred)
    _plot_actual_vs_predicted(y_val, y_pred)

    # Predict on unseen test set
    return model.predict(test_data[FEATURES])


def save_predictions(
    test_data: pd.DataFrame, predictions: np.ndarray, output_path: str
) -> None:
    """Save predicted prices to CSV."""
    out = test_data.copy()
    out["predicted_price"] = predictions
    out[["predicted_price"]].to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")


# ── Internal helpers ──────────────────────────────────────────────────────

def _print_metrics(actual, predicted) -> None:
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)
    r2 = r2_score(actual, predicted)
    print(f"RMSE : {rmse:,.2f}")
    print(f"MAE  : {mae:,.2f}")
    print(f"R²   : {r2:.4f}")


def _plot_residuals(actual, predicted) -> None:
    residuals = actual - predicted
    plt.figure(figsize=(8, 5))
    plt.scatter(predicted, residuals, alpha=0.5)
    plt.axhline(y=0, color="r", linestyle="--")
    plt.xlabel("Predicted Prices")
    plt.ylabel("Residuals")
    plt.title("Residual Plot")
    plt.tight_layout()
    plt.show()


def _plot_actual_vs_predicted(actual, predicted) -> None:
    plt.figure(figsize=(8, 5))
    plt.scatter(actual, predicted, alpha=0.5)
    plt.plot(
        [min(actual), max(actual)],
        [min(actual), max(actual)],
        "r--",
        label="Perfect prediction",
    )
    plt.xlabel("Actual Prices")
    plt.ylabel("Predicted Prices")
    plt.title("Actual vs Predicted Prices")
    plt.legend()
    plt.tight_layout()
    plt.show()
