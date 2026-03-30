"""
Housing Price Prediction – Main Pipeline
==========================================
End-to-end ML pipeline: data loading → EDA → model training → prediction.

Author: Baraa Othman

Usage:
    python src/main.py
"""

import os
import sys

# Ensure src/ is importable when running from the project root
sys.path.insert(0, os.path.dirname(__file__))

from data_utils import load_and_clean_data
from eda import perform_eda
from model_utils import train_and_evaluate_model, save_predictions

# Resolve paths relative to the project root
ROOT = os.path.join(os.path.dirname(__file__), "..")
TRAIN_PATH = os.path.join(ROOT, "data", "train.csv")
TEST_PATH = os.path.join(ROOT, "data", "test.csv")
OUTPUT_PATH = os.path.join(ROOT, "output", "predicted_prices.csv")


def main():
    # 1. Load & clean
    train_data, test_data = load_and_clean_data(TRAIN_PATH, TEST_PATH)

    # 2. Exploratory Data Analysis
    perform_eda(train_data)

    # 3. Train, evaluate & predict
    predictions = train_and_evaluate_model(train_data, test_data)

    # 4. Save predictions
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    save_predictions(test_data, predictions, OUTPUT_PATH)
    print("Pipeline complete.")


if __name__ == "__main__":
    main()
