"""
Exploratory Data Analysis (EDA)
===============================
Visualisations for understanding the housing price dataset.

Author: Baraa Othman
"""

import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd


def perform_eda(data: pd.DataFrame) -> None:
    """Generate distribution, correlation, and scatter plots."""

    print("Target variable summary:\n", data["price"].describe())

    # 1. Price distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(data["price"], kde=True, bins=50)
    plt.title("Distribution of Housing Prices", fontsize=16)
    plt.xlabel("Price", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.tight_layout()
    plt.show()

    # 2. Correlation heatmap
    plt.figure(figsize=(12, 8))
    sns.heatmap(
        data.corr(numeric_only=True),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        square=True,
    )
    plt.title("Correlation Heatmap", fontsize=16)
    plt.tight_layout()
    plt.show()

    # 3. Square metres vs price
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=data["squareMeters"], y=data["price"])
    plt.title("Square Metres vs Price", fontsize=16)
    plt.xlabel("Square Metres", fontsize=12)
    plt.ylabel("Price", fontsize=12)
    plt.tight_layout()
    plt.show()
