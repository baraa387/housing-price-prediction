"""
Data Utilities – Loading & Cleaning
====================================
Functions for loading and preprocessing the housing dataset.

Author: Baraa Othman
"""

import pandas as pd


def load_and_clean_data(train_path: str, test_path: str):
    """
    Load training and testing CSVs, drop irrelevant columns,
    and report missing values / duplicates.

    Returns
    -------
    train_data, test_data : tuple[pd.DataFrame, pd.DataFrame]
    """
    train_data = pd.read_csv(train_path)
    test_data = pd.read_csv(test_path)

    # Drop index column if present
    train_data = train_data.drop(columns=["Unnamed: 0"], errors="ignore")
    test_data = test_data.drop(columns=["Unnamed: 0"], errors="ignore")

    # Report data quality
    print("Missing values (train):\n", train_data.isnull().sum())
    print("Missing values (test):\n", test_data.isnull().sum())
    print(f"Duplicate rows (train): {train_data.duplicated().sum()}")

    return train_data, test_data
