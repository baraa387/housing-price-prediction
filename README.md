# Housing Price Prediction with Random Forest

A supervised machine learning pipeline that predicts housing prices using **Random Forest Regression**. The project covers the full ML workflow: data cleaning, exploratory data analysis, model training, evaluation, and prediction.

> University project – M.Sc. Management Information Systems, Universität Bremen  
> Course: AI and Computational Management Information Systems (Grade: 1.3)

---

## Results

| Metric | Score |
|--------|-------|
| R² Score | ~0.99 |
| RMSE | Low relative to price range |
| MAE | Low relative to price range |

---

## Pipeline Overview

```
Data Loading → Cleaning → EDA → Feature Selection → Training → Evaluation → Prediction
```

### 1. Exploratory Data Analysis

Distribution of housing prices and correlation analysis across features:

![Price Distribution](screenshots/01_price_distribution.png)
![Correlation Heatmap](screenshots/02_correlation_heatmap.png)
![Square Metres vs Price](screenshots/03_sqm_vs_price.png)

### 2. Model Training & Evaluation

Random Forest Regressor (100 trees) trained on 5 key features: square metres, number of rooms, basement, floors, and garage.

![Residual Plot](screenshots/04_residual_plot.png)
![Actual vs Predicted](screenshots/05_actual_vs_predicted.png)

---

## Project Structure

```
housing-price-prediction/
├── src/
│   ├── main.py              # Pipeline entry point
│   ├── data_utils.py         # Data loading & cleaning
│   ├── eda.py                # Exploratory data analysis & plots
│   └── model_utils.py        # Model training, evaluation & prediction
├── data/
│   ├── train.csv             # Training dataset
│   └── test.csv              # Test dataset
├── screenshots/              # EDA & evaluation plots
├── docs/
│   └── Housing_Price_Prediction_Presentation.pptx
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Getting Started

```bash
# Clone the repo
git clone https://github.com/baraa387/housing-price-prediction.git
cd housing-price-prediction

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python src/main.py
```

Predictions are saved to `output/predicted_prices.csv`.

---

## Key Concepts Demonstrated

| Concept | Implementation |
|---|---|
| Data cleaning & preprocessing | pandas, null/duplicate checks |
| Exploratory Data Analysis | seaborn, matplotlib (histograms, heatmaps, scatter plots) |
| Feature selection | Domain-driven selection of 5 housing features |
| Random Forest Regression | scikit-learn ensemble model (100 estimators) |
| Model evaluation | RMSE, MAE, R² metrics + residual & prediction plots |
| Modular code design | Separated into data, EDA, model, and pipeline modules |

---

## Technologies

Python, pandas, NumPy, scikit-learn, seaborn, matplotlib

---

## Author

**Baraa Othman** – M.Sc. Management Information Systems, Universität Bremen

---

## License

Educational project. Dataset used for academic purposes.
