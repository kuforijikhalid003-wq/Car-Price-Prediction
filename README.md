# 🚗 Car Price Prediction with Machine Learning

Predicting used car selling prices from features like age, mileage, fuel type, transmission, and present (showroom) price using regression models.

## Overview

This project walks through a full ML workflow on a used-car dataset (301 listings):

1. **Data Cleaning** — checked for nulls and duplicates, dropped duplicate rows
2. **Feature Engineering** — converted `year` into `car_age`; selected relevant numeric and categorical features
3. **Exploratory Data Analysis** — distribution of selling price, average price by fuel type and transmission, correlation heatmap, trends over time
4. **Preprocessing** — encoded categorical variables (fuel type, transmission), scaled numeric features with `StandardScaler`
5. **Modeling** — trained and compared Linear Regression and Random Forest (tuned with `GridSearchCV`)
6. **Evaluation** — MAE, RMSE, R², plus an actual-vs-predicted plot and a coefficient-based feature importance view

## Dataset

- `car data.csv` — 301 used car listings
- Features: `car_name`, `year`, `present_price`, `driven_kms`, `fuel_type`, `selling_type`, `transmission`, `owner`
- Target: `selling_price`

## Tech Stack

- Python
- pandas, numpy — data handling
- matplotlib, seaborn — visualization
- scikit-learn — preprocessing, modeling, evaluation

## Results

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 1.5408119 | 2.583688 | 0.7409934356413557 |

## Key Takeaways

- `present_price` is the strongest single predictor of selling price, since it already captures brand and model tier.
- Car age and mileage negatively correlate with price, as expected from depreciation.
- Random Forest captures non-linear pricing patterns that Linear Regression misses.

## How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
jupyter notebook car_price_prediction.ipynb
```

## Project Structure

```
├── car data.csv
├── car_price_prediction.ipynb
└── README.md
```

## Author

Kuforiji Khalid — built as part of a data science internship / self-study project.
