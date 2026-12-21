# EVPredict-Hybrid: EV Energy Consumption & Range Predictor

A machine learning web app that predicts an electric vehicle's trip energy consumption (kWh) from real-world trip and battery telemetry, with a quick driving-range estimator. Built with a LightGBM model that outperformed 9 other regression approaches in our benchmark.

<p align="center">
  <img src="screenshots/predict-form.png" width="48%" alt="Trip input form">
  <img src="screenshots/predict-result.png" width="48%" alt="Predicted energy consumption result">
</p>

## Highlights

- **LightGBM regression pipeline** with feature engineering and feature selection (R² = 0.894 on a held-out test set)
- **Model comparison** across linear, tree-based, and boosting models
- **Explainability**: permutation feature importance and LIME were used in analysis to show which inputs drive predictions
- **Flask web app** with an energy prediction page (including a driving tip) and a range estimator

## Model Performance

Trained on the [Electric Vehicle Trip Energy Consumption dataset](https://ets-data.sciopen.com/ETSD.2023.9190020) (70/30 train/test split, IQR outlier removal, feature scaling). Benchmark figures are from the project report.

| Model | R² | CV R² | RMSE |
|---|---|---|---|
| **LightGBM** | **0.894** | **0.866** | **0.740** |
| Gradient Boosting | 0.889 | 0.863 | 0.759 |
| XGBoost | 0.883 | 0.853 | 0.777 |
| Random Forest | 0.882 | 0.854 | 0.781 |
| Linear Regression (baseline) | 0.862 | 0.835 | 0.846 |

The most influential feature was trip distance, followed by the speed-to-distance ratio and current.

## How It Works

1. The user enters trip details (distance, duration, time, day), performance metrics (speed, current, voltage), and battery and location data (min/max cell temperature, GPS).
2. The app derives features: hour of day, weekend flag, speed-to-distance ratio, power (current × voltage), and battery temperature spread.
3. A scikit-learn pipeline (`ColumnTransformer` → `SelectKBest` → `LGBMRegressor`) predicts energy consumption.
4. The range page estimates range from energy use per km, shown with a ±15% band.

## Tech Stack

Python, Flask, scikit-learn, LightGBM, pandas, NumPy, LIME, Bootstrap

## Getting Started

```bash
git clone <your-repo-url>
cd <repo-name>
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000.

## Project Structure

```
├── app.py                              # Flask routes and prediction logic
├── best_energy_consumption_model_new.pkl  # Trained pipeline
├── requirements.txt
├── .gitignore
├── screenshots/
└── templates/                          # HTML pages
```

## Notes

- The range estimate is a simple physics-based approximation, not an ML prediction. It assumes a 60 kWh battery, so treat results as indicative only.
- The model was saved with scikit-learn 1.8.0, so `requirements.txt` pins that version to avoid load errors.

## Team

B.Tech Computer Science & Engineering final-year project at the Federal Institute of Science and Technology (FISAT), 2026.
Gautham Santhosh, Geevarghese Mathew, Judit Merina Johny, Megha Shaji T M.