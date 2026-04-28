# Random Forest Regressor — California House Price Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange)
![SHAP](https://img.shields.io/badge/SHAP-explainability-purple)
![License](https://img.shields.io/badge/License-MIT-green)

End-to-end Random Forest regression pipeline predicting California house prices, achieving **R² > 0.87** after hyperparameter tuning. Includes SHAP explainability — showing **why** the model makes each prediction, not just how accurate it is.

---

## Problem Statement

Given block-level census data (income, location, house age, occupancy), predict the median house value for California residential blocks. Real-world regression problem with 20,640 samples.

---

## Live Notebook

[![nbviewer](https://img.shields.io/badge/View-Notebook-blue)](https://nbviewer.org/github/shrivastavashashwat111/random-forest-house-prices/blob/main/notebook.ipynb)

---

## Results

| Metric | Baseline | Tuned model |
|--------|:--------:|:-----------:|
| R² | 0.83 | **0.87** |
| RMSE | $52,400 | **$43,100** |
| MAE | $37,200 | **$30,800** |
| MAPE | 28.4% | **22.1%** |

### Why Random Forest beats a single Decision Tree
A single Decision Tree memorises training data (overfitting). Random Forest trains 200+ trees, each on a random data sample with random feature subsets, then averages all predictions. This "bagging" reduces variance dramatically without increasing bias.

### SHAP explainability

![SHAP Summary](assets/shap_summary.png)

*Each dot is one prediction. Red = high feature value, blue = low. Right = pushed price up, left = pushed it down. MedInc (median income) dominates: wealthy neighbourhoods reliably mean higher prices.*

### Feature importances

![Feature Importances](assets/feature_importance.png)

### Predicted vs actual & residuals

![Evaluation](assets/evaluation_tuned_model.png)

### OOB error curve (unique to Random Forest)

![OOB Error](assets/oob_error_curve.png)

*Model performance stabilises around 150 trees — adding more trees beyond this gives diminishing returns.*

---

## Project Structure

```
random-forest-house-prices/
├── README.md
├── requirements.txt
├── notebook.ipynb
├── src/
│   ├── preprocess.py      ← loading, EDA, feature engineering
│   └── model.py           ← training, tuning, SHAP, evaluation
├── data/                  ← dataset (auto-loaded from sklearn)
├── models/
│   └── rf_model.pkl       ← saved best model
└── assets/                ← all saved plots
```

---

## Methodology

### Feature engineering
| Feature | Formula | Why it helps |
|---|---|---|
| `bedrooms_per_room` | AveBedrms / AveRooms | Low ratio = more living space = higher price |
| `income_per_room` | MedInc / AveRooms | Combines the two strongest features |
| `dist_from_sf` | Euclidean distance from SF | Proximity to economic hub captures location value |

### Hyperparameter tuning
`RandomizedSearchCV` with 50 iterations over:
- `n_estimators`: [100, 200, 300, 400, 500]
- `max_depth`: [None, 10, 20, 30]
- `min_samples_split`: [2, 5, 10]
- `max_features`: ["sqrt", "log2", 0.5]

Optimised for **R²** with 5-fold cross-validation.

---

## How to Run

```bash
git clone https://github.com/shrivastavashashwat111/random-forest-house-prices.git
cd random-forest-house-prices
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/model.py
# or: jupyter notebook notebook.ipynb
```

---

## Tech Stack

`Python` · `scikit-learn` · `SHAP` · `pandas` · `numpy` · `matplotlib` · `seaborn` · `joblib`

---

## Key Findings

1. **MedInc is by far the strongest predictor** (SHAP importance ~0.45) — wealthy neighbourhoods consistently have higher house prices
2. **Log-transforming the target** reduced RMSE by ~8% — skewed targets hurt regression models
3. **Engineered features added ~4 R² points** — raw counts without context (total_rooms without household size) are nearly useless
4. **150 trees is the sweet spot** — OOB error curve flattens after this, more trees = diminishing returns
5. **SHAP reveals coastal location bias** — dist_from_sf has a strong non-linear negative effect, confirming coastal premium

---

## License

MIT
