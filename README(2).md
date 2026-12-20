# Breast Cancer Classifier

An end-to-end machine learning project that predicts whether a breast tumor is **malignant** or **benign** from 30 numeric measurements of cell nuclei (Breast Cancer Wisconsin Diagnostic dataset, 569 samples).

The project covers the full workflow: data splitting, model comparison with cross-validation, hyperparameter tuning, held-out evaluation, model explanation, saving the model, and a prediction CLI with tests.

> **Disclaimer:** This is an educational project, not a medical device.

## Results

Three models were tuned with 5-fold stratified cross-validation (`GridSearchCV`, ROC-AUC) on the training set only. The best one by CV score was then evaluated once on a held-out 20% test set.

| Model | CV ROC-AUC |
|---|---|
| **Logistic Regression** (selected) | **0.9959** |
| Gradient Boosting | 0.9929 |
| Random Forest | 0.9909 |

**Test set performance (114 samples):**

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0.9825 | 0.9861 | 0.9861 | 0.9861 | 0.9954 |

| Confusion matrix | ROC curve | Feature importance |
|---|---|---|
| ![cm](reports/confusion_matrix.png) | ![roc](reports/roc_curve.png) | ![fi](reports/feature_importance.png) |

A simple, scaled logistic regression beat the tree ensembles here, which is common on small, clean, mostly linearly separable tabular data.

## Project structure

```
.
├── src/
│   ├── data.py        # loading + stratified split
│   ├── train.py       # tuning, model selection, evaluation, plots, saving
│   └── predict.py     # CLI for inference
├── tests/
│   └── test_pipeline.py
├── models/            # saved model (model.joblib)
├── reports/           # metrics.json and plots
└── requirements.txt
```

## Quick start

```bash
git clone https://github.com/j98075385-max/breast-cancer-classifier.git
cd breast-cancer-classifier
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train               # trains, evaluates, saves model + reports
python -m src.predict --sample    # predict on 5 sample rows
python -m src.predict my_data.csv # predict on your own CSV (30 feature columns)
pytest                            # run tests
```

## Methodology

- **Split:** 80/20 stratified so class balance is preserved in both sets.
- **No leakage:** scaling lives inside a `Pipeline`, so it is fit only on training folds during cross-validation.
- **Model selection:** by cross-validated ROC-AUC on the training data; the test set is used once, for the final report.
- **Explainability:** permutation importance on the test set shows which features the model relies on most.
- **Reproducibility:** fixed random seed (`42`).

## Ideas for extending

- Add calibration (`CalibratedClassifierCV`) and a threshold chosen to maximize recall
- Try SVM, XGBoost or LightGBM
- Add SHAP explanations
- Wrap `predict` in a FastAPI endpoint or a Streamlit app
- Add GitHub Actions CI to run `pytest` on every push

## License

MIT
