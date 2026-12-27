![Customer Churn Prediction](assets/project_header.svg)

[![Live demo](https://img.shields.io/badge/LIVE_DEMO-Open_App-087F70?style=for-the-badge)](https://kalyan870.github.io/trainlyze-task3-customer-churn/)

🌐 **Live app:** [https://kalyan870.github.io/trainlyze-task3-customer-churn/](https://kalyan870.github.io/trainlyze-task3-customer-churn/)

# Trainlyze Task 3 — Project 1: Customer Churn Prediction

<!-- live-demo:start -->
[![Live Demo](https://img.shields.io/badge/LIVE_DEMO-Open_App-087F6D?style=for-the-badge)](https://kalyan870.github.io/trainlyze-task3-customer-churn/)

🌐 **Live App:** [https://kalyan870.github.io/trainlyze-task3-customer-churn/](https://kalyan870.github.io/trainlyze-task3-customer-churn/)

<!-- live-demo:end -->


[Notebook](notebooks/churn_prediction.ipynb) · [Metrics](results/metrics.json) · [Reports](docs/) · [Source](train_project.py)

**Held-out accuracy** 78.07%  |  **ROC-AUC** 0.821  |  **Recall** 48.93%

This project predicts customer churn using IBM’s Telco Customer Churn dataset. The dataset contains 7,043 customer records, including 1,869 churners.

## Method

Customer IDs are excluded. Blank total charges are imputed, categorical fields are one-hot encoded, and a Random Forest with 100 bootstrap trees is trained on a stratified 80/20 split using seed 42. Out-of-bag accuracy is recorded.

## Held-out results

| Metric | Value |
|---|---:|
| Accuracy | 78.07% |
| Balanced accuracy | 68.76% |
| Precision | 60.80% |
| Recall | 48.93% |
| F1 | 54.22% |
| ROC-AUC | 82.07% |
| Average precision | 61.21% |
| OOB accuracy | 78.45% |

### Customer churn distribution

![Customer churn distribution](results/class_balance.png)

### Top feature importance

![Top feature importance](results/feature_importance.png)

### Confusion matrix

![Confusion matrix](results/confusion_matrix.png)

### ROC and precision-recall curves

![ROC and precision-recall curves](results/roc_pr.png)

## Run locally

```bash
python -m pip install -r requirements.txt
python train_project.py
python -m jupyter notebook notebooks/churn_prediction.ipynb
```

## Files

- `notebooks/churn_prediction.ipynb` — executed walkthrough
- `train_project.py` — preprocessing, training, evaluation and `predict_churn`
- `data/telco_sample.csv` — sample without customer IDs
- `results/` — metrics, feature rankings, predictions, model and charts
- `docs/` — PDF and editable Word submission reports

The full source CSV is downloaded automatically if absent.

## Source and limitations

[IBM Telco Customer Churn dataset](https://github.com/IBM/telco-customer-churn-on-icp4d). At the 0.5 threshold, 183 of 374 churners are detected and 191 are missed. Recall is 48.93%, so a retention team should evaluate alternative thresholds and review costs before using the model. Feature importance does not establish causality.

## Predict from a JSON file

```bash
python predict.py example.json
```

The included example contains one real dataset feature record. The command loads the saved model and prints a probability and predicted class. Train first if the model file is missing.
