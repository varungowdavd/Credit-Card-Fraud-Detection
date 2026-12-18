# 🛡️ FraudShield AI – Credit Card Fraud Detection System

An end-to-end machine learning application for detecting
potentially fraudulent credit card transactions using
classification algorithms, SMOTE and an interactive
Streamlit dashboard.

## Project Overview

Credit card fraud detection is a challenging machine learning
problem because fraudulent transactions represent a very
small percentage of all transactions.

This project compares Logistic Regression and Random Forest
models with and without SMOTE to evaluate the impact of
class imbalance on fraud detection performance.

## Features

- Exploratory Data Analysis (EDA)
- Data cleaning and preprocessing
- Class imbalance handling using SMOTE
- Four machine learning model configurations
- Individual transaction prediction
- Batch CSV prediction
- Interactive transaction analytics
- Model performance comparison
- Confusion matrix visualization
- Downloadable prediction results

## Technology Stack

| Category | Technology |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Oversampling | Imbalanced-learn, SMOTE |
| Visualization | Matplotlib, Seaborn, Plotly |
| User Interface | Streamlit |
| Model Serialization | Joblib |
| Development | VS Code, Jupyter Notebook |
| Version Control | Git, GitHub |

## Dataset

The project uses the publicly available Credit Card Fraud
Detection dataset.

- Total transactions: 284,807
- Normal transactions: 284,315
- Fraudulent transactions: 492
- Fraud rate: approximately 0.173%
- Features: Time, V1–V28, Amount
- Target: Class (0 = Normal, 1 = Fraud)

Dataset source:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

## System Architecture

```mermaid
flowchart TD
    A[Credit Card Dataset] --> B[Data Preprocessing]
    B --> C[Stratified Train-Test Split]
    C --> D[Training Data]
    C --> E[Testing Data]
    D --> F[Feature Scaling]
    F --> G[Original Training Data]
    F --> H[SMOTE Oversampling]
    G --> I[Logistic Regression and Random Forest]
    H --> J[Logistic Regression and Random Forest with SMOTE]
    I --> K[Trained Models]
    J --> K
    E --> L[Transform Test Data]
    L --> M[Model Evaluation]
    K --> M
    K --> N[Streamlit Dashboard]
    M --> N
    N --> O[Individual and Batch Prediction]
```

## Data Preprocessing

- Removed duplicate records and missing values
- Removed the Time feature
- Separated input features and target variable
- Applied an 80:20 stratified train-test split
- Standardized the Amount feature using training data
- Applied SMOTE exclusively to training data

### Dataset Split

| Dataset | Transactions |
|---|---:|
| Original Dataset | 284,807 |
| After Preprocessing | 283,726 |
| Training Dataset | 226,980 |
| Testing Dataset | 56,746 |
| Training Dataset After SMOTE | 453,204 |

## Model Performance

The following results were obtained on the held-out test set.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 99.92% | 85.07% | 60.00% | 70.37% | 95.75% | 69.00% |
| Logistic Regression + SMOTE | 97.39% | 5.34% | 87.37% | 10.07% | 96.05% | 67.35% |
| Random Forest | 99.95% | 97.22% | 73.68% | 83.83% | 92.94% | 79.36% |
| Random Forest + SMOTE | 99.95% | 91.14% | 75.79% | 82.76% | 94.45% | 80.39% |

## Key Findings

- Random Forest achieved the highest precision and F1-score.
- Logistic Regression with SMOTE achieved the highest recall.
- SMOTE improved fraud recall but introduced additional
  false-positive predictions.
- Random Forest with SMOTE achieved the highest Average
  Precision.
- Accuracy alone is insufficient for evaluating highly
  imbalanced datasets.

## Dashboard Screenshots

### Overview

![Overview](images/dashboard_overview.png)

### Transaction Analytics

![Analytics](images/transaction_analytics.png)

### Fraud Detection

![Fraud Detection](images/fraud_detection.png)

### Model Performance

![Performance](images/model_performance.png)

### Batch Prediction

![Batch Prediction](images/batch_prediction.png)

## Model Comparison

![Model Comparison](images/model_comparison.png)

## Project Structure

```text
Credit-Card-Fraud-Detection/
├── .streamlit/
│   └── config.toml
├── data/
├── notebooks/
│   └── fraud_detection.ipynb
├── src/
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── evaluate.py
│   └── predict.py
├── models/
├── images/
├── app.py
├── model_results.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/varungowdavd/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Download the dataset

Download creditcard.csv from the dataset source and place
it inside the data directory.

### 5. Train the models

```bash
python src/train_model.py
```

### 6. Evaluate the models

```bash
python src/evaluate.py
```

### 7. Launch the application

```bash
python -m streamlit run app.py
```

## Limitations

- The system uses historical, anonymized transaction data.
- The PCA features cannot be directly interpreted as ordinary
  credit card details.
- Model scores are not calibrated real-world fraud probabilities.
- The system is not connected to a live banking service.
- Model performance may change on unseen transaction distributions.
- The dataset and trained model files are excluded from the
  repository and must be downloaded or generated locally.

## Future Enhancements

- XGBoost and LightGBM classification
- Hyperparameter optimization
- Cost-sensitive learning
- Decision threshold optimization
- SHAP-based model explainability
- REST API integration
- Real-time transaction monitoring
- Model drift detection
- Docker deployment

## Author

**Varun Gowda**

Artificial Intelligence and Data Science Engineering

GitHub: https://github.com/varungowdavd

## Disclaimer

This project is developed for educational and portfolio
purposes. It is not intended for production banking or
financial decision-making.