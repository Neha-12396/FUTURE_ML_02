# AI-Powered Support Ticket Classification & Priority Management System

An end-to-end NLP and machine learning platform that classifies customer support tickets, assigns operational priority, recommends departments, evaluates model quality, and presents management-ready analytics in Streamlit.

## Business Value

- Automatically routes customer tickets into support categories.
- Identifies urgent outages, payment failures, security risks, and broad customer impact.
- Reduces manual triage time and supports faster response.
- Gives managers category, priority, department, and volume insights.
- Exports cleaned data, predictions, classification results, and analytics reports.

## Features

- Professional multi-page Streamlit dashboard
- CSV upload with automatic encoding detection
- UTF-8, Latin-1, ISO-8859-1, and CP1252 support
- Smart detection of columns such as `Description`, `Issue`, `Complaint`, `Message`, and `Problem`
- Missing value and duplicate analysis
- NLTK and spaCy tokenization
- Stopword removal, optional lemmatization, and optional stemming
- TF-IDF feature extraction and keyword analysis
- Logistic Regression, Naive Bayes, Linear SVM, and Random Forest
- Rule-based high, medium, and low priority assignment
- Accuracy, precision, recall, F1 score, confusion matrix, and classification report
- Category, priority, department, trend, heatmap, and issue-frequency analytics
- Real-time ticket analyzer with category, confidence, priority, risk, and department
- Downloadable reports and prediction history
- Built-in balanced demonstration dataset

## Project Structure

```text
FUTURE_ML_02/
|-- app.py
|-- requirements.txt
|-- README.md
|-- .streamlit/
|   `-- config.toml
|-- dataset/
|   `-- sample_support_tickets.csv
|-- utils/
|   |-- dataset_loader.py
|   |-- text_preprocessor.py
|   |-- feature_engineering.py
|   |-- classifier.py
|   |-- priority_predictor.py
|   |-- evaluator.py
|   `-- visualizations.py
|-- models/
|-- notebooks/
|-- outputs/
|-- reports/
`-- assets/
```

## Quick Start

### 1. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

The app works without downloading extra NLP data. For richer spaCy lemmatization, optionally install:

```bash
python -m spacy download en_core_web_sm
```

### 3. Run the application

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit, typically `http://localhost:8501`.

## Dataset Format

Required fields:

- `Ticket Text`
- `Category`

Optional fields:

- `Priority`
- `Ticket ID`
- `Department`
- `Date`

Example:

```csv
Ticket ID,Ticket Text,Category,Priority,Department,Date
TKT-1001,Payment gateway is failing for all customers,Billing,High,Finance & Billing,2026-01-02
TKT-1002,I need a password reset link,Account,Low,Account Services,2026-01-03
```

Recognized ticket-text aliases include `Description`, `Issue`, `Complaint`, `Message`, `Problem`, `Subject`, and `Ticket Description`.

## Application Workflow

```text
CSV Upload
  -> Encoding Detection
  -> Schema Mapping and Validation
  -> Text Cleaning and Tokenization
  -> Stopword Removal
  -> TF-IDF Feature Extraction
  -> Multi-Model Training
  -> Category Classification
  -> Priority Assignment
  -> Evaluation and Analytics
  -> Downloadable Reports
```

## Modeling Approach

The category pipeline uses TF-IDF unigram and bigram features. Models are trained on an 80/20 train-test split and compared using weighted precision, recall, and F1 score. The model with the highest weighted F1 score becomes the production candidate for live predictions.

Priority assignment uses an explainable weighted rule engine. It detects operational phrases such as `server down`, `payment failed`, `security breach`, `data loss`, `password reset`, urgency language, and broad customer impact. Existing valid priority labels in uploaded data are preserved.

## Dashboard Pages

1. Home
2. Upload Dataset
3. NLP Preprocessing
4. Feature Engineering
5. Model Training
6. Ticket Classification
7. Priority Prediction
8. Support Analytics
9. Model Evaluation
10. Real-Time Ticket Analyzer
11. Download Reports

## Notes for Production

- Replace the demonstration data with historical, reviewed support tickets.
- Use a larger and more balanced labeled dataset before relying on production metrics.
- Review category definitions with support operations stakeholders.
- Monitor model drift and retrain when products or ticket language change.
- Treat confidence as decision support, not a guarantee.
- Persist approved models and predictions in a managed database for multi-user deployments.

## Portfolio Talking Points

- Built a modular NLP pipeline with resilient preprocessing fallbacks.
- Implemented automated schema recognition and CSV quality validation.
- Compared multiple supervised classifiers using business-relevant metrics.
- Designed an explainable priority engine for operational risk.
- Converted technical model output into management-level support analytics.
- Delivered an interactive, deployment-ready Streamlit application.

## License

This project is provided for education, internship submission, portfolio presentation, and technical demonstrations.
