
# Supervised Learning Studio: Regression & Classification

**Module 05: Machine Learning — Supervised Learning**

*Machine Learning Production Master Series*

**Local development port:** `8170` | **Backend:** FastAPI + Scikit-Learn | **Frontend:** HTML, CSS, JavaScript + Chart.js


# Supervised Learning Studio: Regression & Classification

**Module 05: Machine Learning — Supervised Learning**

*Machine Learning Production Master Series*
**Local port:** `8170` | **Hugging Face Space port:** `7860` | **Service:** FastAPI + Scikit-Learn + Chart.js dashboard

---

## 1. Overview & Curriculum Focus
This project provides an interactive learning and experimentation studio for **Supervised Learning (Regression & Classification)** adhering directly to the curriculum:
- **Linear & Logistic Regression:** Mathematical derivations, OLS normal equation $(\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$, Gradient Descent, Cross-Entropy Loss, and Sigmoid transformation $\sigma(z) = \frac{1}{1 + e^{-z}}$.
- **Regularization & Feature Sparsity:** L2 (Ridge) vs L1 (Lasso) penalty formulations, bias-variance tradeoff.
- **Model Interpretability:** Standardized coefficients $\beta^*$, Log-Odds, and Odds Ratios ($\text{OR} = e^\beta$) with verbal explanations for clinical/financial decision-making.
- **Train/Test Splitting & Leakage Pathology:** Random vs Stratified splits (demonstrating class balance preservation), and proof of data leakage when preprocessing scalers are fitted prior to splitting.
- **Bias-Variance Polynomial Sweep:** Polynomial complexity curves ($d = 1 \dots 8$) quantifying Underfitting (High Bias) vs Overfitting (High Variance).
- **Multicollinearity & Diagnostics:** Variance Inflation Factor ($\text{VIF} = \frac{1}{1 - R_j^2}$), Pearson correlation matrices, and 1D Partial Dependence functions.

---

## 2. Architecture & Directory Layout

```
SupervisedLearning_Studio_Live_Project/
├── app.py                             # FastAPI Web Application & REST APIs (Port 8170)
├── demo_cli.py                        # Terminal CLI runner with --all and modular flags
├── run.sh                             # Automated port-clearing launch script
├── requirements.txt                   # Production dependencies
├── README.md                          # Architecture and mathematical documentation
├── data/
│   ├── housing_regression.csv         # 500 records, 6 features, target: price_thousands
│   └── loan_classification.csv        # 500 records, 7 features, target: default_risk
├── supervised_engine/
│   ├── __init__.py                    # Engine exports
│   ├── regression_engine.py           # Linear, Ridge, Lasso, OLS, Adj-R², RMSE, MAE, residuals
│   ├── classification_engine.py       # Logistic, Odds Ratios, Confusion Matrix, ROC-AUC, PR
│   ├── split_validation_engine.py     # Random/Stratified, Data Leakage, Bias-Variance sweep
│   └── interpretation_engine.py       # VIF auditor & Partial Dependence marginal curves
├── static/
│   ├── css/style.css                  # Dark glassmorphic styling
│   └── js/main.js                     # Interactive client logic and Chart.js visualizations
└── templates/
    └── index.html                     # 5 glassmorphic tabs and interactive sandboxes
```

---

## 3. Five Interactive Labs

### Lab 1: Regression Lab
- Train **LinearRegression**, **Ridge (L2)**, or **Lasso (L1)**.
- Live metrics: $R^2$, Adjusted $R^2$, RMSE, MAE, 5-Fold Cross-Validation $R^2$, and Durbin-Watson statistic.
- Ranked feature coefficient table with standardized $\beta^*$ and plain-English financial impacts.
- Interactive residual scatter plot with $45^\circ$ reference line.

### Lab 2: Classification Lab
- Train **Logistic Regression** with L1 or L2 penalty.
- Dynamic **Decision Threshold Slider** ($\tau \in [0.05, 0.95]$) that updates Confusion Matrix (TP, FP, TN, FN) and Accuracy, Precision, Recall, Specificity, F1-Score in real time without retraining.
- Mathematical Odds Ratio table ($\text{OR} = e^\beta$) with percentage risk shift.
- Full ROC Curve (with AUC) and Precision-Recall Curve.

### Lab 3: Split & Leakage Lab
- **Random vs Stratified Split Analyzer:** Measures target distribution shift on imbalanced datasets.
- **Data Leakage Pathology Demonstration:** Side-by-side comparison of a scaler fitted on train + test features versus a clean train-only scaler. The lab reports scaler-statistic contamination and explains why ordinary least-squares RMSE can remain unchanged under affine rescaling.
- **Bias-Variance Polynomial Sweep:** Explores polynomial degrees, using a validation split to select complexity and a separate final test split to report generalization error.

### Lab 4: What-If Prediction Sandbox
- **House Price Predictor:** Real-time sliders for square feet, beds, baths, distance to metro, school rating, and property age. Outputs a dollar prediction with an approximate 95% empirical prediction interval calibrated on held-out absolute residuals.
- **Loan Default Risk Scorer:** Real-time applicant sliders for age, income, credit score, DTI, employment, loan amount, and defaults. Outputs default probability $P(Y=1)$, Risk Tier badge, and waterfall log-odds contributions.

### Lab 5: Model Interpretation & VIF
- **VIF Auditor:** Auxiliary regressions computing $\text{VIF}_j = \frac{1}{1 - R_j^2}$ with automated health status (Low, Moderate, High/Collinear).
- **Partial Dependence Function (PDP):** 1D marginal curve isolating the effect of any single predictor while holding all other features at median.

---

## 4. Implementation Notes & Validation

- Regression preprocessing is fitted on the training split only. Linear, Ridge, and Lasso metrics, coefficients, and predictions all use the same scaled estimator; reported raw coefficients are transformed back into the original feature units.
- Cross-validation places `StandardScaler` inside a scikit-learn `Pipeline`, so each fold learns its own training-only scaling parameters.
- The house-price interval is an approximate empirical split-conformal-style prediction interval, not a confidence interval for the mean response. Its radius is calibrated from held-out absolute residuals.
- The Durbin-Watson statistic is displayed as a diagnostic number, but its interpretation is limited because the holdout rows are randomly shuffled; meaningful autocorrelation analysis requires an ordered sequence.
- The leakage lab shows scaler-statistic contamination directly. Ordinary least-squares predictions can remain unchanged because affine feature scaling does not change the fitted linear function.
- Polynomial degree is selected on a validation set; the final test set is held back for a separate generalization estimate.

## 5. Quickstart Instructions

### Environment Setup
Use Python 3.11+ and install the pinned dependencies:
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

### Starting the Web Dashboard
```bash
# macOS/Linux
./run.sh

# Any platform
python -m uvicorn app:app --host 127.0.0.1 --port 8170
```
Open your browser to: **`http://127.0.0.1:8170`**. The dashboard does not depend on machine-specific paths.

### Running the Terminal CLI
```bash
# Run all 6 labs end-to-end
python demo_cli.py --all

# Run specific modules
python demo_cli.py --regression --algorithm ridge --alpha 2.5
python demo_cli.py --classification --threshold 0.35
python demo_cli.py --leakage
python demo_cli.py --bias-variance
python demo_cli.py --interpret
```


## 6. Running Tests

```bash
python -m unittest discover -s tests -v
```

The suite covers Linear/Ridge/Lasso training and prediction, L1/L2 logistic classification, threshold tuning, split/leakage/bias-variance analysis, VIF/PDP calculations, and the FastAPI routes.


## 7. Hugging Face Spaces Deployment

## 7. Deployment Architecture

The project uses a two-part deployment architecture:

### Backend — Render

The existing FastAPI application and supervised learning engines are hosted on Render.

- Runtime: Python
- Application server: Uvicorn
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
- Health-check endpoint: `/healthz`

### Landing Page — Hugging Face Static Space

A separate Hugging Face Static Space hosts the public landing page.

- SDK: Static
- Purpose: Project introduction and access to the deployed application.
- The landing page links to the FastAPI application hosted on Render.

### Source Code — GitHub

GitHub maintains the source code, documentation, datasets, and automated CI workflow.

The Dockerfile is retained in the repository as an optional container deployment configuration. It is not required for the selected Render and Hugging Face Static deployment architecture.

## 8. Data, Intended Use & Limitations

The repository includes two fixed CSV datasets for teaching and demonstration. Their provenance is not documented in the supplied project files, so users should not assume that they represent a real population or production data. Model scores are specific to these files and the configured train/test splits. The loan-risk and house-price outputs are educational demonstrations only and must not be used for lending, underwriting, property valuation, or other real-world decisions.

The approximate house-price prediction interval is an empirical interval calibrated from held-out residuals; it is not a confidence interval for the mean response or a guarantee of coverage under distribution shift.

## 9. Development & Contribution Workflow

See [CONTRIBUTING.md](CONTRIBUTING.md) for the branch, test, and pull-request workflow. GitHub Actions runs the automated test suite on pushes and pull requests.

Before making this repository public, choose a license that you have the right to apply to all included code and data. No license has been added because the source archive did not specify redistribution terms.
