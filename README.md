# Supervised Learning Studio: Regression & Classification

**Module 05: Machine Learning — Supervised Learning**

*Machine Learning Production Master Series*

**Local development port:** `8170` | **Backend:** FastAPI + Scikit-Learn | **Frontend:** HTML, CSS, JavaScript + Chart.js

**Live application:** [Launch Supervised Learning Studio](https://supervised-learning-studio.onrender.com)  
**Project landing page:** [Hugging Face Space](https://huggingface.co/spaces/chinmyanand-hurukadli/supervised-learning-studio)  
**Source code:** [GitHub Repository](https://github.com/Chinmy2201/Supervised-Learning-Studio)

---

## 1. Overview & Curriculum Focus

This project provides an interactive learning and experimentation studio for **Supervised Learning (Regression & Classification)**, covering:

- **Linear & Logistic Regression:** Mathematical foundations, OLS normal equation $(\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$, Gradient Descent, Cross-Entropy Loss, and Sigmoid transformation $\sigma(z) = \frac{1}{1 + e^{-z}}$.
- **Regularization & Feature Sparsity:** L2 (Ridge) vs L1 (Lasso) penalty formulations and the bias-variance tradeoff.
- **Model Interpretability:** Standardized coefficients $\beta^*$, Log-Odds, and Odds Ratios ($\text{OR} = e^\beta$), with plain-language explanations.
- **Train/Test Splitting & Leakage:** Random vs Stratified splits, class-balance preservation, and demonstrations of preprocessing leakage.
- **Bias-Variance Polynomial Sweep:** Polynomial complexity curves ($d = 1 \dots 8$) illustrating underfitting (high bias) and overfitting (high variance).
- **Multicollinearity & Diagnostics:** Variance Inflation Factor ($\text{VIF} = \frac{1}{1 - R_j^2}$), Pearson correlation matrices, and 1D Partial Dependence functions.

---

## 2. Architecture & Directory Layout

```text
SupervisedLearning_Studio_Live_Project/
├── app.py                             # FastAPI web application and REST APIs
├── demo_cli.py                        # Terminal CLI runner
├── run.sh                             # Local launch helper
├── requirements.txt                   # Production dependencies
├── requirements-dev.txt               # Development dependencies
├── Dockerfile                         # Optional container deployment
├── README.md                          # Project and deployment documentation
├── data/
│   ├── housing_regression.csv         # Housing regression dataset
│   └── loan_classification.csv        # Loan classification dataset
├── supervised_engine/
│   ├── __init__.py                    # Engine exports
│   ├── regression_engine.py           # Linear, Ridge, Lasso and regression metrics
│   ├── classification_engine.py       # Logistic regression, thresholds and metrics
│   ├── split_validation_engine.py     # Splits, leakage and bias-variance analysis
│   └── interpretation_engine.py       # VIF auditor and Partial Dependence
├── static/
│   ├── css/style.css                  # Dashboard styling
│   └── js/main.js                     # Interactive client logic and Chart.js visuals
├── templates/
│   └── index.html                     # Interactive dashboard interface
└── tests/                             # Automated tests
```

The repository also contains GitHub Actions configuration and contribution documentation.

---

## 3. Five Interactive Labs

### Lab 1: Regression Lab
- Train **LinearRegression**, **Ridge (L2)**, or **Lasso (L1)**.
- Live metrics: $R^2$, Adjusted $R^2$, RMSE, MAE, 5-Fold Cross-Validation $R^2$, and Durbin-Watson statistic.
- Ranked feature coefficient table with standardized $\beta^*$ and plain-English explanations.
- Interactive residual scatter plot with a $45^\circ$ reference line.

### Lab 2: Classification Lab
- Train **Logistic Regression** with L1 or L2 penalty.
- Dynamic **Decision Threshold Slider** ($\tau \in [0.05, 0.95]$) that updates the Confusion Matrix and classification metrics without retraining.
- Mathematical Odds Ratio table ($\text{OR} = e^\beta$).
- ROC Curve (with AUC) and Precision-Recall Curve.

### Lab 3: Split & Leakage Lab
- **Random vs Stratified Split Analyzer:** Measures target distribution shift on imbalanced datasets.
- **Data Leakage Demonstration:** Compares a scaler fitted on train + test features with a clean train-only scaler.
- **Bias-Variance Polynomial Sweep:** Explores polynomial degrees, selects complexity on a validation split, and reports generalization on a separate test split.

### Lab 4: What-If Prediction Sandbox
- **House Price Predictor:** Interactive inputs for property features and a predicted price with an approximate empirical prediction interval.
- **Loan Default Risk Scorer:** Applicant inputs and predicted default probability, risk tier, and log-odds contributions.

### Lab 5: Model Interpretation & VIF
- **VIF Auditor:** Auxiliary regressions compute $\text{VIF}_j = \frac{1}{1 - R_j^2}$ with automated multicollinearity status.
- **Partial Dependence Function (PDP):** 1D marginal curve showing the effect of a selected predictor while holding other features at representative values.

---

## 4. Implementation Notes & Validation

- Regression preprocessing is fitted on the training split only. Linear, Ridge, and Lasso metrics, coefficients, and predictions use the same scaled estimator; reported raw coefficients are transformed back into original feature units.
- Cross-validation places `StandardScaler` inside a scikit-learn `Pipeline`, so each fold learns its own training-only scaling parameters.
- The house-price interval is an approximate empirical split-conformal-style prediction interval, not a confidence interval for the mean response. Its radius is calibrated from held-out absolute residuals.
- The Durbin-Watson statistic is displayed as a diagnostic number, but interpretation is limited because holdout rows are randomly shuffled; meaningful autocorrelation analysis requires an ordered sequence.
- The leakage lab demonstrates scaler-statistic contamination. Ordinary least-squares predictions can remain unchanged because affine feature scaling does not change the fitted linear function.
- Polynomial degree is selected on a validation set; the final test set is held back for a separate generalization estimate.

---

## 5. Quickstart Instructions

### Environment Setup

Use Python 3.11+ and install the project dependencies:

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate

python -m pip install -r requirements-dev.txt
```

### Starting the Web Dashboard

```bash
# macOS/Linux
./run.sh

# Any platform
python -m uvicorn app:app --host 127.0.0.1 --port 8170
```

Open **http://127.0.0.1:8170** in your browser.

### Running the Terminal CLI

```bash
# Run all labs end-to-end
python demo_cli.py --all

# Run specific modules
python demo_cli.py --regression --algorithm ridge --alpha 2.5
python demo_cli.py --classification --threshold 0.35
python demo_cli.py --leakage
python demo_cli.py --bias-variance
python demo_cli.py --interpret
```

---

## 6. Running Tests

```bash
python -m unittest discover -s tests -v
```

The suite covers regression algorithms and prediction, classification penalties and thresholds, split/leakage/bias-variance analysis, interpretation engines, and FastAPI routes.

**Deployment validation:** The project test suite completed successfully with **7 tests passing**. Python compilation and dependency checks also passed during deployment preparation.

---

## 7. Production Deployment Architecture

The project uses a three-platform deployment architecture. Each platform has a distinct responsibility:

| Platform | Responsibility |
|---|---|
| **GitHub** | Source-code hosting, version control, project documentation and CI workflow |
| **Render** | Hosts the FastAPI backend, ML engines, REST APIs and interactive dashboard |
| **Hugging Face Spaces** | Hosts the static public landing page and links visitors to the live application |

### 7.1 Backend Deployment — Render

The existing FastAPI application was deployed as a Python Web Service on Render.

| Configuration | Value |
|---|---|
| Service type | Web Service |
| Runtime | Python 3 |
| Branch | `main` |
| Root directory | Repository root |
| Build command | `pip install -r requirements.txt` |
| Start command | `uvicorn app:app --host 0.0.0.0 --port $PORT` |
| Instance | Free tier |

**Startup optimization**

During the first deployment, Render built the application successfully but timed out while detecting an available application port. The application performed baseline model training synchronously during module import.

To improve startup behavior, baseline regression and classification training were moved into a background thread using `asyncio.to_thread()` and a FastAPI startup event. This allows Uvicorn to start accepting requests without waiting for baseline training to finish.

The existing model engines and application endpoints were retained.

**Health verification**

The `/healthz` endpoint reports service status and the initialization state of both baseline models.

- Service status: `healthy`
- Regression model: trained after background initialization
- Classification model: trained after background initialization
- Port: supplied dynamically through Render's `PORT` environment variable

**Live backend:** https://supervised-learning-studio.onrender.com  
**Health endpoint:** https://supervised-learning-studio.onrender.com/healthz

### 7.2 Public Landing Page — Hugging Face Static Space

A separate Hugging Face Space was created using the **Static SDK** and Blank template.

The landing page is built with:
- HTML for page structure.
- CSS for styling and responsive presentation.
- JavaScript for client-side interactions.

It includes:
1. Project introduction and overview.
2. Feature descriptions for Regression, Classification, Model Evaluation and Explainability.
3. Technology stack.
4. GitHub repository links.
5. A **Launch Application** link to the Render-hosted dashboard.

The Static Space hosts frontend assets only. It does not run the Python backend or machine-learning engines.

**Live landing page:** https://huggingface.co/spaces/chinmyanand-hurukadli/supervised-learning-studio

### 7.3 Deployment Flow

```mermaid
flowchart TD
    A["Local Development<br/>VS Code + Python"] --> B["Testing and Validation"]
    B --> C["Git Repository"]
    C --> D["GitHub<br/>Main Branch"]
    D --> E["Render<br/>FastAPI Web Service"]
    D --> F["Hugging Face Spaces<br/>Static SDK"]
    F --> G["Launch Application"]
    G --> E
    E --> H["Interactive ML Dashboard"]
```

### 7.4 Deployment Considerations

- Render assigns the runtime `PORT`; the application binds to `0.0.0.0`.
- Baseline model training runs in the background after application startup.
- Render Free instances may spin down after inactivity, resulting in a slower first request.
- Hugging Face Static Spaces host frontend assets only; the backend remains on Render.
- The Dockerfile is retained as an optional container deployment configuration. It is not used by the current Render + Hugging Face Static deployment.
- No Gradio conversion or Hugging Face Docker runtime is required for this architecture.

---

## 8. Data, Intended Use & Limitations

The repository includes two fixed CSV datasets for teaching and demonstration. Their provenance is not documented in the supplied project files, so users should not assume that they represent a real population or production data. Model scores are specific to these files and the configured train/test splits.

The loan-risk and house-price outputs are educational demonstrations only and must not be used for lending, underwriting, property valuation, or other real-world decisions.

The approximate house-price prediction interval is an empirical interval calibrated from held-out residuals; it is not a confidence interval for the mean response or a guarantee of coverage under distribution shift.

---

## 9. Development & Contribution Workflow

See [CONTRIBUTING.md](CONTRIBUTING.md) for the branch, test, and pull-request workflow. GitHub Actions runs the automated test suite on pushes and pull requests.

Before making this repository public, choose a license that you have the right to apply to all included code and data. No license has been added because the source archive did not specify redistribution terms.

---

## 10. Project Journey — From Local Development to Production Deployment

This section documents the practical journey from the initial local development environment to a publicly accessible machine-learning application.

### Phase 1: Local Development & Environment Setup

The project was developed in Visual Studio Code using Python.

Key activities:
1. Organized the application into modular components.
2. Implemented the FastAPI application and REST endpoints.
3. Developed regression, classification, split-validation and interpretation engines.
4. Integrated the frontend using HTML, CSS, JavaScript and Chart.js.
5. Prepared datasets, dependencies, tests and deployment configuration.
6. Configured Git, `.gitignore` and project documentation.

### Phase 2: Local Testing & Quality Validation

Before publishing, core functionality was validated locally.

| Validation | Result |
|---|---|
| Python compilation | Passed |
| Unit and API smoke tests | 7/7 passed |
| Regression engine tests | Passed |
| Classification engine tests | Passed |
| Split, leakage and bias-variance tests | Passed |
| Interpretation engine tests | Passed |
| Frontend JavaScript syntax | Passed |
| Python dependency check | Passed |

The FastAPI routes and interactive dashboard were also tested locally.

### Phase 3: Git & GitHub Integration

The validated project was initialized as a Git repository and published to GitHub.

1. Initialized the local Git repository and created the `main` branch.
2. Configured `.gitignore` to exclude local environment files.
3. Staged and committed the project files.
4. Connected the remote GitHub repository.
5. Pushed the initial project commit.
6. Published subsequent deployment-related code changes.

**Repository:** https://github.com/Chinmy2201/Supervised-Learning-Studio

### Phase 4: Render Deployment & Troubleshooting

The GitHub repository was connected to Render through its Web Service deployment workflow.

Initial deployment configuration:
- Python 3 runtime.
- Dependency installation using `requirements.txt`.
- Uvicorn start command using Render's assigned port.
- Free Web Service instance.

**Issue encountered:** The initial build succeeded, but Render timed out while attempting to detect the application port.

**Troubleshooting and resolution:**
1. Examined deployment and runtime logs.
2. Reviewed application startup behavior.
3. Moved baseline model training out of synchronous module import.
4. Scheduled the training operations in a background thread.
5. Re-ran the automated test suite.
6. Committed and pushed the startup optimization to GitHub.
7. Verified the subsequent Render deployment and live application.

### Phase 5: Hugging Face Static Space Creation

Rather than deploying a second backend, a separate Static Space was created.

1. Created a new Hugging Face Space.
2. Selected the Static SDK and Blank template.
3. Configured the Space as public.
4. Created the landing page using `index.html` and `style.css`.
5. Added the project introduction, capabilities and technology stack.
6. Added links to the GitHub repository and Render application.
7. Committed the landing page files to the Space repository.

### Phase 6: End-to-End Deployment Verification

The final deployment was checked across all three platforms.

| Component | Platform | Verification |
|---|---|---|
| Source code | GitHub | Repository accessible |
| Backend | Render | Service live |
| Regression engine | Render | Training verified |
| Classification engine | Render | Training verified |
| Health endpoint | Render | Healthy response |
| Landing page | Hugging Face | Running |
| Application navigation | Hugging Face → Render | Successfully verified |
| Interactive dashboard | Render | Loaded successfully |

### Final Project Links

| Resource | URL |
|---|---|
| GitHub Repository | https://github.com/Chinmy2201/Supervised-Learning-Studio |
| Live Application | https://supervised-learning-studio.onrender.com |
| Hugging Face Landing Page | https://huggingface.co/spaces/chinmyanand-hurukadli/supervised-learning-studio |

### Project Outcome

The project progressed from a locally developed supervised machine-learning application to a publicly accessible deployment using three complementary platforms.

The completed workflow demonstrates practical experience with:

- Modular Python application development.
- FastAPI backend and REST API implementation.
- Scikit-learn model development and evaluation.
- Automated testing and validation.
- Git and GitHub version control.
- Application startup optimization and background execution.
- Cloud backend deployment using Render.
- Static website deployment using Hugging Face Spaces.
- Production health checks and end-to-end verification.

The final architecture keeps the machine-learning application and public landing page separate while connecting them through a straightforward deployment workflow.
