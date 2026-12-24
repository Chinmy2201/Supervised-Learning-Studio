# Project Completion Report

## Delivered application

**Supervised Learning Studio — Regression & Classification** is an interactive FastAPI application with five dashboard tabs and a command-line runner. The project uses the two included CSV files (`housing_regression.csv` and `loan_classification.csv`), each containing 500 records.

## Work completed

1. Extracted the supplied archive and inspected its app, engines, frontend, CLI, dependencies, and datasets.
2. Corrected the regression workflow so Linear, Ridge, and Lasso all use the same train-fitted scaler and estimator for metrics, coefficient reporting, and inference.
3. Put preprocessing inside the cross-validation pipeline so each fold fits its own scaler using only that fold's training observations.
4. Converted regression coefficients back to original feature units and normalized the displayed standardized coefficients by the target standard deviation.
5. Replaced the fixed ±$25k house-price range with an approximate 95% empirical prediction interval calibrated from held-out absolute residuals. The dashboard now labels it as a prediction interval, not a confidence interval.
6. Corrected the leakage lab to show scaler-statistic contamination and explain why ordinary least-squares RMSE can remain the same under affine feature scaling.
7. Reworked the polynomial sweep to use separate training, validation, and final test splits. Polynomial degree is selected using validation error, not the final test error.
8. Updated logistic regression to use the supported `l1_ratio` configuration for L1/L2 training.
9. Added an automated test suite and platform-neutral local run instructions.
10. Added a Docker deployment target and Hugging Face Space metadata for the FastAPI dashboard.
11. Added GitHub Actions CI, contribution guidance, and repository-specific GitHub Copilot instructions.
12. Pinned direct runtime dependencies and removed unused plotting dependencies from the runtime installation.

## Validation performed

| Check | Result |
|---|---|
| `python demo_cli.py --all` | Passed; all six CLI labs completed |
| `python -m unittest discover -s tests -v` | Passed; 7 test methods |
| Python compilation (`compileall`) | Passed |
| JavaScript syntax (`node --check static/js/main.js`) | Passed |
| Frontend DOM reference audit | 79 JS element references checked; 0 missing IDs |
| FastAPI TestClient | Main page, health, overview, JS/CSS assets, and all API lab routes returned HTTP 200 |
| Live Uvicorn health check | HTTP 200; both baseline models loaded |
| Docker/Hugging Face configuration | Dockerfile targets `0.0.0.0:7860`; Space metadata declares `sdk: docker` and `app_port: 7860` |
| GitHub CI configuration | Workflow runs Python tests on Python 3.11, 3.12, and 3.13 |

## Baseline results from the supplied datasets

- **Housing regression (Linear Regression):** test R² = 0.8930, RMSE = $28.85k, MAE = $22.90k, five-fold CV R² = 0.9075 ± 0.0181.
- **Loan classification (Logistic Regression, L2, threshold 0.50):** accuracy = 94.00%, precision = 0.9333, recall = 0.9655, F1 = 0.9492, ROC-AUC = 0.9914.
- **Stratified split:** test positive-class proportion = 58.40%, compared with the overall proportion of 58.00%.
- **Data leakage lab:** the global scaler uses held-out feature statistics; the train-only scaler does not. Both OLS RMSE values are $27.0489k in this run, illustrating that leakage does not have to produce a worse score for the workflow to be methodologically invalid.
- **Bias-variance sweep:** degree 7 is selected by validation RMSE for the default run; degree 8 shows a higher validation error despite a lower training error.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-dev.txt

# macOS/Linux
./run.sh

# Or any platform
python -m uvicorn app:app --host 127.0.0.1 --port 8170
```

Open `http://127.0.0.1:8170`.

## Scope and limitations

The reported metrics describe only the supplied datasets and fixed splits. They do not establish that the models are suitable for real estate valuation, lending, underwriting, or other real-world decisions. The house-price interval is an approximate empirical interval, not a formal interval for the mean response. Durbin-Watson is shown with a caveat because random holdout order is not a meaningful time sequence.


## Repository publishing notes

The repository is prepared for GitHub and Hugging Face Docker Spaces, but it has not been pushed to either service. The repository owner must create the remote repositories and choose a license before public distribution. A local Docker build was not run in this environment because Docker CLI is not installed; the GitHub Actions workflow is configured to build the image after push. The datasets are included as provided; their provenance is not documented in the source archive.
