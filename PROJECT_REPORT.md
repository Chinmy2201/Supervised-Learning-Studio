# Project Completion Report

## Delivered application

**Supervised Learning Studio — Regression & Classification** is an interactive FastAPI application with five dashboard labs and a command-line runner. The project uses the included `housing_regression.csv` and `loan_classification.csv` datasets, each containing 500 records.

The project is publicly accessible through a three-platform deployment:

- **GitHub:** Source code, version control, documentation, and CI workflow.
- **Render:** FastAPI backend, supervised-learning engines, REST APIs, and interactive dashboard.
- **Hugging Face Spaces:** Static project landing page linking to the Render application.

## Work completed

1. Inspected the supplied application, engines, frontend, CLI, dependencies, and datasets.
2. Corrected the regression workflow so Linear, Ridge, and Lasso use the same train-fitted scaler and estimator for metrics, coefficient reporting, and inference.
3. Put preprocessing inside the cross-validation pipeline so each fold fits its own scaler using only that fold's training observations.
4. Converted regression coefficients to original feature units and normalized displayed standardized coefficients by target standard deviation.
5. Replaced the fixed ±$25k house-price range with an approximate 95% empirical prediction interval calibrated from held-out absolute residuals. The dashboard labels it as a prediction interval, not a confidence interval.
6. Corrected the leakage lab to show scaler-statistic contamination and explain why ordinary least-squares RMSE can remain the same under affine feature scaling.
7. Reworked the polynomial sweep to use separate training, validation, and final test splits. Polynomial degree is selected using validation error, not final test error.
8. Updated logistic regression to use the supported `l1_ratio` configuration for L1/L2 training.
9. Added an automated test suite and platform-neutral local run instructions.
10. Retained a Docker deployment target as an optional container configuration.
11. Added GitHub Actions CI, contribution guidance, and repository-specific GitHub Copilot instructions.
12. Pinned direct runtime dependencies and removed unused plotting dependencies from runtime installation.
13. Published the source repository to GitHub and verified the repository and commits.
14. Deployed the FastAPI application as a Python Web Service on Render.
15. Diagnosed an initial Render port-detection timeout and moved baseline model training from synchronous module import into a background thread triggered during FastAPI startup.
16. Created a separate Hugging Face Static Space with an HTML/CSS landing page and links to the Render application and GitHub repository.
17. Updated project documentation to reflect the actual GitHub + Render + Hugging Face Static architecture.

## Validation performed

| Check | Result |
|---|---|
| `python demo_cli.py --all` | Passed; all six CLI labs completed |
| `python -m unittest discover -s tests -v` | Passed; 7 test methods |
| Python compilation (`compileall`) | Passed |
| JavaScript syntax (`node --check static/js/main.js`) | Passed |
| Frontend DOM reference audit | 79 JS element references checked; 0 missing IDs |
| FastAPI TestClient | Main page, health, overview, JS/CSS assets, and all API lab routes returned HTTP 200 |
| Local Uvicorn health check | HTTP 200; both baseline models loaded |
| Python dependency check | Passed; no broken requirements |
| Render deployment | Live; `/healthz` returned healthy and both model flags were true |
| Hugging Face Static Space | Running; landing page rendered |
| End-to-end navigation | Launch Application link successfully opened the Render dashboard |

## Baseline results from the supplied datasets

- **Housing regression (Linear Regression):** test R² = 0.8930, RMSE = $28.85k, MAE = $22.90k, five-fold CV R² = 0.9075 ± 0.0181.
- **Loan classification (Logistic Regression, L2, threshold 0.50):** accuracy = 94.00%, precision = 0.9333, recall = 0.9655, F1 = 0.9492, ROC-AUC = 0.9914.
- **Stratified split:** test positive-class proportion = 58.40%, compared with the overall proportion of 58.00%.
- **Data leakage lab:** the global scaler uses held-out feature statistics; the train-only scaler does not. Both OLS RMSE values are $27.0489k in this run, illustrating that leakage does not have to produce a worse score for the workflow to be methodologically invalid.
- **Bias-variance sweep:** degree 7 is selected by validation RMSE for the default run; degree 8 shows a higher validation error despite a lower training error.

These are baseline results for the supplied datasets and configured run, not universal performance claims.

## Run locally

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate

python -m pip install -r requirements-dev.txt

# macOS/Linux
./run.sh

# Or any platform
python -m uvicorn app:app --host 127.0.0.1 --port 8170
```

Open `http://127.0.0.1:8170`.

Run tests:

```bash
python -m unittest discover -s tests -v
```

## Production deployment

### GitHub — source repository

The project source, tests, documentation, and CI workflow are maintained in GitHub.

**Repository:** https://github.com/Chinmy2201/Supervised-Learning-Studio

### Render — FastAPI backend

The FastAPI application is deployed as a Python Web Service.

| Setting | Value |
|---|---|
| Runtime | Python 3 |
| Build command | `pip install -r requirements.txt` |
| Start command | `uvicorn app:app --host 0.0.0.0 --port $PORT` |
| Instance | Free tier |
| Health endpoint | `/healthz` |

The initial deployment built successfully but timed out during port detection. Baseline model training was moved to a background thread with `asyncio.to_thread()`, allowing the server to start without waiting for pre-training to finish. A subsequent deployment was verified as healthy, with both baseline model flags true.

**Live application:** https://supervised-learning-studio.onrender.com  
**Health endpoint:** https://supervised-learning-studio.onrender.com/healthz

### Hugging Face — Static landing page

A separate Space was created using the Static SDK. Its `index.html` and `style.css` files provide a responsive public landing page, project overview, technology stack, and links to GitHub and Render.

The Hugging Face Static Space does not run the FastAPI backend or machine-learning engines. The Launch Application link directs visitors to the Render-hosted dashboard.

**Space:** https://huggingface.co/spaces/chinmyanand-hurukadli/supervised-learning-studio

### Deployment architecture

```mermaid
flowchart TD
    A["Local Development<br/>VS Code + Python"] --> B["Testing and Validation"]
    B --> C["GitHub<br/>Source Repository"]
    C --> D["Render<br/>FastAPI + ML Engines + Dashboard"]
    E["Hugging Face<br/>Static Landing Page"] --> F["Launch Application"]
    F --> D
    D --> G["Interactive ML Dashboard"]
```

The Dockerfile remains in the repository for optional container-based deployment. It is not used by the current Render + Hugging Face Static architecture. The project was not converted to Gradio.

## Project journey: from local development to deployment

### Phase 1 — Local development

- Set up the project in Visual Studio Code with Python and a virtual environment.
- Inspected and organized the FastAPI application, ML engines, datasets, frontend, and CLI.
- Prepared dependencies, tests, and project documentation.

### Phase 2 — Testing and validation

- Ran the automated unit and API smoke tests.
- Checked Python compilation, JavaScript syntax, and dependency consistency.
- Exercised the local dashboard and major API routes.
- Confirmed all seven automated test methods passed.

### Phase 3 — GitHub publishing

- Initialized Git and created the `main` branch.
- Configured `.gitignore` and committed the project.
- Connected the GitHub remote and pushed the source.
- Published follow-up commits for deployment and documentation changes.

### Phase 4 — Render deployment and troubleshooting

- Connected the GitHub repository to a Render Python Web Service.
- Configured the dependency build command and Uvicorn start command.
- Investigated the first deployment's port-detection timeout.
- Moved baseline model training into a background thread.
- Re-ran the tests, committed and pushed the fix, and verified the subsequent live service using `/healthz`.

### Phase 5 — Hugging Face Static Space

- Created a public Space using the Static SDK and Blank template.
- Built the landing page using HTML and CSS.
- Added project capabilities, technology stack, GitHub link, and Launch Application link.
- Committed the page files and verified the Space was Running.

### Phase 6 — End-to-end verification

- Verified the GitHub repository and source files.
- Verified the Render application, health endpoint, and trained baseline models.
- Verified the Hugging Face landing page.
- Clicked Launch Application and confirmed that it opened the live Render dashboard.

## Final deployment links

| Resource | Link |
|---|---|
| GitHub Repository | https://github.com/Chinmy2201/Supervised-Learning-Studio |
| Render Application | https://supervised-learning-studio.onrender.com |
| Render Health Check | https://supervised-learning-studio.onrender.com/healthz |
| Hugging Face Static Space | https://huggingface.co/spaces/chinmyanand-hurukadli/supervised-learning-studio |

## Scope and limitations

The reported metrics describe only the supplied datasets and fixed splits. They do not establish that the models are suitable for real estate valuation, lending, underwriting, or other real-world decisions. The house-price interval is an approximate empirical interval, not a formal interval for the mean response. Durbin-Watson is shown with a caveat because random holdout order is not a meaningful time sequence.

Render Free instances may spin down after inactivity, so the first request after an idle period can take longer. Hugging Face hosts only the static landing page; application APIs and model execution remain on Render.

The two CSV files were included in the supplied source archive, but their provenance and redistribution terms were not documented there. Confirm their origin and rights before further public distribution. A license should be selected only when the repository owner has the right to license all included code and data.
