# Contributing

Thank you for helping improve Supervised Learning Studio. Changes should preserve the project's educational purpose, keep examples reproducible, and maintain the documented GitHub + Render + Hugging Face Static deployment architecture.

## Development setup

1. Use Python 3.11 or newer.
2. Create and activate a virtual environment.
3. Install dependencies: `python -m pip install -r requirements-dev.txt`.
4. Run the tests: `python -m unittest discover -s tests -v`.
5. Start the app locally: `python -m uvicorn app:app --host 127.0.0.1 --port 8170`.
6. Open `http://127.0.0.1:8170` and verify the affected dashboard lab.

## Change workflow

1. Create a focused branch from the default branch, for example `fix/regression-interval` or `docs/deployment-guide`.
2. Make one logical change at a time. Avoid unrelated formatting or large rewrites.
3. Add or update tests for behavior changes and bug fixes.
4. Run the complete test suite and inspect the application in a browser.
5. Update the README and relevant guides when commands, endpoints, dependencies, or deployment behavior change.
6. For backend changes, verify the Render deployment after the GitHub update is deployed.
7. For landing-page changes, update the separate Hugging Face Static Space repository and verify the public Space.
8. Open a pull request describing the problem, the change, and the validation performed.

## Modeling and data principles

- Fit learned preprocessing steps on training data only; use scikit-learn Pipelines for cross-validation.
- Do not select hyperparameters using the final test set.
- Keep random seeds explicit where stochastic splitting or modeling is used.
- Report the metric, split, and dataset context; do not present demo metrics as universal performance claims.
- Do not describe the included loan or housing demonstrations as real-world decision systems.
- Preserve dataset column names unless the change includes corresponding updates to the engines, API, frontend, tests, and documentation.
- Do not claim that the included datasets are public, synthetic, or cleared for redistribution unless their provenance and rights have been verified.

## Deployment architecture

The deployed project uses three platforms with separate responsibilities:

- **GitHub:** Source code, version history, documentation, and CI workflow.
- **Render:** Python Web Service running the FastAPI application, ML engines, APIs, and interactive dashboard.
- **Hugging Face Spaces:** Static landing page built with HTML and CSS; its Launch Application link opens the Render app.

The Hugging Face Static Space does not host the Python backend. The repository Dockerfile is retained as an optional container configuration and is not used by the current deployment.

## Pull request checklist

- [ ] The change is limited to the stated purpose.
- [ ] Tests pass locally.
- [ ] New behavior has test coverage.
- [ ] README/API/deployment documentation is current.
- [ ] Render deployment is verified when backend behavior changes.
- [ ] Hugging Face Static Space is verified when landing-page files change.
- [ ] No credentials, private data, or machine-specific paths are committed.
