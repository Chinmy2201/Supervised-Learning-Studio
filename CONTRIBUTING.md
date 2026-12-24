# Contributing

Thank you for helping improve Supervised Learning Studio. Changes should preserve the project's educational purpose and keep the examples reproducible.

## Development setup

1. Use Python 3.11 or newer.
2. Create and activate a virtual environment.
3. Install dependencies: `python -m pip install -r requirements-dev.txt`.
4. Run the tests: `python -m unittest discover -s tests -v`.
5. Start the app locally: `python -m uvicorn app:app --host 127.0.0.1 --port 8170`.

## Change workflow

1. Create a focused branch from the default branch, for example `fix/regression-interval` or `docs/hf-deployment`.
2. Make one logical change at a time. Avoid unrelated formatting or large rewrites.
3. Add or update tests for behavior changes and bug fixes.
4. Run the complete test suite and inspect the application in a browser.
5. Update the README when commands, endpoints, dependencies, or deployment behavior change.
6. Open a pull request describing the problem, the change, and the validation performed.

## Modeling and data principles

- Fit learned preprocessing steps on training data only; use scikit-learn Pipelines for cross-validation.
- Do not select hyperparameters using the final test set.
- Keep random seeds explicit where stochastic splitting or modeling is used.
- Report the metric, split, and dataset context; do not present demo metrics as universal performance claims.
- Do not describe the included loan or housing demonstrations as real-world decision systems.
- Preserve dataset column names unless the change includes corresponding updates to the engines, API, frontend, tests, and documentation.

## Pull request checklist

- [ ] The change is limited to the stated purpose.
- [ ] Tests pass locally.
- [ ] New behavior has test coverage.
- [ ] README/API/deployment documentation is current.
- [ ] No credentials, private data, or machine-specific paths are committed.
