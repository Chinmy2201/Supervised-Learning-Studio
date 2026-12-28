# Development & Publishing Guide

This guide explains how to maintain Supervised Learning Studio in VS Code, validate changes, publish source code to GitHub, and maintain the deployed application using Render and Hugging Face Static Spaces. The goal is repository and deployment quality—not an unnecessary portfolio redesign. Keep the current educational scope and avoid unrelated feature additions.

## 1. What is already prepared

- FastAPI application and five interactive dashboard labs.
- CLI demonstration runner.
- Two included CSV datasets.
- Automated `unittest` suite.
- Pinned direct runtime dependencies in `requirements.txt`.
- `requirements-dev.txt` for local development and API tests.
- Dockerfile retained as an optional container deployment configuration.
- GitHub Actions workflow for tests and a Docker image build.
- Repository-specific Copilot guidance in `.github/copilot-instructions.md`.
- Contribution and data-use notes.
- GitHub repository containing the application source.
- Render Web Service hosting the FastAPI application.
- Hugging Face Static Space hosting the public landing page.

## 2. Prerequisites

Install the following on your computer:

1. Python 3.11 or newer.
2. Git.
3. Visual Studio Code.
4. GitHub account and repository access.
5. Hugging Face account if you need to edit the Static Space.
6. Docker Desktop only if you want to test the optional Dockerfile locally.

Do not put GitHub tokens, Hugging Face tokens, passwords, or other credentials in source files, README files, prompts, or commits.

## 3. Open the correct project folder

1. Open VS Code and select **File → Open Folder**.
2. Open the folder named `SupervisedLearning_Studio_Live_Project`—the folder containing `app.py`, `README.md`, `requirements.txt`, `data/`, `static/`, and `supervised_engine/`.
3. Open **Terminal → New Terminal**. The commands below assume PowerShell on Windows.

Do not open only the parent extraction folder; VS Code and its tools need the actual project root.

## 4. Create the local environment and verify the application

Run these commands from the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

If PowerShell blocks activation for this terminal session, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Run the automated tests and static checks:

```powershell
python -m unittest discover -s tests -v
python -m compileall -q app.py demo_cli.py supervised_engine tests
node --check static/js/main.js
python -m pip check
```

Run the CLI demonstration when engine or CLI behavior changes:

```powershell
python demo_cli.py --all
```

Start the web application:

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8170
```

Open `http://127.0.0.1:8170`. Also verify:

- `http://127.0.0.1:8170/healthz`
- `http://127.0.0.1:8170/api/overview`
- `http://127.0.0.1:8170/docs`

Stop the local server with `Ctrl+C`.

## 5. Configure VS Code and GitHub Copilot

1. Open the Extensions view (`Ctrl+Shift+X`).
2. Install **Python**, **Pylance**, **GitHub Copilot**, and **GitHub Copilot Chat** if needed.
3. Sign in to GitHub when prompted.
4. Use Copilot Chat in a planning or agent workflow for coordinated edits, but request a plan before allowing broad changes.
5. Keep `.github/copilot-instructions.md` in the project. It provides the application architecture, commands, modelling constraints, and deployment rules.
6. Review all diffs and proposed terminal commands before accepting them. Do not enable unrestricted automatic command execution for this project.

### First Copilot prompt: read-only repository review

```text
Read .github/copilot-instructions.md and inspect the repository.
Do not modify files or run destructive commands.
Explain the architecture, each dashboard lab, the data flow from the API
into the engines and frontend, the test strategy, and the current deployment
architecture (GitHub + Render + Hugging Face Static Space).
Identify correctness, maintainability, security, and deployment risks.
Separate confirmed defects from optional improvements.
```

Compare findings with the code. Ask Copilot to identify exact files and functions for each claimed issue.

## 6. Use Copilot in small, reviewable tasks

Do not ask Copilot to "improve everything" in one prompt. Use one task per branch or one small change per commit.

### Task A — inspect API contracts

```text
Review app.py request models and API endpoints against the engine functions.
Do not edit yet. List every request field, accepted range or choices,
downstream use, and response keys. Flag invalid input that could cause
an HTTP 500 instead of a 4xx response.
```

### Task B — implement one API correction

```text
Implement only the highest-priority confirmed API validation issue.
Preserve valid request and response behavior. Add or update unittest cases
proving valid inputs still work and invalid inputs return a clear 4xx response.
Do not change the frontend or model algorithms. Run relevant tests and report
the exact files changed and commands executed.
```

### Task C — audit model methodology

```text
Audit the regression, classification, split-validation, and interpretation
engines for train/test contamination, inconsistent preprocessing, incorrect
metric calculations, non-reproducible randomness, and misleading statistical
language. Do not edit files. Cite exact functions and propose reproducible tests.
```

### Task D — make one modelling fix at a time

```text
Fix only this confirmed modelling issue: [paste one issue]. Keep all learned
preprocessing fitted only on training data, keep cross-validation preprocessing
inside a Pipeline, and do not use the final test set for model or threshold
selection. Add a regression test. Do not change unrelated files.
```

### Task E — review deployment configuration

```text
Review the Render Python Web Service configuration, app startup behavior,
health endpoint, requirements.txt, Dockerfile (optional), and Hugging Face
Static landing page. Confirm which files belong to the backend repository
and which belong to the separate Static Space repository. Do not assume
Hugging Face runs the FastAPI backend. Report findings before editing.
```

### After every code change

Run:

```powershell
git diff --check
git status --short
python -m unittest discover -s tests -v
python -m compileall -q app.py demo_cli.py supervised_engine tests
node --check static/js/main.js
python -m pip check
```

For engine or CLI changes, also run `python demo_cli.py --all`. Open the dashboard and manually exercise the affected lab. Read the entire diff; passing tests do not guarantee that the UI or statistical interpretation is correct.

## 7. Git workflow: branches, commits, and review

Use a branch for each logical change:

```powershell
git switch -c fix/api-validation
```

After tests pass, inspect and commit only the intended files:

```powershell
git status
git diff --check
git diff
git add app.py tests/test_project.py
git commit -m "Validate API model and domain inputs"
```

Use clear commit messages, for example:

- `fix: validate unsupported model options`
- `test: cover invalid API payloads`
- `docs: update deployment journey`
- `build: update runtime dependencies`

Push backend and documentation changes to GitHub:

```powershell
git push -u origin main
```

Do not commit `.venv/`, `__pycache__/`, `.env` files, tokens, local logs, or editor-generated temporary files. The supplied `.gitignore` excludes common generated files.

## 8. Publish and maintain the production deployment

The production setup uses separate repositories/workflows for the backend source and the Hugging Face Static landing page.

### 8.1 GitHub — source repository

Repository: https://github.com/Chinmy2201/Supervised-Learning-Studio

1. Make backend, engine, test, or main project documentation changes in the GitHub repository.
2. Run the local validation commands before committing.
3. Commit and push the tested changes to the configured branch (`main`).
4. Confirm the new commit appears in GitHub.
5. Check the GitHub Actions workflow for test/build status.

### 8.2 Render — FastAPI backend

Live application: https://supervised-learning-studio.onrender.com

The existing GitHub repository is connected to a Render Python Web Service.

| Setting | Value |
|---|---|
| Service type | Web Service |
| Runtime | Python 3 |
| Branch | `main` |
| Root directory | Blank / repository root |
| Build command | `pip install -r requirements.txt` |
| Start command | `uvicorn app:app --host 0.0.0.0 --port $PORT` |
| Instance | Free tier |

When a backend change is pushed:

1. Open the Render dashboard and select `supervised-learning-studio`.
2. Confirm the deployment corresponds to the latest GitHub commit.
3. Review build and runtime logs.
4. Wait for Render to report the service as **Live**.
5. Open `https://supervised-learning-studio.onrender.com/healthz`.
6. Confirm the service reports healthy and both baseline models eventually report trained.
7. Open the dashboard and exercise the affected functionality.

**Startup behavior:** Baseline regression and classification models are trained in a background thread triggered by the FastAPI startup event. A health response may briefly show model flags as false while this work completes; retry after a short wait before treating that as a failure.

Render supplies the `PORT` environment variable. Do not hardcode a port in the Render start command or add a manual PORT variable unless the platform configuration specifically requires it.

Render Free instances may spin down after inactivity, so the first request after idle time can take longer.

### 8.3 Hugging Face — Static landing page

Public Space: https://huggingface.co/spaces/chinmyanand-hurukadli/supervised-learning-studio

The Hugging Face Space uses the **Static SDK**. It hosts the project landing page, not the Python application.

Its key files are:

- `index.html` — page structure and content.
- `style.css` — responsive visual styling.
- `README.md` — Space metadata and description.
- `.gitattributes` — Git file handling.

When updating the landing page:

1. Open the Hugging Face Space and select **Files**.
2. Edit `index.html` or `style.css` as needed.
3. Commit changes directly to the Space's `main` branch, or use a pull request if collaborating.
4. Wait for the Space to rebuild and show **Running**.
5. Open the Space's App page and verify the layout.
6. Test **Launch Application** to confirm it opens the Render application.
7. Test the GitHub link.

The Hugging Face Static Space is a separate repository from the GitHub backend repository. A push to the GitHub repository does not automatically update the Static Space files unless a separate synchronization workflow is explicitly configured.

### 8.4 Deployment architecture

```mermaid
flowchart TD
    A["Local Development<br/>VS Code + Python"] --> B["Tests and Validation"]
    B --> C["GitHub<br/>Backend Source Repository"]
    C --> D["Render<br/>FastAPI + ML Engines + Dashboard"]
    E["Hugging Face<br/>Static Landing Page"] --> F["Launch Application"]
    F --> D
    D --> G["Interactive ML Dashboard"]
```

The Dockerfile remains available for optional container-based deployment, but it is not used by the current Render + Hugging Face Static setup. No Gradio conversion is part of this architecture.

## 9. Verify the live deployment

### Render verification

1. Open the Render application.
2. Check `/healthz` for a healthy response.
3. Confirm both baseline model flags become true after initialization.
4. Open the dashboard and test regression, classification, prediction, split/leakage, and interpretation features.
5. Review Render logs if the service fails to start or returns errors.

### Hugging Face verification

1. Open the public Space.
2. Confirm the Space state is **Running**.
3. Verify the landing page heading, feature cards, technology stack, and responsive layout.
4. Click **Launch Application** and confirm it opens Render.
5. Click the GitHub link and confirm it opens the source repository.

### GitHub verification

1. Confirm the latest commit is on the expected branch.
2. Review GitHub Actions results.
3. Check that README and supporting documentation describe the current architecture.
4. Confirm no credentials, local environment files, or unintended generated files were committed.

## 10. Maintain GitHub and Hugging Face separately

The backend repository and Static Space are separate Git repositories. Maintain them independently:

- Push Python, engine, API, tests, and backend documentation changes to GitHub.
- Commit landing page HTML/CSS and Space metadata changes to the Hugging Face Space repository.
- When a Render URL or project link changes, update the relevant landing page link and verify it.
- When deployment architecture changes, update README, this guide, CONTRIBUTING.md, and PROJECT_REPORT.md as appropriate.
- Do not assume a GitHub push synchronizes the Hugging Face Static Space.

## 11. Final release checklist

- [ ] Local environment installs from `requirements-dev.txt`.
- [ ] All unit/API tests pass.
- [ ] Python compilation and JavaScript syntax checks pass.
- [ ] CLI demo completes when relevant.
- [ ] GitHub Actions checks pass.
- [ ] Latest intended source commit is present on GitHub.
- [ ] Render deployment corresponds to the intended commit and reports Live.
- [ ] Render `/healthz` reports healthy and both models finish initialization.
- [ ] Dashboard and major labs work on the deployed Render application.
- [ ] Hugging Face Static Space reports Running.
- [ ] Landing page links to the correct Render application and GitHub repository.
- [ ] No credentials, private data, or local environment files are committed.
- [ ] Dataset provenance and redistribution rights are understood before public release.
- [ ] A license is selected only when you have the right to license all included code and data.

## 12. Important scope and data note

The two CSV files were supplied inside the source archive, but their provenance and redistribution terms were not documented there. Do not assume the datasets are public, synthetic, or cleared for redistribution. Confirm their origin and rights before public release. The dashboard outputs are educational demonstrations, not tools for real lending, underwriting, or property valuation.
