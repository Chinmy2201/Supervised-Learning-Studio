# Development & Publishing Guide

This guide explains how to maintain this repository in VS Code with GitHub Copilot, publish it to GitHub, and deploy the existing FastAPI dashboard as a Hugging Face Docker Space. The goal is repository and deployment quality—not a portfolio redesign. Keep the current educational scope and avoid unnecessary feature additions.

## 1. What is already prepared

- FastAPI application and five interactive dashboard labs.
- CLI demonstration runner.
- Two included CSV datasets.
- Automated `unittest` suite.
- Pinned direct runtime dependencies in `requirements.txt`.
- `requirements-dev.txt` for local API tests.
- `Dockerfile` configured for Hugging Face Spaces on port `7860`.
- Hugging Face Space YAML metadata at the top of `README.md`.
- GitHub Actions workflow for tests and a Docker image build.
- Repository-specific Copilot guidance in `.github/copilot-instructions.md`.
- Contribution and data-use notes.

## 2. Prerequisites

Install the following on your computer:

1. Python 3.11 or newer.
2. Git.
3. Visual Studio Code.
4. GitHub Copilot and GitHub Copilot Chat extensions, with your GitHub account signed in.
5. A GitHub account.
6. A Hugging Face account with permission to create and push to a Docker Space.
7. Docker Desktop only if you want to build and run the container locally. GitHub Actions also builds the image after you push the repository.

Do not put GitHub tokens, Hugging Face tokens, passwords, or other credentials in source files, README files, prompts, or commits.

## 3. Extract and open the correct folder

1. Extract the ZIP archive.
2. In VS Code, select **File → Open Folder**.
3. Open the folder named `SupervisedLearning_Studio_Live_Project`—the folder containing `app.py`, `README.md`, `requirements.txt`, `data/`, `static/`, and `supervised_engine/`.
4. Open **Terminal → New Terminal**. The commands below assume PowerShell on Windows.

Do not open only the parent extraction folder; VS Code and Copilot need the actual project root.

## 4. Create the local environment and verify the baseline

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

Run the automated tests and CLI demo:

```powershell
python -m unittest discover -s tests -v
python -m compileall -q app.py demo_cli.py supervised_engine tests
node --check static/js/main.js
python demo_cli.py --all
```

Start the web app:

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
2. Install **Python**, **Pylance**, **GitHub Copilot**, and **GitHub Copilot Chat**.
3. Sign in to GitHub when prompted.
4. Open Copilot Chat. Choose **Agent** mode for tasks that require coordinated edits across files. If your VS Code version exposes a planning mode, use it first for larger changes; otherwise ask Copilot to produce a plan without editing.
5. Keep `.github/copilot-instructions.md` in the project. It provides Copilot with the app architecture, commands, modelling constraints, and deployment rules.
6. Review all diffs and proposed terminal commands before accepting them. Do not enable unrestricted automatic command execution for this project.

### First Copilot prompt: read-only repository review

Paste this into Copilot Chat before asking it to edit anything:

```text
Read .github/copilot-instructions.md and inspect the entire repository.
Do not modify files or run destructive commands.
Explain the architecture, each dashboard lab, the data flow from the API
into the engines and frontend, the test strategy, and the local/Docker run
commands. Identify correctness, maintainability, security, and deployment
risks. Separate confirmed defects from optional improvements. Do not propose
portfolio features, personal branding, or a visual redesign.
```

Compare Copilot's findings with the code. Ask it to point to exact files and functions for each claimed issue.

## 6. Use Copilot in small, reviewable tasks

Do not ask Copilot to "improve everything" in one prompt. Use one task per branch or one small change per commit.

### Task A — inspect API contracts

```text
Review app.py request models and API endpoints against the engine functions.
Do not edit yet. List every request field, its accepted range or choices,
its downstream use, and the response keys returned by the endpoint. Flag
any invalid input that could cause an HTTP 500 instead of a 4xx response.
```

### Task B — implement one API correction

```text
Implement only the highest-priority confirmed API validation issue from the
previous review. Preserve valid request and response behavior. Add or update
unittest cases proving valid inputs still work and invalid inputs return a
clear 4xx response. Do not change the frontend or model algorithms. Run the
relevant tests and report the exact files changed and commands executed.
```

### Task C — audit model methodology

```text
Audit the regression, classification, split-validation, and interpretation
engines for train/test contamination, inconsistent preprocessing, incorrect
metric calculations, non-reproducible randomness, and misleading statistical
language. Do not edit files. For each issue, cite the exact function and
explain a reproducible test that would detect it.
```

### Task D — make one modelling fix at a time

```text
Fix only this confirmed modelling issue: [paste one issue]. Keep all learned
preprocessing fitted only on training data, keep cross-validation preprocessing
inside a Pipeline, and do not use the final test set for model or threshold
selection. Add a regression test for the fix. Do not change unrelated files.
```

### Task E — review deployment packaging

```text
Review Dockerfile, .dockerignore, README Space metadata, and the app startup
command for Hugging Face Docker Spaces. Verify the process listens on
0.0.0.0 and the configured Space port, that all required files are in the
image, that the app can run as a non-root user, and that no credentials are
required. Do not edit until you provide a checklist of findings.
```

### After every Copilot change

Run:

```powershell
git diff --check
git status --short
python -m unittest discover -s tests -v
python -m compileall -q app.py demo_cli.py supervised_engine tests
node --check static/js/main.js
```

For engine or CLI changes, also run `python demo_cli.py --all`. Open the dashboard and manually exercise the affected lab. Read the entire diff; a passing test suite does not guarantee the UI or the statistical interpretation is correct.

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

Use clear commit messages such as:

- `fix: validate unsupported model options`
- `test: cover invalid API payloads`
- `docs: clarify Docker Space deployment`
- `build: pin runtime dependencies`

Do not commit `.venv/`, `__pycache__/`, `.env` files, tokens, local logs, or editor-generated temporary files. The supplied `.gitignore` excludes common generated files.

## 8. Publish the source to GitHub and the app to Hugging Face

The simplest way to maintain one working copy with two remotes is to use the newly created Hugging Face Space clone as the initial Git repository, then add GitHub as a second remote. This avoids unrelated-history conflicts with the starter README generated by Hugging Face.

### 8.1 Create the GitHub repository

1. On GitHub, choose **New repository**.
2. Use a repository name such as `supervised-learning-studio`.
3. Choose Public only when you are ready for the source and included datasets to be visible.
4. Do **not** initialize it with a README, `.gitignore`, or license. This guide will push the existing project contents.
5. Copy the repository's HTTPS URL.

### 8.2 Create the Hugging Face Space

**Check the current plan requirement before creating it:** Hugging Face currently documents that Docker Spaces run on compute and require a paid plan for personal accounts. The free personal allowance described in the documentation is for up to two Gradio Spaces on ZeroGPU, not this custom FastAPI Docker app. If you do not have Docker Space access, do not assume this app can be hosted as a Docker Space for free; either use an eligible paid plan or choose a different host. Converting this existing interface to Gradio would be a separate UI migration.

1. On Hugging Face, select **New Space**.
2. Choose a Space name, such as `supervised-learning-studio`.
3. Choose **Docker** as the SDK. This project is a FastAPI + HTML/JavaScript application, not a Gradio or Streamlit app.
4. Choose visibility and hardware based on your intended access and current account allowance.
5. Create the Space and copy its Git URL, which has this form:

```text
https://huggingface.co/spaces/<HF_USERNAME>/<SPACE_NAME>
```

### 8.3 Clone the Space and copy the prepared project into it

In a parent folder where you keep Git repositories, run:

```powershell
git clone https://huggingface.co/spaces/<HF_USERNAME>/<SPACE_NAME> supervised-learning-studio-publish
cd supervised-learning-studio-publish
git remote rename origin hf
```

Copy the contents of the extracted `SupervisedLearning_Studio_Live_Project` folder into this cloned folder, replacing the starter README when prompted. Do **not** copy a `.git` directory, `.venv`, or `__pycache__` directories. Keep the `.git` directory created by the Hugging Face clone.

The root of the cloned repository must contain at least:

```text
README.md
Dockerfile
.dockerignore
requirements.txt
app.py
data/
static/
supervised_engine/
templates/
tests/
.github/workflows/ci.yml
```

The root README must retain the YAML front matter with `sdk: docker` and `app_port: 7860`.

### 8.4 Commit and push to Hugging Face

```powershell
git status
git add .
git diff --cached --check
git commit -m "Add supervised learning studio Docker Space"
git push -u hf main
```

If Git asks for Hugging Face credentials, authenticate using the supported sign-in flow or a Hugging Face access token with write permission. Enter credentials only into the credential prompt; never paste them into source code or the Git remote URL.

### 8.5 Add GitHub as the second remote

```powershell
git remote add github https://github.com/<GITHUB_USERNAME>/<REPOSITORY_NAME>.git
git push -u github main
git remote -v
```

You should now see both `hf` and `github` remotes. The same commit history is present in both repositories.

## 9. Verify the Hugging Face deployment

1. Open the Space page and inspect the **Build logs**. Resolve dependency or Docker build failures first.
2. When the Space starts, inspect the **Container logs** for startup errors.
3. Open the Space application and exercise each dashboard tab.
4. Verify the health endpoint by opening the Space app URL followed by `/healthz`.
5. Verify the API schema at the Space app URL followed by `/docs`.
6. Exercise regression training, classification training and threshold tuning, split/leakage analysis, prediction, VIF, and partial-dependence endpoints.
7. Confirm the browser's developer console has no missing asset or JavaScript errors.

If a deployment fails, reproduce it locally with Docker Desktop where available:

```powershell
docker build -t supervised-learning-studio:local .
docker run --rm -p 7860:7860 supervised-learning-studio:local
```

Then check `http://localhost:7860/healthz` and `http://localhost:7860/docs`.

## 10. Keep GitHub and Hugging Face in sync

After making and testing a change on `main`, push the same branch to both remotes:

```powershell
git push github main
git push hf main
```

A push to GitHub triggers the GitHub Actions workflow. A push to the Hugging Face Space repository triggers a Space rebuild and restart. If you work on feature branches, merge the tested change into `main` first, then push `main` to both remotes.

## 11. Final release checklist

- [ ] Local environment installs from `requirements-dev.txt`.
- [ ] All unit/API tests pass.
- [ ] Python compilation and JavaScript syntax checks pass.
- [ ] CLI demo completes.
- [ ] GitHub Actions test jobs pass on the configured Python versions.
- [ ] GitHub Actions Docker image build passes.
- [ ] Hugging Face Space build and runtime logs are clean.
- [ ] Dashboard, `/healthz`, and `/docs` work on the deployed Space.
- [ ] No credentials, private data, or local environment files are committed.
- [ ] Dataset provenance and redistribution rights are understood before public release.
- [ ] A license is selected only when you have the right to license all included code and data.

## 12. Important scope and data note

The two CSV files were supplied inside the source archive, but their provenance and redistribution terms were not documented there. Do not assume the datasets are public, synthetic, or cleared for redistribution. Confirm their origin and rights before making the repository public. The dashboard outputs are educational demonstrations, not tools for real lending, underwriting, or property valuation.
