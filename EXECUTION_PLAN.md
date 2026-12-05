# EXECUTION_PLAN.md — FPL Player Points Predictor

Read PROJECT_PLAN.md first. Nothing below has been executed yet. Every phase ends with a **checkpoint** where the student reviews real output before the next phase starts. OpenCode must not start phase N+1 until phase N's acceptance criteria pass.

Global rules (apply to every phase)
- Inspect the repo (`git status`, file listing) before changing anything; preserve working code; no unrelated rewrites.
- Report exactly which files changed and which commands ran, with their real output summary.
- Never write metrics, dataset sizes or "tests pass" into any document unless produced by a command actually run in that phase.
- No secrets, no passwords/tokens in files or chat. Paths are relative to the repo root. Windows 11 + PowerShell + Python 3.12, CPU only.
- Commit at the end of each phase with a clear message.

| Phase | Depends on | Creates / modifies | Main output |
|---|---|---|---|
| 1 Setup | – | tree, .gitignore, requirements*.txt, README stub, LICENSE, tests/test_smoke.py | repo + venv + git |
| 2 Data | 1 | config.py, download_data.py, prepare_data.py, results/data_audit.md | `data/processed/player_gw.csv` |
| 3 Features | 2 | features.py, tests/test_features.py | `data/processed/model_table.csv` |
| 4 Training | 3 | train_models.py, models/*.joblib, results/best_params.json | 5 fitted predictors |
| 5 Evaluation | 4 | evaluate_models.py, results/metrics.csv, results/figures/*.png | tables + figures |
| 6 App | 5 | predict_players.py, app.py | working Streamlit |
| 7 Testing | 6 | tests/*, bug fixes | green `pytest` |
| 8 Docs/GitHub | 7 | README.md, docs, requirements.txt (final pins) | public repo |

## Phase 1 — Repository and environment
Tasks: check `git --version`, `gh --version`, `gh auth status`; create folder tree from PROJECT_PLAN §8; `git init`; `.gitignore` (`.venv/`, `__pycache__/`, `.pytest_cache/`, `data/raw/`, `models/`, `*.joblib`, `.ipynb_checkpoints/`, `.env`, `.streamlit/secrets.toml`, `*.log`); `requirements.txt` with unpinned top-level names (pandas, numpy, scikit-learn, matplotlib, streamlit, joblib, pytest, requests) — exact pins are written in Phase 8 from the environment that actually ran; MIT `LICENSE` (copyright holder = placeholder the student fills); smoke test that imports the libraries.
Acceptance: venv created with Python 3.12; `pip install -r requirements.txt` succeeds; `pytest` passes the smoke test; `git log` shows one commit; `.venv` not tracked.
Checkpoint A0: student confirms licence holder name and repo name.

## Phase 2 — Data inspection and preparation
Tasks: `config.py` (seasons list, pinned commit SHA fetched via `git ls-remote https://github.com/vaastav/Fantasy-Premier-League HEAD` and recorded, seed=42, split definition); `download_data.py` (files per season: `gws/merged_gw.csv`, `players_raw.csv`, `fixtures.csv`, `teams.csv`; try utf-8 then latin-1; MANIFEST.json with URL/SHA/date/SHA-256; clear error + manual-download instructions if a file is missing); audit script writing `results/data_audit.md` with, per season: files found, rows, GW range, columns present/missing, duplicate `(element, fixture)` rows, null counts, position values, DGW/blank counts, whether `players_raw` has `code`, whether `value` changes within GW; `prepare_data.py` per PROJECT_PLAN §4 steps 1–3.
Acceptance: audit file exists and every number in it comes from code; seasons actually usable are listed; `player_gw.csv` has unique `(player_code, season, round)`; DGW rows have summed points; no `xP` column carried forward.
Checkpoint A: student reads `data_audit.md`, approves final seasons and split (D2).

## Phase 3 — Feature engineering and leakage checks
Tasks: `features.py` implements PROJECT_PLAN §5 (shift-then-roll at GW level, cross-season continuity, missing handling, `n_prior_gws`); builds `model_table.csv` with `split` column (train/val/test) from config; tests: (a) changing target-GW `total_points`/`minutes` of one row never changes that row's features; (b) first-ever row has NaN features and `n_prior_gws=0`; (c) DGW second fixture does not leak into first; (d) split dates strictly increasing train<val<test; (e) feature list contains no banned column.
Acceptance: all leakage tests pass; report of missing-value rates per feature and per split written to `results/feature_report.md`.
Checkpoint B1: student can explain, in own words, what `shift(1)` protects against.

## Phase 4 — Model training
Tasks: sklearn `Pipeline`s for the 4 models (+ baseline class with `fit/predict`); tiny grids from PROJECT_PLAN §6 scored by validation MAE; refit on train+val; save with joblib to `models/`; write `results/best_params.json` and a training log (rows, time).
Acceptance: `python -m src.train_models` runs on CPU in a few minutes without error; five artifacts load and predict; same feature columns across models.
Checkpoint B: student reviews chosen params and understands each model's role.

## Phase 5 — Evaluation and visualisations
Tasks: `evaluate_models.py` computes MAE/RMSE/R² (overall + by position) on test; selection metrics per PROJECT_PLAN §7 (eligible and unfiltered); writes `results/metrics.csv`, `results/selection_metrics.csv`, per-GW file; figures: predicted-vs-actual, model comparison, top-10 per GW, error by position. Evaluate the validation set too (clearly labelled) but never tune on test.
Acceptance: metrics.csv has 5 rows (4 models + baseline) with evaluation period and sample size columns; figures saved; script is deterministic (second run identical).
Checkpoint C1: student reviews honest findings (including if baseline wins).

## Phase 6 — Streamlit app
Tasks: `predict_players.py` (load model, return ranked frame for a season/GW); `app.py` per PROJECT_PLAN §9; backtest mode only unless a prospective file exists.
Acceptance: `streamlit run app.py` opens locally; mode banner visible; GW/model/position/price filters work; empty filter result shows a message, not a traceback; missing model file shows setup instructions; disclaimer visible.
Checkpoint C: student demos the app to themselves using the script below.

## Phase 7 — Automated testing and bug fixing
Tasks: add tests for metrics (hand-computed small example), baseline fallback, ranking function, filters, model load/predict shape, `AppTest` smoke (if streamlit.testing available); fix bugs found; no feature creep.
Acceptance: `pytest -q` all green; fresh-clone run (below) works.

## Phase 8 — Documentation and GitHub readiness
Tasks: README per brief (overview, architecture, data provenance + licence note + citation, PowerShell setup, pipeline commands, methodology, **actual** results pasted from `results/`, screenshots taken by student, limitations, tests); final pinned `requirements.txt` (`pip freeze` filtered to top-level + versions that ran); secret/size scan (`git ls-files`, search for `token|password|api_key`, files > 5 MB); publication.
Publication procedure: if `gh auth status` succeeds → `gh repo create fpl-player-points-predictor --public --source=. --remote=origin --push`. If not → student runs `gh auth login` (browser/device flow; no token pasted anywhere) and repeats; or creates an empty public repo on github.com and runs `git remote add origin <URL>` then `git push -u origin main`. OpenCode must only say "pushed" after `git ls-remote origin` shows the commit.
Acceptance: README commands verified from a fresh clone; no secrets; repo public.

## Verification checklist (PowerShell, Windows 11)
| Stage | Command | Expected |
|---|---|---|
| Env | `py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1; python --version` | `Python 3.12.x` (if scripts are blocked: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`) |
| Install | `pip install -r requirements.txt` | no errors |
| Data | `python -m src.download_data` | files per season + `MANIFEST.json` |
| Prepare | `python -m src.prepare_data` | `data/processed/player_gw.csv`; audit file |
| Features | `python -m src.features` then `pytest tests/test_features.py -q` | leakage tests pass |
| Train | `python -m src.train_models` | 5 files in `models/` |
| Evaluate | `python -m src.evaluate_models` | `results/metrics.csv`, figures |
| App | `streamlit run app.py` | browser at localhost:8501 |
| Tests | `pytest -q` | all pass |
| Fresh clone | `git clone <url> C:\temp\fpl_check; cd C:\temp\fpl_check` then repeat README | works with no edits |
| Hygiene | `git ls-files` and `git status` | no `.venv`, caches, raw data, secrets |

## Final demonstration script (5–7 min)
1. (30 s) Problem + the honest framing: noisy target, baseline comparison.
2. (60 s) Pipeline diagram / repo structure; show `features.py` and say how leakage is prevented (shift, chronological split).
3. (60 s) `results/metrics.csv` and model-comparison figure — state which model won and by how much, including if it is small.
4. (60 s) Predicted-vs-actual figure and per-position error; one limitation (2025-26 rule change).
5. (90 s) App: backtest banner → choose a test GW → filter MID £6–9m → ranked table → open a player → compare predicted vs actual → switch model.
6. (30 s) Show the "estimates, not guaranteed" note; mention prospective mode status.
7. (30 s) Run `pytest -q` live; show GitHub README.
Expected questions to rehearse: why chronological split? why drop `xP`? why does RF/HGB beat/lose to linear? what does R² mean here? how are new players handled?
