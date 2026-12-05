# FPL Player Points Predictor

A student machine-learning project that predicts a Fantasy Premier League player's
points in a target Gameweek using only information available before that Gameweek
starts. The planned pipeline downloads public historical data, builds leakage-safe
features, compares regression models against a simple baseline, evaluates them
chronologically, and provides a Streamlit backtest viewer. **Work in progress.**
The full specification is in [PROJECT_PLAN.md](PROJECT_PLAN.md) and
[EXECUTION_PLAN.md](EXECUTION_PLAN.md).

## Setup (Windows 11 / PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pytest -q
```

If PowerShell blocks the activation script, allow it for the current session only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Licence

Our code is MIT licensed; see [LICENSE](LICENSE). Raw FPL data is not included in
this repository and remains the property of fantasy.premierleague.com and
understat.com.
