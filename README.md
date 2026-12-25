# power_quant_strategies

Quantitative trading strategies for electricity markets using machine learning, optimization, and statistical modeling.

The main strategy trades the spread between the **day-ahead price** (entry) and the **imbalance price** (exit) in the
German/Luxembourg bidding zone (`DE_LU`). A classifier predicts whether the imbalance price will end up above the
day-ahead price. Its score decides the direction (long above an optimal threshold, short below), and the score's
distance from the threshold sets the bet size. Strategies are judged by PnL, Sharpe ratio, drawdown and classification
metrics in a walk-forward backtest.

## Latest backtest

![Cumulative PnL of the walk-forward backtest in EUR per MW](docs/images/walk_forward_cumulative_pnl.png)

Last run: 25 December 2026. The data ends on 27 November 2025.

This backtest does **not** trade the day-ahead against imbalance spread described above. That needs fresh ENTSO-E data. It
uses the market data stored on the branch `14-add-datacsv` and trades the spread between two day-ahead auctions in 15-minute
steps: EXAA (entry) and EPEX (exit).

| | Run 1 | Run 2 | Run 3 |
|---|---:|---:|---:|
| Total PnL (EUR per MW) | 7,230 | 9,254 | 10,996 |
| PnL per year (EUR per MW) | 5,412 | 6,927 | 8,230 |
| Sharpe ratio (daily, annualised) | 1.37 | 2.23 | 2.24 |
| Maximum drawdown (EUR per MW) | 6,851 | 4,748 | 4,667 |
| Profit factor | 1.06 | 1.09 | 1.10 |
| Win rate | 51.2% | 50.9% | 51.1% |
| ROC AUC (weighted) | 0.514 | 0.521 | 0.522 |
| Break-even cost (EUR per MWh traded) | 0.57 | 0.78 | 0.90 |

- **Setup:** 488 test days (28 July 2024 to 27 November 2025), default `BaseSettings`, three features (day-ahead forecasts of
  solar, onshore and offshore wind). Features and hyperparameters were chosen on 1 January to 27 July 2024.
- **Three runs:** the settings are identical. The results differ because parallel tuning is not reproducible (see below).
- **Before costs:** fees and slippage are not included. The edge is gone if entry and exit together cost more than the
  break-even value.
- **Weak evidence:** the model is only slightly better than chance, and the mean daily PnL of run 1 is not significantly
  different from zero (t = 1.6).
- **Forecast timing is not checked:** the data does not say when the wind and solar forecasts were published. The result only
  holds if they were known before the EXAA auction.
- **Units:** the table and plot are in EUR per MW at an average bet size of one. `evaluate_trading_metrics` adds up
  15-minute rows, so its `pnl` and `max_draw_down` are four times larger on this data.

`sample_weight` was removed from the model features for these runs. The code on `main` still uses it, see the first known issue.

## Known issues

- **`sample_weight` is a model feature.** `fit_xgboost` drops only the target and `preds`, so the model sees
  `|exit − entry|`, which is known only after the trade. On random data with a skewed spread this gives a Sharpe ratio of about 50.
  Do not trust results from `main` until this is fixed.
- **Parallel tuning is not reproducible.** Optuna threads write `preds` into the same DataFrames, so a trial can be scored with
  the predictions of another one.
- **Tuning and backtest use different tree methods.** Trials use `tree_method="exact"`, but it is not part of the returned
  hyperparameters, so the backtest uses XGBoost's default.
- **Python 3.12 and later:** `uv.lock` installs SciPy 1.18.0 there, which breaks `find_best_parametric_distribution_fit`. Use
  Python 3.11.

## Pipeline

```
load data ──► explore ──► select features ──► tune hyperparameters ──► walk-forward backtest ──► evaluate
ENTSO-E,      stationarity,  boruta-like      Optuna + XGBoost          daily re-fit on a          trading +
Open-Meteo    autocorr.,     importance                                 183-day sliding window     classification
              distributions                                                                         metrics, PnL plots
                             └──── selection period: earlier days ───┘  └── backtest period: later days ──┘
```

1. **Load**: `load_data_from_entsoe` (load / wind & solar / generation forecasts, day-ahead and imbalance prices) and
   `load_data_from_open_meteo` (hourly weather forecasts as known two days before delivery, available from 2024).
2. **Target**: `define_target_and_sample_weights` sets `target = exit > entry` and `sample_weight = |exit − entry|`.
3. **Explore**: `check_stationarity` (ADF, KPSS, Phillips-Perron), `check_autocorrelation` (ACF/PACF, Ljung-Box, runs
   test), `find_best_parametric_distribution_fit`.
4. **Feature selection**: `calculate_feature_importance` compares real features with shuffled "fake" copies across
   seeds and time-series folds; `select_features` keeps the Confirmed (and, in defensive mode, Tentative) features.
5. **Tune**: `tune_hyperparameter_xgboost` runs an Optuna search over XGBoost parameters.
6. **Backtest**: `fit_xgboost_walk_forward` trains on a sliding window of days, skips one day and tests on the day after, for every day.
7. **Evaluate**: `find_optimal_threshold_and_maximum_pnl`, `evaluate_trading_metrics`,
   `evaluate_classification_metrics`, `evaluate_trading_plots`.

The `application/mains/` functions run steps 4–7 end to end with the settings in `BaseSettings`.

## No look-ahead

A backtest may only use what was known when the trade was made. These rules are in place, but the `sample_weight` issue above
still breaks the principle:

- **Weather** is the forecast issued 48 hours before each hour, not the weather measured afterwards.
- **Training labels** stop `n_days_gap` days before the test day. The imbalance prices of the day before are not known at
  the day-ahead auction. Raise the gap if your prices are published later.
- **Threshold and bet size** of a test day come from its own training window (`calculate_position`).
- **Features and hyperparameters** are chosen on an earlier period than the backtest (`split_selection_and_backtest`).

Columns and metrics named `threshold_test` and `maximum_pnl_test` are found in hindsight. They are upper bounds, not results.

**Known limit:** ENTSO-E's day-ahead generation, wind and solar forecasts may be published after the day-ahead auction, and
the values can be revised later. The loader returns no publication times. Check this before trusting a backtest that enters at the
day-ahead price.

## Project structure

```
src/power_quant_strategies/
├── application/
│   ├── mains/            # entry points: feature selection, hyperparameter tuning, walk-forward training
│   └── settings/         # BaseSettings (pydantic): column names, split sizes, Optuna and XGBoost settings
├── models/               # ARIMA and LSTM model definitions
└── utils/
    ├── load_data/        # ENTSO-E client and loader, Open-Meteo loader
    ├── explore_data/     # target definition, statistical tests, feature importance
    ├── preprocess_data/  # feature selection, split in selection and backtest period
    ├── fit_model/        # XGBoost fit / tuning / walk forward, spread and threshold helpers
    ├── evaluate_model/   # positions, classification and trading metrics, plots
    └── helper/           # logging, NaN removal, path shortening, CPU count, snake case
docs/images/              # plots shown in this README
tests/unit/               # mirrors src/power_quant_strategies/
```

Results are written under `settings.save_path` in numbered folders: `01_explore_data`, `02_fit_model`,
`03_evaluate_model`.

## Setup

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. `uv sync --python 3.11` creates the virtual environment and installs all dependencies.
3. `uv run pre-commit install` sets up the git hooks (ruff lint and format).
4. ENTSO-E data needs an API key in the environment variable `ENTSOE_API_KEY`
   ([how to get one](https://transparency.entsoe.eu/content/static_content/Static%20content/web%20api/Guide.html#_authentication_and_authorisation)).
   Open-Meteo needs no key.

## Usage

```python
import pandas as pd

from power_quant_strategies.application.mains.main_feature_importance_and_selection import main_feature_importance_and_selection
from power_quant_strategies.application.mains.main_train_walk_forward import main_train_walk_forward
from power_quant_strategies.application.mains.main_tune_hyperparameter import main_tune_hyperparameter
from power_quant_strategies.application.settings.models import BaseSettings
from power_quant_strategies.utils.explore_data.define_target_and_sample_weights import define_target_and_sample_weights
from power_quant_strategies.utils.load_data.load_data_from_entsoe import load_data_from_entsoe
from power_quant_strategies.utils.preprocess_data.split_selection_and_backtest import split_selection_and_backtest

settings = BaseSettings(save_path="results")

data = load_data_from_entsoe(start_date=pd.Timestamp("2025-01-01"), end_date=pd.Timestamp("2026-01-01"))
data = define_target_and_sample_weights(data, column_name_entry=settings.column_name_entry, column_name_exit=settings.column_name_exit)

# choose features and hyperparameters on earlier days than the ones that are tested
data_selection, data_backtest = split_selection_and_backtest(
    data, settings.percentage_selection, settings.n_days_sliding_window, settings.n_days_gap
)
features = main_feature_importance_and_selection(data=data_selection, settings=settings)
columns = features + [settings.column_name_target, "sample_weight"]

hyperparameter = main_tune_hyperparameter(data=data_selection[columns], settings=settings)
main_train_walk_forward(data=data_backtest[columns], settings=settings, hyperparameter=hyperparameter)
```

## Development

```bash
uv run pytest tests/unit                 # unit tests
uv run pytest tests/unit --cov=src/power_quant_strategies --cov-report=term-missing
uvx ruff@0.8.6 check .                   # lint (same version as pre-commit and CI)
uvx ruff@0.8.6 format --check .          # format
```

CI (`.github/workflows/cicd.yml`) runs ruff and the unit tests on every pull request to `main` and posts a coverage
comment.

Conventions: one module per public function (`utils/<area>/<function_name>.py`), reST docstrings with `:param:` for
every argument, ruff line length 200. Branches are named `<issue>-<title>`, and commits `feat #<issue>: <summary>`.

## License

MIT, see [LICENSE](LICENSE).
