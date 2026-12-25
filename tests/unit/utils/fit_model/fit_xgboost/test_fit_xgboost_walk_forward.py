import numpy as np
import pandas as pd
import pytest

from power_quant_strategies.utils.fit_model.fit_xgboost import fit_xgboost_walk_forward as module


@pytest.fixture
def daily_data() -> pd.DataFrame:
    """Return 8 days of hourly data whose target follows feature_a."""
    rng = np.random.default_rng(0)
    index = pd.date_range("2026-01-01", periods=8 * 24, freq="h")
    feature = rng.normal(size=len(index))
    return pd.DataFrame(
        {"feature_a": feature, "target": (feature > 0).astype(int), "sample_weight": rng.uniform(1, 5, len(index))},
        index=index,
    )


def test_every_day_after_the_window_is_tested_once(daily_data, tmp_path, monkeypatch):
    monkeypatch.setattr(module, "get_usable_cpu_count", lambda: 1)
    for folder in ("02_fit_model", "03_evaluate_model"):
        (tmp_path / folder).mkdir()

    result = module.fit_xgboost_walk_forward(
        data=daily_data.sample(frac=1, random_state=0),  # must be sorted by the function itself
        column_name_target="target",
        hyperparameter={"max_depth": 2},
        n_days_sliding_window=5,
        n_estimators=5,
        save_path=str(tmp_path),
    )
    data_test_all, threshold_all, maximum_pnl_all = result[:3]

    # days 7 and 8 are predicted, each by a model trained on 5 days that end one day before the test day
    assert sorted(data_test_all.index.normalize().unique()) == list(pd.date_range("2026-01-07", periods=2, freq="D"))
    assert len(data_test_all) == 2 * 24
    assert {"preds", "position", "threshold_train_valid", "spread_realized", "spread_expected"} <= set(data_test_all.columns)
    assert threshold_all.shape == (2, 3)
    assert maximum_pnl_all.shape == (2, 3)
    assert (tmp_path / "03_evaluate_model" / "trading_metrics_test.parquet").exists()


def test_needs_more_days_than_the_window(daily_data):
    with pytest.raises(AssertionError):
        module.fit_xgboost_walk_forward(data=daily_data, column_name_target="target", hyperparameter={}, n_days_sliding_window=8, save_path=None)


def _run(data, monkeypatch, **kwargs):
    monkeypatch.setattr(module, "get_usable_cpu_count", lambda: 1)
    return module.fit_xgboost_walk_forward(data=data, column_name_target="target", hyperparameter={"max_depth": 2}, n_days_sliding_window=4, n_estimators=5, save_path=None, **kwargs)


def test_later_data_does_not_change_earlier_trades(daily_data, monkeypatch):
    """Everything that is traded on a day must stay the same when only later days change."""
    last_day = daily_data.index.normalize() == daily_data.index.normalize().max()
    changed = daily_data.copy()
    changed.loc[last_day, "feature_a"] *= 50
    changed.loc[last_day, "target"] = 1 - changed.loc[last_day, "target"]
    columns = ["preds", "threshold_train_valid", "position", "spread_expected"]

    before = _run(daily_data, monkeypatch)[0]
    after = _run(changed, monkeypatch)[0]

    earlier = before.index.normalize() < daily_data.index.normalize().max()
    assert earlier.sum() == 2 * 24
    pd.testing.assert_frame_equal(before.loc[earlier, columns], after.loc[earlier, columns])


def test_outcome_of_the_gap_and_test_day_does_not_change_its_trades(daily_data, monkeypatch):
    """The exit prices of the day before and of the test day itself are unknown when the test day is traded."""
    days = daily_data.index.normalize().unique()
    data = daily_data[daily_data.index.normalize() <= days[5]]  # one test day: 4 training days, 1 gap day
    changed = data.copy()
    unknown = changed.index.normalize() >= days[4]
    changed.loc[unknown, "target"] = 1 - changed.loc[unknown, "target"]
    changed.loc[unknown, "sample_weight"] *= 3

    before = _run(data, monkeypatch)[0]
    after = _run(changed, monkeypatch)[0]

    assert len(before) == 24
    pd.testing.assert_series_equal(before["position"], after["position"])


def test_overall_metrics_use_the_traded_positions(daily_data, monkeypatch):
    result = _run(daily_data, monkeypatch)
    data_test_all, trading_metrics = result[0], result[-1]
    assert trading_metrics.loc["pnl", "Value"] == pytest.approx((data_test_all["spread_realized"] * data_test_all["position"]).sum())
