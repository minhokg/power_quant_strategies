import pandas as pd
import pytest

from power_quant_strategies.utils.preprocess_data.split_selection_and_backtest import split_selection_and_backtest


def _data(n_days: int) -> pd.DataFrame:
    return pd.DataFrame({"a": 1.0}, index=pd.date_range("2026-01-01", periods=n_days * 24, freq="h", tz="Europe/Berlin"))


@pytest.mark.parametrize(("percentage", "n_selection", "first_test_day"), [(0.5, 10, 10), (0.2, 4, 6)])
def test_no_selection_day_is_tested(percentage, n_selection, first_test_day):
    data = _data(20)
    days = data.index.normalize().unique()

    selection, backtest = split_selection_and_backtest(data.sample(frac=1, random_state=0), percentage, n_days_sliding_window=5, n_days_gap=1)

    assert selection.index.normalize().unique().equals(days[:n_selection])
    # the walk forward tests its first day after 5 training days and 1 gap day
    assert backtest.index.normalize().unique()[6] == days[first_test_day]
    assert backtest.index.max() == data.index.max()


def test_raises_without_days_to_test():
    with pytest.raises(ValueError, match="not enough"):
        split_selection_and_backtest(_data(6), 0.5, n_days_sliding_window=5, n_days_gap=1)
