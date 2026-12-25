import pandas as pd


def split_selection_and_backtest(data: pd.DataFrame, percentage_selection: float = 0.3, n_days_sliding_window: int = 183, n_days_gap: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data in a period for choices and a later period for the backtest.

    Features and hyperparameters must not be chosen on days that are tested later. The backtest data may start inside the
    selection period, because its first days are only used for training: no selection day is ever tested.

    :param data: Data with a DatetimeIndex.
    :param percentage_selection: Share of the days used for feature selection and hyperparameter tuning.
    :param n_days_sliding_window: Training window of the walk-forward backtest.
    :param n_days_gap: Gap between training window and test day.
    :raises ValueError: If no day is left to test.
    :return: Selection data and backtest data.
    """
    data = data.sort_index()
    row_days = data.index.normalize()
    days = row_days.unique()
    n_days_selection = int(len(days) * percentage_selection)
    n_days_history = n_days_sliding_window + n_days_gap
    first_test_day = max(n_days_selection, n_days_history)
    if n_days_selection < 1 or first_test_day >= len(days):
        raise ValueError(f"{len(days)} days are not enough for percentage_selection={percentage_selection} and {n_days_history} days of history")
    return data[row_days < days[n_days_selection]], data[row_days >= days[first_test_day - n_days_history]]
