import os

import pandas as pd

from power_quant_strategies.application.settings.models import BaseSettings
from power_quant_strategies.utils.evaluate_model.evaluate_trading_plots import evaluate_trading_plots
from power_quant_strategies.utils.fit_model.fit_xgboost.fit_xgboost_walk_forward import fit_xgboost_walk_forward


def main_train_walk_forward(data: pd.DataFrame, settings: BaseSettings, hyperparameter: dict) -> None:
    """
    Train walk forward.

    :param data: DataFrame used for training walk forward methodology
    :param settings: BaseSettings object
    :param hyperparameter: Hyperparameter used for training
    :return: None
    """
    # create necessary folders
    save_path = os.path.join(settings.save_path, "train_walk_forward")
    os.makedirs(name=save_path, exist_ok=True)
    os.makedirs(name=os.path.join(save_path, "01_explore_data"), exist_ok=True)
    os.makedirs(name=os.path.join(save_path, "02_fit_model"), exist_ok=True)
    os.makedirs(name=os.path.join(save_path, "03_evaluate_model"), exist_ok=True)

    # train xgboost with walk forward
    (
        data_test_all,
        threshold_all,
        maximum_pnl_all,
        classification_metrics_train_all,
        classification_metrics_valid_all,
        classification_metrics_test_all,
        trading_metrics_train_all,
        trading_metrics_valid_all,
        trading_metrics_test_all,
        threshold_test,
        maximum_pnl_test,
        classification_metrics_test,
        trading_metrics_test,
    ) = fit_xgboost_walk_forward(
        data=data,
        column_name_target=settings.column_name_target,
        hyperparameter=hyperparameter,
        shuffle=settings.shuffle,
        n_days_sliding_window=settings.n_days_sliding_window,
        n_days_gap=settings.n_days_gap,
        n_estimators=settings.n_estimators,
        early_stopping_rounds=settings.early_stopping_rounds,
        verbose=settings.verbose,
        random_state=settings.random_state,
        device=settings.device,
        save_path=save_path,
    )

    # create backtesting plots
    evaluate_trading_plots(data=data_test_all, save_path=save_path)
