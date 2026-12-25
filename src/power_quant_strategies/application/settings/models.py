from pathlib import Path

from pydantic import BaseModel


class BaseSettings(BaseModel):
    """Model including all base settings."""

    percentage_train_hyperparameter_tuning: float = 0.6
    percentage_valid_hyperparameter_tuning: float = 0.2
    percentage_selection: float = 0.3
    n_days_sliding_window: int = 183
    n_days_gap: int = 1
    column_name_entry: str = "da_price"
    column_name_exit: str = "imb_price"
    column_name_target: str = "target"
    n_estimators: int = 500
    early_stopping_rounds: int = 10
    verbose: bool = False
    direction: str = "maximize"
    random_state: int = 42
    n_trials: int = 100
    max_run_time_per_model_fit: int = 20
    show_progress_bar: bool = True
    shuffle: bool = True
    save_path: str = str(Path.cwd())
    feature_selection_strategy: str = "boruta_style_aggressive"
    device: str = "cpu"
