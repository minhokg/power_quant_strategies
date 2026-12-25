import numpy as np
import pandas as pd


def calculate_position(preds: pd.Series, threshold: float, preds_reference: pd.Series) -> pd.Series:
    """
    Calculate the signed position from model scores: long above the threshold, short below it.

    The size grows linearly with the distance from the threshold and reaches its maximum at the most extreme reference
    score on that side. It is divided by the mean size of the reference scores, so an average trade has size one. The
    size only depends on ``preds_reference``: pass scores that were known before the trade (for example validation scores),
    never the test scores themselves. A side without reference scores is not traded.

    :param preds: Scores to turn into positions.
    :param threshold: Score that separates long from short.
    :param preds_reference: Scores that define the size scale.
    :return: Position per score.
    """

    def _calculate_signed_size(scores: pd.Series) -> pd.Series:
        distance = scores - threshold
        range_long = preds_reference.max() - threshold
        range_short = threshold - preds_reference.min()
        size_long = (distance / range_long).clip(0, 1) if range_long > 0 else distance * 0.0
        size_short = (-distance / range_short).clip(0, 1) if range_short > 0 else distance * 0.0
        return size_long - size_short

    mean_size = _calculate_signed_size(preds_reference).abs().mean()
    if not mean_size > 0 or not np.isfinite(mean_size):
        return preds * 0.0
    return _calculate_signed_size(preds) / mean_size
