import pandas as pd
import pytest

from power_quant_strategies.utils.evaluate_model.calculate_position import calculate_position

REFERENCE = pd.Series([0.0, 0.25, 0.75, 1.0])  # sizes 1, 0.5, 0.5, 1 around 0.5: mean 0.75


def test_long_above_and_short_below_the_threshold():
    position = calculate_position(pd.Series([1.0, 0.75, 0.5, 0.25]), threshold=0.5, preds_reference=REFERENCE)
    assert position.tolist() == pytest.approx([1 / 0.75, 0.5 / 0.75, 0.0, -0.5 / 0.75])


def test_size_is_capped_and_ignores_the_other_scores():
    alone = calculate_position(pd.Series([0.6]), threshold=0.5, preds_reference=REFERENCE)
    with_extreme = calculate_position(pd.Series([0.6, 5.0]), threshold=0.5, preds_reference=REFERENCE)
    assert with_extreme[0] == alone[0]
    assert with_extreme[1] == pytest.approx(1 / 0.75)


def test_no_trade_without_reference_scores_on_that_side():
    position = calculate_position(pd.Series([0.9, 0.1]), threshold=0.5, preds_reference=pd.Series([0.6, 0.7]))
    assert position[0] > 0
    assert position[1] == 0
    assert calculate_position(pd.Series([0.9]), threshold=0.5, preds_reference=pd.Series([0.5])).tolist() == [0.0]
