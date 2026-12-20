# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Tests for hierarchical averaging of probabilistic metrics."""

import pandas as pd
import pytest

from skpro.metrics import PinballLoss


@pytest.fixture
def hierarchical_data():
    """Create hierarchical predictions with unequal group sizes."""
    index = pd.MultiIndex.from_tuples(
        [
            ("Store_A", 1),
            ("Store_A", 2),
            ("Store_A", 3),
            ("Store_B", 1),
        ],
        names=["store", "time"],
    )

    y_true = pd.DataFrame(
        {"sales": [2.0, 4.0, 6.0, 20.0]},
        index=index,
    )

    y_pred = pd.DataFrame(
        [[0.0], [0.0], [0.0], [0.0]],
        index=index,
        columns=pd.MultiIndex.from_tuples([("sales", 0.5)]),
    )

    return y_true, y_pred


def test_multilevel_default(hierarchical_data):
    """Check that existing default behaviour is preserved."""
    y_true, y_pred = hierarchical_data

    metric = PinballLoss()

    assert metric.evaluate(y_true, y_pred) == pytest.approx(4.0)


def test_multilevel_uniform_average_time(hierarchical_data):
    """Check that each observation receives equal weight."""
    y_true, y_pred = hierarchical_data

    metric = PinballLoss(multilevel="uniform_average_time")

    assert metric.evaluate(y_true, y_pred) == pytest.approx(4.0)


def test_multilevel_uniform_average(hierarchical_data):
    """Check that each group receives equal weight."""
    y_true, y_pred = hierarchical_data

    metric = PinballLoss(multilevel="uniform_average")

    assert metric.evaluate(y_true, y_pred) == pytest.approx(6.0)


def test_multilevel_raw_values(hierarchical_data):
    """Check that individual group scores are returned."""
    y_true, y_pred = hierarchical_data

    metric = PinballLoss(multilevel="raw_values")

    result = metric.evaluate(y_true, y_pred)

    expected = pd.Series(
        [2.0, 10.0],
        index=pd.Index(["Store_A", "Store_B"], name="store"),
    )

    pd.testing.assert_series_equal(result, expected, check_names=False)


def test_multilevel_invalid_mode(hierarchical_data):
    """Check that unsupported averaging modes raise an error."""
    y_true, y_pred = hierarchical_data

    with pytest.raises(ValueError, match="multilevel"):
        metric = PinballLoss(multilevel="invalid")
        metric.evaluate(y_true, y_pred)


def test_multilevel_deep_hierarchy():
    """Check averaging across nested geographical groups."""
    index = pd.MultiIndex.from_tuples(
        [
            ("North", "A", 1),
            ("North", "A", 2),
            ("North", "B", 1),
            ("South", "C", 1),
        ],
        names=["region", "store", "time"],
    )

    y_true = pd.DataFrame(
        {"sales": [2.0, 6.0, 10.0, 16.0]},
        index=index,
    )

    y_pred = pd.DataFrame(
        0.0,
        index=index,
        columns=pd.MultiIndex.from_tuples([("sales", 0.5)]),
    )

    metric = PinballLoss(multilevel="uniform_average")

    assert metric(y_true, y_pred) == pytest.approx(5.0)


@pytest.mark.parametrize(
    "mode",
    ["uniform_average", "uniform_average_time", "raw_values"],
)
def test_multilevel_flat_index(hierarchical_data, mode):
    """Check that flat-index inputs retain existing behaviour."""
    y_true, y_pred = hierarchical_data

    y_true = y_true.reset_index(drop=True)
    y_pred = y_pred.reset_index(drop=True)

    expected = PinballLoss()(y_true, y_pred)
    result = PinballLoss(multilevel=mode)(y_true, y_pred)

    assert result == pytest.approx(expected)


def test_multilevel_multiple_quantiles(hierarchical_data):
    """Check hierarchical averaging across multiple quantiles."""
    y_true, _ = hierarchical_data

    y_pred = pd.DataFrame(
        0.0,
        index=y_true.index,
        columns=pd.MultiIndex.from_tuples([("sales", 0.25), ("sales", 0.75)]),
    )

    metric = PinballLoss(
        multilevel="uniform_average",
        score_average=False,
    )

    result = metric(y_true, y_pred)

    assert result.loc[0.25] == pytest.approx(3.0)
    assert result.loc[0.75] == pytest.approx(9.0)


def test_multilevel_mismatched_indices(hierarchical_data):
    """Reject mismatched hierarchical row indices."""
    y_true, y_pred = hierarchical_data

    metric = PinballLoss(multilevel="uniform_average")

    with pytest.raises(ValueError, match="matching row indices"):
        metric(y_true, y_pred.iloc[::-1])


def test_multilevel_custom_weights(hierarchical_data):
    """Check weighted averaging across multiple output variables."""
    y_true, _ = hierarchical_data

    y_true = y_true.copy()
    y_true["units"] = y_true["sales"] * 2

    y_pred = pd.DataFrame(
        0.0,
        index=y_true.index,
        columns=pd.MultiIndex.from_tuples([("sales", 0.5), ("units", 0.5)]),
    )

    metric = PinballLoss(
        multilevel="uniform_average",
        multioutput=[0.25, 0.75],
    )

    assert metric(y_true, y_pred) == pytest.approx(10.5)


def test_multilevel_interleaved_groups():
    """Preserve group labels and first appearance order."""
    index = pd.MultiIndex.from_tuples(
        [
            ("North", "A", 1),
            ("South", "B", 1),
            ("North", "C", 1),
            ("North", "A", 2),
        ],
        names=["region", "store", "time"],
    )

    y_true = pd.DataFrame(
        {"sales": [2.0, 20.0, 12.0, 6.0]},
        index=index,
    )

    y_pred = pd.DataFrame(
        0.0,
        index=index,
        columns=pd.MultiIndex.from_tuples([("sales", 0.5)]),
    )

    metric = PinballLoss(multilevel="raw_values")
    result = metric(y_true, y_pred)

    expected = pd.Series(
        [2.0, 10.0, 6.0],
        index=pd.MultiIndex.from_tuples(
            [("North", "A"), ("South", "B"), ("North", "C")],
            names=["region", "store"],
        ),
    )

    pd.testing.assert_series_equal(result, expected)


def test_multilevel_empty_input(hierarchical_data):
    """Reject empty hierarchical inputs with a clear error."""
    y_true, y_pred = hierarchical_data

    metric = PinballLoss(multilevel="uniform_average")

    with pytest.raises(ValueError, match="empty"):
        metric(y_true.iloc[:0], y_pred.iloc[:0])
