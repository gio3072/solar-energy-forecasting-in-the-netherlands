import numpy as np
import pytest

from src.functions import (
    evaluate_predictions,
    mean_absolute_percentage_error,
    persistence_model,
)


class IdentityScaler:
    """Doet alsof er geen schaling is geweest, zodat we alleen de rest testen."""

    def inverse_transform(self, x):
        return x


def test_persistence_shifts_by_one_step():
    result = persistence_model([5, 8, 2], [0, 4, 9, 6])
    np.testing.assert_array_equal(result, [2, 0, 4, 9])


def test_persistence_keeps_length_of_actual():
    y_actual = np.arange(10)
    assert len(persistence_model([1, 2, 3], y_actual)) == len(y_actual)


def test_persistence_works_on_column_vectors():
    # In het notebook zijn y_train, y_val en y_test kolommen met vorm (n, 1)
    y_previous = np.array([[5], [8], [2]])
    y_actual = np.array([[0], [4], [9], [6]])
    result = persistence_model(y_previous, y_actual)
    assert result.shape == (4, 1)
    np.testing.assert_array_equal(result.ravel(), [2, 0, 4, 9])


def test_mape_divides_by_the_mean_when_actual_is_zero():
    # actual = [0, 10], voorspeld = [5, 5]: gemiddelde van actual is 5.
    # Nul-uur: 5 / 5 = 1.0. Tweede uur: (10 - 5) / 10 = 0.5. Gemiddeld 0.75 = 75%.
    assert mean_absolute_percentage_error([0, 10], [5, 5]) == pytest.approx(75.0)


def test_evaluate_predictions_returns_expected_metrics():
    # Waarden staan in log, want de functie rekent terug met exp.
    y_actual = np.log([[100.0], [200.0]])
    y_pred = np.log([[110.0], [180.0]])
    mae, rmse, mape = evaluate_predictions(y_pred, y_actual, IdentityScaler(), "test")
    assert mae == pytest.approx(15.0)
    assert rmse == pytest.approx(np.sqrt(250))
    assert mape == pytest.approx(10.0)