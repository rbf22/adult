"""Tests for surrogate protocol and implementations."""

import pytest
import numpy as np

from axiom.engine.surrogate import (
    SurrogateProtocol,
    GPSurrogate,
    RFSurrogate,
    CustomSurrogate,
    create_surrogate,
)
from axiom.models.surrogates import SurrogateConfig, SurrogateKind


class TestGPSurrogate:
    def test_fit_predict(self):
        gp = GPSurrogate(kernel="rbf", length_scale=1.0, noise=1e-6)
        assert not gp.is_fitted

        x = np.array([[0.0], [1.0], [2.0], [3.0]])
        y = np.array([0.0, 1.0, 4.0, 9.0])
        gp.fit(x, y)

        assert gp.is_fitted

        x_test = np.array([[1.5], [2.5]])
        mean, std = gp.predict(x_test)
        assert mean.shape == (2,)
        assert std.shape == (2,)
        assert np.all(std >= 0)

    def test_y_train_transformed(self):
        gp = GPSurrogate()
        x = np.array([[0.0], [1.0]])
        y = np.array([1.0, 2.0])
        gp.fit(x, y)
        assert np.array_equal(gp.y_train_transformed, y)


class TestRFSurrogate:
    def test_fit_predict(self):
        rf = RFSurrogate(n_estimators=10, seed=42)
        assert not rf.is_fitted

        x = np.array([[0.0], [1.0], [2.0], [3.0]])
        y = np.array([0.0, 1.0, 4.0, 9.0])
        rf.fit(x, y)

        assert rf.is_fitted

        x_test = np.array([[1.5], [2.5]])
        mean, std = rf.predict(x_test)
        assert mean.shape == (2,)
        assert std.shape == (2,)
        assert np.all(std >= 0)


class TestCustomSurrogate:
    def test_wrapper(self):
        class DummyModel:
            def fit(self, x, y):
                self.x = x
                self.y = y

            def predict(self, x):
                return np.zeros(len(x)), np.ones(len(x))

        model = DummyModel()
        surrogate = CustomSurrogate(model)

        x = np.array([[0.0], [1.0]])
        y = np.array([1.0, 2.0])
        surrogate.fit(x, y)
        assert surrogate.is_fitted

        mean, std = surrogate.predict(np.array([[0.5]]))
        assert mean[0] == 0.0
        assert std[0] == 1.0


class TestCreateSurrogate:
    def test_gp(self):
        config = SurrogateConfig(kind=SurrogateKind.GP, kernel="rbf")
        s = create_surrogate(config)
        assert isinstance(s, GPSurrogate)

    def test_rf(self):
        config = SurrogateConfig(kind=SurrogateKind.RF, n_estimators=10)
        s = create_surrogate(config)
        assert isinstance(s, RFSurrogate)
