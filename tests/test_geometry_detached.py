"""Tests for ``BaseGeometry.detached``."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import (
    EvenAsphere,
    ForbesQ2dGeometry,
    ForbesQNormalSlopeGeometry,
    ForbesSurfaceConfig,
    SagErrorGeometry,
    StandardGeometry,
    ZernikePolynomialGeometry,
)


def _geometries(torch):
    def coeff(*values):
        return torch.tensor(values, dtype=torch.float64, requires_grad=True)

    def scalar(value):
        return torch.tensor(value, dtype=torch.float64, requires_grad=True)

    return [
        EvenAsphere(CoordinateSystem(), -50.0, -0.5, coefficients=coeff(0.0, 1e-4)),
        ForbesQNormalSlopeGeometry(
            CoordinateSystem(),
            ForbesSurfaceConfig(
                radius=-50.0, conic=0.0, norm_radius=10.0, terms={0: scalar(0.01)}
            ),
        ),
        ForbesQ2dGeometry(
            CoordinateSystem(),
            ForbesSurfaceConfig(
                radius=-50.0,
                conic=0.0,
                norm_radius=10.0,
                terms={("cos", 0, 1): scalar(0.01)},
            ),
        ),
        ZernikePolynomialGeometry(
            CoordinateSystem(),
            radius=-50.0,
            coefficients=coeff(0.0, 0.0, 0.0, 0.0, 0.0, 2e-3),
            norm_radius=10.0,
        ),
        SagErrorGeometry(
            StandardGeometry(CoordinateSystem(), radius=-50.0, conic=0.0),
            coefficients=coeff(0.0, 0.0, 0.0, 0.0, 0.0, 2e-3),
            norm_radius=10.0,
        ),
    ]


@pytest.mark.parametrize("index", range(5))
def test_detached_copy_matches_and_leaves_the_original(index):
    torch = pytest.importorskip("torch")
    be.set_backend("torch")
    be.set_precision("float64")
    be.grad_mode.enable()
    try:
        geometry = _geometries(torch)[index]
        x = be.array([0.0, 1.0, -2.0, 3.0])
        y = be.array([0.0, 2.0, 1.0, -4.0])
        expected = be.to_numpy(geometry.sag(x, y))
        copy = geometry.detached()
        # The original still carries its gradient
        geometry.sag(x, y).sum().backward()

        be.set_backend("numpy")
        actual = copy.sag(
            np.array([0.0, 1.0, -2.0, 3.0]), np.array([0.0, 2.0, 1.0, -4.0])
        )
        assert not be.is_torch_tensor(actual)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)
        assert copy.cs is geometry.cs
    finally:
        be.set_backend("numpy")
