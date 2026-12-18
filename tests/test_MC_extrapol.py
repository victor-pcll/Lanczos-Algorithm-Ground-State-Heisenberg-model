"""Tests de src/MC_extrapol.py : extrapolation à variance nulle par
régressions linéaires Monte Carlo."""
import numpy as np
import pytest

from src.MC_extrapol import run_monte_carlo_extrapolation


def make_dict(X, Y, sx, sy, exact=-0.5):
    return {
        "X_means": np.asarray(X, float),
        "Y_means": np.asarray(Y, float),
        "X_stds": np.asarray(sx, float),
        "Y_stds": np.asarray(sy, float),
        "exact_gs_energy_per_site": exact,
    }


def test_exact_line_without_noise():
    X = np.array([0.01, 0.02, 0.05, 0.08])
    Y = -0.5 + 0.3 * X
    res = run_monte_carlo_extrapolation(make_dict(X, Y, np.zeros(4), np.zeros(4)), N_sim=20, verbose=False)
    np.testing.assert_allclose(res["b_sim"], -0.5, atol=1e-12)
    np.testing.assert_allclose(res["a_sim"], 0.3, atol=1e-10)
    assert res["E_extrap_std"] == pytest.approx(0.0, abs=1e-12)


def test_intercept_unbiased_with_noise():
    np.random.seed(0)
    X = np.array([0.01, 0.02, 0.05, 0.08, 0.1, 0.12])
    Y = -0.5 + 0.3 * X
    res = run_monte_carlo_extrapolation(make_dict(X, Y, np.full(6, 1e-3), np.full(6, 1e-3)), N_sim=20000, verbose=False)
    assert abs(res["E_extrap_mean"] + 0.5) < 3 * res["E_extrap_std"] / np.sqrt(20000) + 1e-4
    assert res["E_extrap_std"] > 0


def test_verbose_prints(capsys):
    X = np.array([0.01, 0.05])
    run_monte_carlo_extrapolation(make_dict(X, -0.5 + X, [0, 0], [0, 0]), N_sim=5, verbose=True)
    out = capsys.readouterr().out
    assert "Extrapolated Energy" in out
