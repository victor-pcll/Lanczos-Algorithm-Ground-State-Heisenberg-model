"""Tests de src/utils.py : sauvegarde/chargement des runs, tableau de
résultats, moyenne glissante."""
import json
import os

import numpy as np
import pytest

from src.utils import (
    save_simulation_logs,
    load_simulation_data,
    load_simulation_data_J1J2,
    create_results_table,
    moyenne_glissante_convolve,
)

L = 4


def write_run(path, n_iter, e0, var0, el, varl, exact=-8.0):
    save_simulation_logs(path, len(e0), e0, var0, el, varl, np.arange(len(e0)) * 0.1, exact)
    with open(os.path.join(path, "hyperparameters.json"), "w") as f:
        json.dump({"n_iter": n_iter}, f)


@pytest.fixture
def two_runs(tmp_path):
    a, b = tmp_path / "run_a", tmp_path / "run_b"
    write_run(str(a), 100, [-7.0, -7.2], [0.4, 0.6], [-7.8, -7.6], [0.1, 0.3])
    write_run(str(b), 50, [-6.0, -6.4], [1.0, 1.2], [-7.0, -7.4], [0.5, 0.7])
    return [str(a), str(b)]


def test_save_simulation_logs_roundtrip(tmp_path):
    import jax.numpy as jnp
    save_simulation_logs(str(tmp_path), 2, jnp.array([1.0, 2.0]), np.array([0.1, 0.2]),
                         [3.0, 4.0], [0.3, 0.4], [0.0, 1.0], np.float64(-1.5))
    with open(tmp_path / "simulation_results.json") as f:
        d = json.load(f)
    assert d["Energy_E0"]["Mean"] == [1.0, 2.0]
    assert d["Energy_EL"]["Variance"] == [0.3, 0.4]
    assert d["Energy_E0"]["iters"] == [0, 1]
    assert d["Exact_Energy"] == -1.5


@pytest.mark.parametrize("loader", [load_simulation_data, load_simulation_data_J1J2])
def test_load_simulation_data_per_site_stats(two_runs, loader):
    d = loader(two_runs, L, verbose=False)
    assert len(d["simulations"]) == 2
    # ordre : [E0 run_a, EL run_a, E0 run_b, EL run_b]
    np.testing.assert_allclose(d["Y_means"], np.array([-7.1, -7.7, -6.2, -7.2]) / L)
    np.testing.assert_allclose(d["X_means"], np.array([0.5, 0.2, 1.1, 0.6]) / L)
    np.testing.assert_allclose(d["Y_stds"][0], np.std([-7.0, -7.2], ddof=1) / L)
    assert d["exact_gs_energy_per_site"] == pytest.approx(-2.0)


@pytest.mark.parametrize("loader", [load_simulation_data, load_simulation_data_J1J2])
def test_load_raises_when_nothing_found(tmp_path, loader):
    with pytest.raises(ValueError):
        loader([str(tmp_path / "nope")], L, verbose=False)


def test_J1J2_loader_keys_are_folder_names(two_runs):
    d = load_simulation_data_J1J2(two_runs, L, verbose=False)
    assert set(d["simulations"]) == {"run_a", "run_b"}


def test_load_simulation_data_same_n_iter_not_overwritten(tmp_path):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    write_run(a, 100, [-7.0, -7.2], [0.4, 0.6], [-7.8, -7.6], [0.1, 0.3])
    write_run(b, 100, [-6.0, -6.4], [1.0, 1.2], [-7.0, -7.4], [0.5, 0.7])
    d = load_simulation_data([a, b], L, verbose=False)
    assert len(d["simulations"]) == 2


def test_create_results_table(two_runs):
    d = load_simulation_data_J1J2(two_runs, L, verbose=False)
    df = create_results_table(d, L)
    assert list(df["vmc_it"]) == [50, 100]            # trié
    row = df[df["vmc_it"] == 100].iloc[0]
    assert row["energy VMC"] == pytest.approx(-7.1 / L)
    assert row["energy lanczos"] == pytest.approx(-7.7 / L)
    assert row["var VMC"] == pytest.approx(0.5 / L)
    # SEM = std des répétitions / (L sqrt(n))
    assert row["sem VMC"] == pytest.approx(np.std([-7.0, -7.2], ddof=1) / (L * np.sqrt(2)))
    # extrapolation 2 points : E = E0 + slope (var - var0) évaluée en var = 0
    slope = (-7.7 / L + 7.1 / L) / (0.2 / L - 0.5 / L)
    assert row["energy zero-var"] == pytest.approx(-7.1 / L - slope * 0.5 / L)


def test_moyenne_glissante():
    x = np.arange(10.0)
    np.testing.assert_allclose(moyenne_glissante_convolve(x, 3), np.arange(1.0, 9.0))
    assert len(moyenne_glissante_convolve(x, 4)) == 10 - 4 + 1
    np.testing.assert_array_equal(moyenne_glissante_convolve(x, 1), x)
