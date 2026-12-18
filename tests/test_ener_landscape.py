"""Tests de src/ener_landscape.py : reweighting stochastique E_L(alpha) et
extraction de alpha_opt par bootstrap."""
import numpy as np
import pytest

from src.ener_landscape import compute_lanczos_landscape, extract_optimal_alpha_bootstrap
from tests.conftest import FakeVState, make_toy


def exact_energy_of_alpha(toy, alpha):
    """<psi_a|H|psi_a>/<psi_a|psi_a> avec psi_a = (1 + alpha H) psi."""
    phi = toy.psi + alpha * (toy.H @ toy.psi)
    return np.real(phi.conj() @ toy.H @ phi) / np.real(phi.conj() @ phi)


def optimal_alpha_closed_form(toy):
    """alpha* tel que (1 + alpha* H)psi soit colinéaire à l'état de Lanczos."""
    sig = np.sqrt(toy.var0)
    eps = toy.E_loc - toy.E0
    nu = toy.H2_loc - 2 * toy.E0 * toy.E_loc + toy.E0**2
    mu3 = np.real(np.mean(np.conj(eps) * nu)) / sig**3
    delta = mu3 / 2 - np.sqrt(mu3**2 / 4 + 1)
    return delta / (sig - delta * toy.E0)


@pytest.fixture
def ha_h2(fake_ops):
    return fake_ops


def test_landscape_matches_exact_energy(toy_real, ha_h2):
    ha, h2 = ha_h2
    vs = FakeVState(toy_real.E_loc, toy_real.H2_loc)
    alphas = np.linspace(-0.3, 0.3, 41)
    mean, std, e_vmc = compute_lanczos_landscape(vs, ha, h2, alphas, n_mcmc_steps=3)
    expected = np.array([exact_energy_of_alpha(toy_real, a) for a in alphas])
    np.testing.assert_allclose(mean, expected, rtol=1e-10)
    np.testing.assert_allclose(std, 0.0, atol=1e-12)   # mêmes échantillons à chaque pas
    assert vs.n_sample_calls == 3


def test_landscape_alpha_zero_is_vmc_energy(toy_real, ha_h2):
    ha, h2 = ha_h2
    vs = FakeVState(toy_real.E_loc, toy_real.H2_loc)
    _, _, e_vmc = compute_lanczos_landscape(vs, ha, h2, np.array([0.0, 0.1]), n_mcmc_steps=2)
    np.testing.assert_allclose(e_vmc, toy_real.E0, rtol=1e-12)


def test_landscape_minimum_is_krylov_energy(ha_h2):
    """Le minimum de E_L(alpha) doit coïncider avec l'énergie de Krylov 2x2
    et alpha* avec la formule fermée alpha* = Delta / (sigma - Delta E0)."""
    toy = make_toy(seed=11)
    a_star = optimal_alpha_closed_form(toy)
    ha, h2 = ha_h2
    vs = FakeVState(toy.E_loc, toy.H2_loc)
    alphas = np.linspace(a_star - 0.05, a_star + 0.05, 2001)
    mean, _, _ = compute_lanczos_landscape(vs, ha, h2, alphas, n_mcmc_steps=2)
    i = np.argmin(mean)
    np.testing.assert_allclose(mean[i], toy.EL, rtol=1e-7)
    np.testing.assert_allclose(alphas[i], a_star, atol=2 * (alphas[1] - alphas[0]))


@pytest.mark.xfail(
    strict=True,
    reason="BUG connu (fonctions d'onde complexes, ex. J1-J2) : le reweighting "
    "prend .real des estimateurs locaux et utilise (1 + a E_loc)^2 au lieu de "
    "|1 + a E_loc|^2 et Re[E_loc,L]. Explication probable de l'écart SGD vs "
    "reweighting observé en régime frustré (rapport, Fig. 5).",
)
def test_landscape_complex_wavefunction(toy_complex, ha_h2):
    ha, h2 = ha_h2
    vs = FakeVState(toy_complex.E_loc, toy_complex.H2_loc)
    alphas = np.linspace(-0.3, 0.3, 21)
    mean, _, _ = compute_lanczos_landscape(vs, ha, h2, alphas, n_mcmc_steps=2)
    expected = np.array([exact_energy_of_alpha(toy_complex, a) for a in alphas])
    np.testing.assert_allclose(mean, expected, rtol=1e-8)


# --- extract_optimal_alpha_bootstrap -----------------------------------------

def parabola(alphas, a0=0.2, e0=-1.0, k=5.0):
    return e0 + k * (alphas - a0) ** 2


def test_bootstrap_finds_vertex_without_noise():
    np.random.seed(0)
    alphas = np.linspace(0.0, 0.5, 501)
    e = parabola(alphas)
    res = extract_optimal_alpha_bootstrap(alphas, e, np.zeros_like(e), n_mcmc_steps=100, n_bootstrap=50)
    np.testing.assert_allclose(res["alpha_opt_final"], 0.2, atol=1e-3)
    np.testing.assert_allclose(res["e_min_final"], -1.0, atol=1e-6)
    assert res["alpha_opt_err"] == pytest.approx(0.0, abs=1e-12)
    assert len(res["alphas_min_bootstrap"]) == 50


@pytest.mark.parametrize("window", [3, 11, 21])
def test_bootstrap_smoothing_keeps_vertex_aligned(window):
    """La moyenne glissante + décalage d'indices ne doit pas déplacer le minimum
    d'une courbe symétrique (fenêtre impaire)."""
    np.random.seed(0)
    alphas = np.linspace(0.0, 0.5, 501)
    e = parabola(alphas)
    res = extract_optimal_alpha_bootstrap(alphas, e, np.zeros_like(e), 100, n_bootstrap=10, window_size=window)
    np.testing.assert_allclose(res["alpha_opt_final"], 0.2, atol=1.5e-3)


def test_bootstrap_error_grows_with_noise():
    alphas = np.linspace(0.0, 0.5, 201)
    e = parabola(alphas)
    errs = []
    for s in (1e-4, 1e-2):
        np.random.seed(1)
        res = extract_optimal_alpha_bootstrap(alphas, e, np.full_like(e, s), n_mcmc_steps=1, n_bootstrap=300)
        errs.append(res["alpha_opt_err"])
    assert errs[0] < errs[1]
