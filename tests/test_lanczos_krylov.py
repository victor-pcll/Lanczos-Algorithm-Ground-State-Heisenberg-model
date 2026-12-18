"""Tests de src/lanczos_krylov.py : énergie et variance du pas de Lanczos
dans la base de Krylov orthogonalisée (Roth et al. 2023, App. D)."""
import numpy as np
import pytest
import jax.numpy as jnp

from src.lanczos_krylov import (
    compute_EL,
    compute_Lanczos_energy_and_variance,
    compute_Lanczos_energy_and_variance_robust,
    _compute_all_stats,
    Krylov_method_with_bootstrap,
)
from tests.conftest import FakeVState, make_toy

RTOL = 1e-8


@pytest.mark.parametrize("seed", [1, 3, 7])
def test_compute_EL_matches_exact_krylov(seed):
    toy = make_toy(seed=seed)
    EL = float(compute_EL(jnp.asarray(toy.E_loc), jnp.asarray(toy.H2_loc)))
    np.testing.assert_allclose(EL, toy.EL, rtol=RTOL)


@pytest.mark.parametrize("seed", [1, 3, 7])
def test_lanczos_energy_is_variational(seed):
    """E_gs <= E_L <= E_0 : un pas de Lanczos ne peut qu'améliorer l'énergie."""
    toy = make_toy(seed=seed)
    EL = float(compute_EL(jnp.asarray(toy.E_loc), jnp.asarray(toy.H2_loc)))
    assert toy.E_gs - 1e-10 <= EL <= toy.E0 + 1e-10


@pytest.mark.parametrize("complex_psi", [False, True])
@pytest.mark.parametrize("seed", [1, 5])
def test_robust_matches_exact_krylov(complex_psi, seed):
    """Énergie ET variance de l'état de Lanczos, réel et complexe."""
    toy = make_toy(complex_psi=complex_psi, seed=seed)
    EL, varL = compute_Lanczos_energy_and_variance_robust(
        jnp.asarray(toy.E_loc), jnp.asarray(toy.H2_loc)
    )
    np.testing.assert_allclose(float(jnp.real(EL)), toy.EL, rtol=RTOL)
    np.testing.assert_allclose(float(jnp.real(varL)), toy.varL, rtol=1e-6)


def test_robust_variance_smaller_than_initial(toy_real):
    _, varL = compute_Lanczos_energy_and_variance_robust(
        jnp.asarray(toy_real.E_loc), jnp.asarray(toy_real.H2_loc)
    )
    assert float(varL) < toy_real.var0


def test_robust_handles_exact_eigenstate():
    """Sur un état propre, sigma = 0 : pas de NaN, E_L = E_0 et variance nulle."""
    lam = -1.2345
    E_loc = jnp.full(64, lam)
    H2_loc = jnp.full(64, lam**2)
    EL, varL = compute_Lanczos_energy_and_variance_robust(E_loc, H2_loc)
    assert np.isfinite(float(EL)) and np.isfinite(float(varL))
    np.testing.assert_allclose(float(EL), lam, atol=1e-5)
    np.testing.assert_allclose(float(varL), 0.0, atol=1e-8)


def test_non_robust_energy_is_correct(toy_real):
    EL, _ = compute_Lanczos_energy_and_variance(
        jnp.asarray(toy_real.E_loc), jnp.asarray(toy_real.H2_loc)
    )
    np.testing.assert_allclose(float(EL), toy_real.EL, rtol=RTOL)


@pytest.mark.xfail(
    strict=True,
    reason="BUG connu : dans compute_Lanczos_energy_and_variance, H_11 vaut "
    "(h3 - 2 h1 h2 + h1^3)/v2 + h1 alors que <psi1|H|psi1> = (h3 - 2 h1 h2 + h1^3)/v2 "
    "(le '+ h1' est en trop) -> vecteur propre faux -> variance fausse. "
    "Fonction actuellement non utilisée (la version _robust est utilisée).",
)
def test_non_robust_variance_matches_exact(toy_real):
    _, varL = compute_Lanczos_energy_and_variance(
        jnp.asarray(toy_real.E_loc), jnp.asarray(toy_real.H2_loc)
    )
    np.testing.assert_allclose(float(varL), toy_real.varL, rtol=1e-6)


def test_compute_all_stats(toy_real):
    E2d = jnp.asarray(toy_real.E_loc).reshape(4, -1)
    H2d = jnp.asarray(toy_real.H2_loc).reshape(4, -1)
    eL, e0, sigma_e0, sigma_eL = _compute_all_stats(E2d, H2d)
    np.testing.assert_allclose(float(e0), toy_real.E0, rtol=RTOL)
    # NB : malgré le nom "sigma", ce sont des VARIANCES (sigma^2)
    np.testing.assert_allclose(float(sigma_e0), toy_real.var0, rtol=1e-8)
    np.testing.assert_allclose(float(eL), toy_real.EL, rtol=RTOL)
    np.testing.assert_allclose(float(sigma_eL), toy_real.varL, rtol=1e-6)


def test_krylov_wrapper_real_state(toy_real, fake_ops):
    ha, _ = fake_ops
    vs = FakeVState(toy_real.E_loc, toy_real.H2_loc)
    eL, e0, var0, varL = Krylov_method_with_bootstrap(vs, ha)
    assert all(isinstance(v, float) for v in (eL, e0, var0, varL))
    np.testing.assert_allclose(eL, toy_real.EL, rtol=RTOL)
    np.testing.assert_allclose(e0, toy_real.E0, rtol=RTOL)
    np.testing.assert_allclose(var0, toy_real.var0, rtol=1e-8)
    np.testing.assert_allclose(varL, toy_real.varL, rtol=1e-6)


@pytest.mark.xfail(
    strict=True,
    reason="BUG connu (cas complexe, ex. J1-J2 avec RBM complexe) : "
    "Krylov_method_with_bootstrap prend .real des estimateurs locaux AVANT de "
    "calculer <(H-E0)^3> = E[eps* nu] et <(H-E0)^4> = E[|nu|^2] ; les parties "
    "imaginaires sont perdues -> E_L et sigma_L^2 biaisés.",
)
def test_krylov_wrapper_complex_state(toy_complex, fake_ops):
    ha, _ = fake_ops
    vs = FakeVState(toy_complex.E_loc, toy_complex.H2_loc)
    eL, _, _, varL = Krylov_method_with_bootstrap(vs, ha)
    np.testing.assert_allclose(eL, toy_complex.EL, rtol=1e-6)
    np.testing.assert_allclose(varL, toy_complex.varL, rtol=1e-6)


@pytest.mark.xfail(
    strict=True,
    reason="compute_EL (utilisé par jackknife/bootstrap) calcule E[eps * nu] "
    "sans conjugaison : faux pour des estimateurs locaux complexes.",
)
def test_compute_EL_complex_state(toy_complex):
    EL = compute_EL(jnp.asarray(toy_complex.E_loc), jnp.asarray(toy_complex.H2_loc))
    np.testing.assert_allclose(float(jnp.real(EL)), toy_complex.EL, rtol=1e-6)
    assert abs(float(jnp.imag(EL))) < 1e-8
