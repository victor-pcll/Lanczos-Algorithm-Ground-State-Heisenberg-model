"""Tests de src/error_metrics.py : barres d'erreur sur E_L
(Taylor naïf, Taylor par blocs, jackknife, bootstrap, versions JAX)."""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

from src.lanczos_krylov import compute_EL
from src.error_metrics import (
    compute_EL_with_taylor_naive,
    compute_EL_taylor_blocked,
    jackknife_analysis,
    bootstrap_analysis,
    jax_jackknife,
    jax_bootstrap,
)

N_CHAINS, N_PER_CHAIN = 32, 64


def synthetic_dataset(rng):
    """Estimateurs locaux réalistes : E_loc asymétrique (gamma) et
    H2_loc = E_loc^2 + bruit positif, de sorte que <H^2> > <H>^2."""
    E = -1.0 - rng.gamma(shape=2.0, scale=0.2, size=(N_CHAINS, N_PER_CHAIN))
    H2 = E**2 + rng.gamma(shape=2.0, scale=0.05, size=E.shape)
    return E, H2


@pytest.fixture(scope="module")
def true_std_EL():
    """Écart-type 'vrai' de l'estimateur E_L, par répétition Monte Carlo."""
    rng = np.random.default_rng(123)
    vals = []
    for _ in range(400):
        E, H2 = synthetic_dataset(rng)
        vals.append(float(compute_EL(jnp.asarray(E.reshape(-1)), jnp.asarray(H2.reshape(-1)))))
    return np.std(vals, ddof=1)


@pytest.fixture
def dataset():
    return synthetic_dataset(np.random.default_rng(7))


def test_jackknife_numpy_equals_jax(dataset):
    E, H2 = dataset
    a = jackknife_analysis(E, H2)
    b = float(jax_jackknife(jnp.asarray(E), jnp.asarray(H2)))
    np.testing.assert_allclose(a, b, rtol=1e-8)


def test_jackknife_on_mean_is_standard_error():
    """Pour un estimateur linéaire, le jackknife redonne exactement la SEM.
    On le vérifie via la formule utilisée : sqrt((n-1) * var_ddof0)."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=20)
    jk = np.array([np.mean(np.delete(x, i)) for i in range(20)])
    np.testing.assert_allclose(np.sqrt(19 * np.var(jk)), np.std(x, ddof=1) / np.sqrt(20), rtol=1e-12)


@pytest.mark.parametrize(
    "estimator",
    ["jackknife", "bootstrap", "jax_bootstrap", "taylor_blocked"],
)
def test_error_estimators_close_to_true_spread(estimator, dataset, true_std_EL):
    E, H2 = dataset
    if estimator == "jackknife":
        err = jackknife_analysis(E, H2)
    elif estimator == "bootstrap":
        np.random.seed(0)
        err = bootstrap_analysis(E, H2, n_resamples=300)
    elif estimator == "jax_bootstrap":
        err = jax_bootstrap(jnp.asarray(E), jnp.asarray(H2), 500, jax.random.PRNGKey(0))
    else:
        err = compute_EL_taylor_blocked(jnp.asarray(E), jnp.asarray(H2))
    err = float(err)
    assert np.isfinite(err) and err > 0
    # tolérance large : chaque estimateur est lui-même bruité (32 blocs)
    assert 0.5 * true_std_EL < err < 2.0 * true_std_EL, (estimator, err, true_std_EL)


def test_taylor_naive_is_conservative(dataset, true_std_EL):
    """Le Taylor 'naïf' ignore les covariances entre E0, sigma et mu3 : il
    SURESTIME l'erreur (~x2.5 sur ces données). On vérifie seulement qu'il
    reste un majorant, pour ne pas l'utiliser comme barre d'erreur finale."""
    E, H2 = dataset
    err = float(compute_EL_with_taylor_naive(jnp.asarray(E.reshape(-1)), jnp.asarray(H2.reshape(-1))))
    assert np.isfinite(err) and err > true_std_EL


def test_jax_bootstrap_reproducible(dataset):
    E, H2 = map(jnp.asarray, dataset)
    k = jax.random.PRNGKey(42)
    assert float(jax_bootstrap(E, H2, 100, k)) == float(jax_bootstrap(E, H2, 100, k))
