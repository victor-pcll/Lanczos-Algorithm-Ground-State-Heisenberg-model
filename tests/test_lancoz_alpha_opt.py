"""Tests de src/lancoz_alpha_opt.py : ansatz de Lanczos
psi_L(x) = psi(x) * (1 + alpha * E_loc(x))  <=>  |psi_L> = (1 + alpha H)|psi>."""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

nk = pytest.importorskip("netket")

from src.lancoz_alpha_opt import lanczos_ansatz, _logpsi_lanczos  # noqa: E402

N = 6


def heisenberg_chain(setup=True):
    g = nk.graph.Hypercube(length=N, n_dim=1, pbc=True)
    hi = nk.hilbert.Spin(0.5, total_sz=0, N=N)
    ha = 0.25 * nk.operator.Heisenberg(hilbert=hi, graph=g)
    if setup:
        # comme dans les notebooks : l'opérateur a déjà servi hors jit
        ha.get_conn_padded(hi.all_states())
    return g, hi, ha


def init_lanczos(alpha):
    m = lanczos_ansatz(alpha_init=alpha, dtype=jnp.complex128)
    z = jnp.zeros((1,), jnp.complex128)
    return m, m.init(jax.random.PRNGKey(0), z, z)


def test_ansatz_param_and_formula():
    m, var = init_lanczos(0.3 + 0.1j)
    a = var["params"]["alpha"]
    assert a.shape == (1,) and a.dtype == jnp.complex128
    np.testing.assert_allclose(a[0], 0.3 + 0.1j)
    logpsi = jnp.array([0.1 + 0.2j, -1.0 + 0.0j])
    eloc = jnp.array([-2.0 + 0.0j, 0.5 - 0.3j])
    out = m.apply(var, logpsi, eloc)
    np.testing.assert_allclose(out, logpsi + jnp.log(1 + (0.3 + 0.1j) * eloc), rtol=1e-12)


def test_ansatz_negative_amplitude_ok():
    """1 + alpha E_loc < 0 : le log complexe doit encoder le signe (i*pi)."""
    m, var = init_lanczos(1.0)
    out = m.apply(var, jnp.array([0.0 + 0j]), jnp.array([-3.0 + 0j]))
    np.testing.assert_allclose(jnp.exp(out), -2.0, atol=1e-12)


@pytest.mark.parametrize("alpha", [0.0, 0.3, -0.7 + 0.2j])
def test_logpsi_lanczos_equals_one_plus_alpha_H(alpha):
    g, hi, ha = heisenberg_chain()
    vs = nk.vqs.MCState(nk.sampler.MetropolisExchange(hi, graph=g),
                        nk.models.RBM(alpha=1, param_dtype=complex), n_samples=64, seed=0)
    afun = lambda x: vs._apply_fun(vs.variables, x)
    _, var = init_lanczos(alpha)
    x = hi.all_states()
    psi = np.exp(np.asarray(afun(x)))
    psiL = np.exp(np.asarray(_logpsi_lanczos(afun, ha, var, x)))
    H = np.asarray(ha.to_dense())
    np.testing.assert_allclose(psiL, psi + alpha * (H @ psi), atol=1e-10)


def test_lanczos_mcstate_energy_matches_exact():
    g, hi, ha = heisenberg_chain()
    vs = nk.vqs.MCState(nk.sampler.MetropolisExchange(hi, graph=g),
                        nk.models.RBM(alpha=1, param_dtype=complex), n_samples=64, seed=0)
    afun = lambda x: vs._apply_fun(vs.variables, x)
    _, var = init_lanczos(0.2)
    f = nk.jax.HashablePartial(_logpsi_lanczos, afun, ha)
    vfull = nk.vqs.FullSumState(hi, apply_fun=f, variables=var)
    x = hi.all_states()
    psi = np.exp(np.asarray(afun(x)))
    H = np.asarray(ha.to_dense())
    phi = psi + 0.2 * H @ psi
    exact = np.real(phi.conj() @ H @ phi / (phi.conj() @ phi))
    np.testing.assert_allclose(vfull.expect(ha).mean.real, exact, rtol=1e-8)


@pytest.mark.xfail(
    strict=True,
    raises=TypeError,
    reason="Avec un RBM RÉEL (notebooks 1D-chain, 2D-hypercube, triangulaire), "
    "_logpsi_lanczos crée lanczos_ansatz(dtype=float64) alors que alpha_init "
    "par défaut est complexe (0.01+0j) : Flax récent évalue l'initialiseur et "
    "lève TypeError. Correctif : dtype = dtype des variables, ou caster logpsi en complexe.",
)
def test_logpsi_lanczos_with_real_rbm():
    g, hi, ha = heisenberg_chain()
    vs = nk.vqs.MCState(nk.sampler.MetropolisExchange(hi, graph=g),
                        nk.models.RBM(alpha=1), n_samples=64, seed=0)
    afun = lambda x: vs._apply_fun(vs.variables, x)
    _, var = init_lanczos(0.2)
    out = _logpsi_lanczos(afun, ha, var, hi.all_states())
    assert np.all(np.isfinite(np.asarray(out)))


@pytest.mark.xfail(
    strict=True,
    raises=jax.errors.UnexpectedTracerError,
    reason="Si l'opérateur NetKet n'a jamais été utilisé hors jit, son premier "
    "get_conn_padded() a lieu sous trace JAX -> UnexpectedTracerError. Les notebooks "
    "marchent car la VMC initiale 'prépare' l'opérateur. Fragile.",
)
def test_logpsi_lanczos_with_fresh_operator_under_jit():
    g, hi, ha = heisenberg_chain(setup=False)
    vs = nk.vqs.MCState(nk.sampler.MetropolisExchange(hi, graph=g),
                        nk.models.RBM(alpha=1, param_dtype=complex), n_samples=64, seed=0)
    afun = lambda x: vs._apply_fun(vs.variables, x)
    _, var = init_lanczos(0.2)
    f = nk.jax.HashablePartial(_logpsi_lanczos, afun, ha)
    vl = nk.vqs.MCState(vs.sampler, apply_fun=f, variables=var, n_samples=64)
    vl.expect(ha)
