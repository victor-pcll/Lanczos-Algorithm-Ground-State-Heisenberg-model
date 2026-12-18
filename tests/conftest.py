"""Fixtures partagées.

Idée centrale : on construit de petits systèmes "jouets" (Hamiltonien dense
D x D, état d'essai |psi>) pour lesquels on connaît la réponse exacte par
algèbre linéaire dense. On choisit |psi(x)|^2 UNIFORME (seule la phase varie),
de sorte que la moyenne simple d'un estimateur local sur toutes les
configurations x est exactement l'espérance quantique :

    <psi|A|psi> = sum_x |psi(x)|^2 A_loc(x) = mean_x A_loc(x)

On peut donc tester les formules (Krylov, reweighting, ...) sans bruit Monte
Carlo et avec des tolérances serrées.
"""
import os
import sys
from dataclasses import dataclass

import numpy as np
import pytest

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@dataclass
class ToySystem:
    H: np.ndarray            # Hamiltonien dense (D, D)
    psi: np.ndarray          # état d'essai normalisé (D,)
    E_loc: np.ndarray        # (H psi)(x) / psi(x)
    H2_loc: np.ndarray       # (H^2 psi)(x) / psi(x)
    E0: float                # <psi|H|psi>
    var0: float              # <psi|H^2|psi> - E0^2
    EL: float                # énergie exacte du pas de Lanczos (Krylov 2x2)
    varL: float              # variance exacte de l'état de Lanczos
    psiL: np.ndarray         # état de Lanczos normalisé
    E_gs: float              # énergie exacte du fondamental


def exact_krylov(H, psi):
    """Projection exacte de H dans span{psi, H psi} (référence dense)."""
    K = np.stack([psi, H @ psi], axis=1)
    Q, _ = np.linalg.qr(K)
    Hk = Q.conj().T @ H @ Q
    w, v = np.linalg.eigh(Hk)
    psiL = Q @ v[:, 0]
    psiL = psiL / np.linalg.norm(psiL)
    EL = np.real(psiL.conj() @ H @ psiL)
    H2L = np.real(psiL.conj() @ H @ H @ psiL)
    return EL, H2L - EL**2, psiL


def make_toy(D=24, complex_psi=False, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(D, D))
    H = (A + A.T) / 2.0                         # réel symétrique, comme Heisenberg
    if complex_psi:
        phases = np.exp(1j * rng.uniform(0, 2 * np.pi, size=D))
    else:
        phases = rng.choice([-1.0, 1.0], size=D)
    psi = phases / np.sqrt(D)
    Hpsi = H @ psi
    H2psi = H @ Hpsi
    E_loc = Hpsi / psi
    H2_loc = H2psi / psi
    E0 = np.real(psi.conj() @ Hpsi)
    var0 = np.real(Hpsi.conj() @ Hpsi) - E0**2
    EL, varL, psiL = exact_krylov(H, psi)
    E_gs = np.linalg.eigvalsh(H)[0]
    if not complex_psi:
        E_loc, H2_loc = E_loc.real, H2_loc.real
    return ToySystem(H, psi, E_loc, H2_loc, E0, var0, EL, varL, psiL, E_gs)


@pytest.fixture
def toy_real():
    return make_toy(complex_psi=False, seed=1)


@pytest.fixture
def toy_complex():
    return make_toy(complex_psi=True, seed=2)


# --- Faux objets NetKet (pour tester le code sans MCMC) -----------------------

class FakeOp:
    """Opérateur symbolique : seul `@` est utilisé par le code (ha @ ha)."""

    def __init__(self, name):
        self.name = name

    def __matmul__(self, other):
        return FakeOp(f"{self.name}@{other.name}")


class FakeVState:
    """Imite `nk.vqs.MCState` : sample() et local_estimators(op).

    Renvoie toujours les mêmes estimateurs locaux exacts, mis en forme
    (n_chains, n_samples_per_chain) comme NetKet.
    """

    def __init__(self, E_loc, H2_loc, n_chains=4):
        self._data = {
            "H": np.asarray(E_loc).reshape(n_chains, -1),
            "H@H": np.asarray(H2_loc).reshape(n_chains, -1),
            "H2": np.asarray(H2_loc).reshape(n_chains, -1),
        }
        self.n_sample_calls = 0

    def sample(self):
        self.n_sample_calls += 1

    def local_estimators(self, op):
        return self._data[op.name]


@pytest.fixture
def fake_ops():
    ha = FakeOp("H")
    return ha, FakeOp("H2")
