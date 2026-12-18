# Neural Network Quantum States enhanced by the Lanczos step

This project provides a robust numerical framework to study the ground-state properties of the **Heisenberg model** using **Variational Monte Carlo (VMC)** augmented by **Lanczos (Krylov) subspace projection**. It allows for the estimation of ground-state energies and low-energy excitations with high precision, using a zero-variance extrapolation technique. This repository contains the complete computational pipeline supporting the results presented in the report: "[Neural Network Quantum States enhanced by the Lanczos step](./report.pdf)".

## 🚀 Features

* **Variational Optimization (VMC):** Implementation of Restricted Boltzmann Machine (RBM) based neural quantum states (NQS) using [NetKet](https://www.netket.org/) to capture ground-state properties, optimized via Stochastic Reconfiguration (SR).

<div align="center">
  <img src="./datas/2D_4x4/datas_alpha_iter_100/VMC_init_metrics.png" alt="extrapolation_distribution_comparison" width="600"/>
</div>

* **Lanczos Ansatz (Krylov Filtering):** Application of a single-step Lanczos projection to systematically improve initial variational wavefunctions and mitigate intrinsic biases.

* **Stochastic Reweighting:** Efficient reconstruction of the continuous energy landscape $E_L(\alpha)$ using pre-calculated local moments, avoiding the need for new, computationally expensive MCMC simulations.

<div align="center">
  <img src="./datas/datas_alpha_iter_50/datas_alpha_iter_50/lanczos_landscape_bootstrap_MA.png" alt="extrapolation_distribution_comparison" width="600"/>
</div>


* **Moving-Average Bootstrap & SGD:** Robust explicit optimization of the Lanczos parameter $\alpha$ via Moving-Average Bootstrap and Stochastic Gradient Descent to securely bypass noisy local minima and sharp energy barriers.

<div align="center">
  <img src="./datas/datas_alpha_iter_50/datas_alpha_iter_50/alpha_trajectory.png" alt="extrapolation_distribution_comparison" width="600"/>
</div>

* **Orthogonalized Krylov Subspace:** Exact diagonalization within a 2-dimensional refined basis to stably evaluate the exact Lanczos energy, effectively avoiding catastrophic cancellation inherent to raw moment evaluation.

* **Zero-Variance Extrapolation:** Linear extrapolation combining expected energy and statistical variance to reliably estimate the exact theoretical ground-state energy ($E_{\mathrm{exact}}$).

<div align="center">
  <img src="./assets/AL_extrapolation_1d_chain.png" alt="extrapolation_distribution_comparison" width="600"/>
</div>

## 📂 Project Structure

```text
├── datas/                    # Simulation logs and result files
├── notebook/                 # Jupyter notebooks, one folder per geometry
│   ├── 1D-chain/  1D-frustrated/  2D-hypercube/  2D-frustrated/
│   └── 2D-kagome/  2D-triangular/            # work in progress
├── assets/                   # Figures used in the report / README
├── src/
│   ├── lancoz_alpha_opt.py   # Lanczos ansatz (1 + αH)|ψ⟩ as a NetKet model
│   ├── ener_landscape.py     # Stochastic reweighting E_L(α) + bootstrap on α_opt
│   ├── lanczos_krylov.py     # Orthogonalised 2x2 Krylov energy and variance
│   ├── error_metrics.py      # Jackknife / bootstrap / Taylor error bars on E_L
│   ├── MC_extrapol.py        # Monte Carlo zero-variance extrapolation
│   ├── utils.py              # JSON I/O, results table, moving average
│   └── plot/                 # Visualization scripts
├── tests/                    # pytest suite
├── requirements.txt          # Dependencies
└── requirements-dev.txt      # + test dependencies
```

## 🛠 Prerequisites

Ensure you have [Conda](https://docs.conda.io/) or `venv` installed.

```bash
# Clone the repository
git clone https://github.com/victor-pcll/Lanczos-Algorithm-Ground-State-Heisenberg-model.git
cd Lanczos-Algorithm-Ground-State-Heisenberg-model

# Install dependencies
pip install -r requirements.txt

```


## 🧪 Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests (`tests/`) check every formula against **exact dense linear algebra** on small toy systems
(uniform |ψ(x)|² so that plain sample means equal quantum expectation values), plus the
NetKet Lanczos ansatz `ψ_L = (1 + αH)ψ` on a 6-site chain.

Known bugs are encoded as `xfail(strict=True)` tests: they document the issue and will **turn red as
soon as the bug is fixed**, reminding you to remove the marker. `pytest -ra` lists them with their reason.

## 📝 License

This project is open-source and available under the [MIT License](./LICENSE).

---

*Developed as part of the Master's project at EPFL.*