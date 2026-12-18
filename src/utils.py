import os
import json
import numpy as np
import pandas as pd

def save_simulation_logs(target_dir, n_iterations, e0_array, sigma_e0_array, el_array, sigma_el_array, time_array, exact_energy):
    """
    Formate et sauvegarde les résultats de la simulation dans un fichier JSON.
    Convertit automatiquement les arrays (Numpy/JAX) en listes Python pour la compatibilité JSON.
    """
    os.makedirs(target_dir, exist_ok=True)
    
    iters_list = list(range(n_iterations))
    
    def to_list(arr):
        return np.array(arr).tolist()

    log_data = {
        "Energy_E0": {
            "iters": iters_list,
            "Mean": to_list(e0_array),
            "Variance": to_list(sigma_e0_array)
        },
        "Energy_EL": {
            "iters": iters_list,
            "Mean": to_list(el_array),
            "Variance": to_list(sigma_el_array)
        },
        "Time": to_list(time_array),
        "Exact_Energy": float(exact_energy) 
    }
    
    file_path = os.path.join(target_dir, "simulation_results.json")
    
    with open(file_path, "w") as f:
        json.dump(log_data, f, indent=4) # indent=4 rend le fichier lisible par un humain
        
    print(f"Simulation logs successfully saved to: {file_path}")

def _per_site_stats(mean_array, var_array, L):
    """(x_mean, y_mean, x_std, y_std) per site for one estimator (E0 or EL)."""
    means = np.asarray(mean_array, dtype=float)
    variances = np.asarray(var_array, dtype=float)
    return (
        np.mean(variances) / L,
        np.mean(means) / L,
        np.std(variances, ddof=1) / L,
        np.std(means, ddof=1) / L,
    )


def load_simulation_data(dossiers, L, verbose=True):
    """
    Parcourt les dossiers, lit les fichiers JSON et extrait les statistiques.

    Chaque run est indexé par le NOM DE SON DOSSIER (deux runs de même
    ``n_iter`` ne s'écrasent plus). Ordre de X/Y_means : [E0, EL] par dossier.
    """
    toutes_les_simulations = {}
    X_means_list, X_stds_list = [], []
    Y_means_list, Y_stds_list = [], []
    exact_gs_energy_per_site = None

    if verbose:
        print(f"Loading and processing {len(dossiers)} folders...")

    for dossier in dossiers:
        fichier_config = os.path.join(dossier, "hyperparameters.json")
        fichier_resultats = os.path.join(dossier, "simulation_results.json")

        if not (os.path.exists(fichier_config) and os.path.exists(fichier_resultats)):
            if verbose:
                print(f"⚠️  Dossier ignoré (fichiers JSON manquants) : {dossier}")
            continue

        with open(fichier_config, "r") as f:
            config = json.load(f)
        with open(fichier_resultats, "r") as f:
            data = json.load(f)

        nom_run = os.path.basename(os.path.normpath(dossier))
        toutes_les_simulations[nom_run] = {"config": config, "data": data}

        exact_gs_energy_per_site = data["Exact_Energy"] / L

        for key in ("Energy_E0", "Energy_EL"):
            x_m, y_m, x_s, y_s = _per_site_stats(data[key]["Mean"], data[key]["Variance"], L)
            X_means_list.append(x_m)
            Y_means_list.append(y_m)
            X_stds_list.append(x_s)
            Y_stds_list.append(y_s)

    if verbose:
        print(f"✅ Loading complete: {len(toutes_les_simulations)} simulations processed!")

    if len(toutes_les_simulations) == 0:
        raise ValueError("ERREUR : Aucune simulation n'a été chargée ! "
                         "Vérifie que les dossiers existent et contiennent bien les fichiers JSON.")

    return {
        "simulations": toutes_les_simulations,
        "X_means": np.array(X_means_list),
        "Y_means": np.array(Y_means_list),
        "X_stds": np.array(X_stds_list),
        "Y_stds": np.array(Y_stds_list),
        "exact_gs_energy_per_site": exact_gs_energy_per_site
    }


def load_simulation_data_J1J2(dossiers, L, verbose=True):
    """Alias conservé pour les notebooks J1-J2 (identique à load_simulation_data)."""
    return load_simulation_data(dossiers, L, verbose=verbose)

def create_results_table(data_dict, L):
    """Tableau récapitulatif (énergies et variances PAR SITE) de chaque run.

    - ``sem`` : erreur standard de la moyenne sur les ``n`` répétitions MC
      indépendantes, std(E_i, ddof=1) / (L sqrt(n)).
    - ``energy zero-var`` : extrapolation linéaire à variance nulle à partir
      des deux points (var VMC, E VMC) et (var lanczos, E lanczos).
    """
    table_data = []

    for run_name, sim_info in data_dict["simulations"].items():
        config = sim_info["config"]
        data = sim_info["data"]

        vmc_it = config.get("n_iter", run_name)

        e0_array = np.asarray(data["Energy_E0"]["Mean"], dtype=float)
        var0_array = np.asarray(data["Energy_E0"]["Variance"], dtype=float)
        el_array = np.asarray(data["Energy_EL"]["Mean"], dtype=float)
        varL_array = np.asarray(data["Energy_EL"]["Variance"], dtype=float)

        n = len(e0_array)
        e0_mean = np.mean(e0_array) / L
        var0_mean = np.mean(var0_array) / L
        sem_e0 = np.std(e0_array, ddof=1) / (L * np.sqrt(n)) if n > 1 else np.nan

        el_mean = np.mean(el_array) / L
        varL_mean = np.mean(varL_array) / L
        sem_el = np.std(el_array, ddof=1) / (L * np.sqrt(n)) if n > 1 else np.nan

        # E = E_proj + slope * var  ->  E_proj = E0 - slope * var0
        if var0_mean != varL_mean:
            slope = (el_mean - e0_mean) / (varL_mean - var0_mean)
            e_proj = e0_mean - slope * var0_mean
        else:
            e_proj = np.nan

        table_data.append({
            "run": run_name,
            "vmc_it": vmc_it,
            "energy VMC": e0_mean,
            "var VMC": var0_mean,
            "sem VMC": sem_e0,
            "energy lanczos": el_mean,
            "var lanczos": varL_mean,
            "sem lanczos": sem_el,
            "energy zero-var": e_proj,
        })

    df = pd.DataFrame(table_data)

    try:
        df = df.sort_values(by="vmc_it").reset_index(drop=True)
    except TypeError:
        pass  # vmc_it mélange nombres et chaînes : on garde l'ordre de chargement

    return df


def moyenne_glissante_convolve(data, window_size):
    """
    Lisse un signal 1D en appliquant une moyenne glissante par convolution.
    
    Arguments:
    - data (array/list) : Le tableau de données brutes (ex: energies_mean).
    - window_size (int) : La taille de la fenêtre de lissage (ex: 10 ou 15 points).
    
    Retourne:
    - array : Le tableau lissé. 
              Attention : sa taille sera de (len(data) - window_size + 1).
    """
    if window_size < 2:
        return np.array(data)
    window = np.ones(window_size) / window_size
    donnees_lissees = np.convolve(data, window, mode='valid')
    return donnees_lissees