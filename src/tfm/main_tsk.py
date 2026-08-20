"""
 Ejecuta el experimento completo con los valores establecidos 
 de eleccion_tsk.py y eleccion_alpha_tsk.py.

 Los resultados se guardan en csv para luego ser analizados
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from generador_dataset.generador import (
    ScenarioConfig,
    apply_label_noise,
    bayes_optimal_error,
    generate_samples,
    train_test_split_reproducible,
)
from generador_dataset.generador_circular import (
    CircularScenarioConfig,
    bayes_optimal_error_circular,
    generate_samples_circular,
)
from generador_dataset.generador_espiral import (
    SpiralScenarioConfig,
    bayes_optimal_error_spiral,
    generate_samples_spiral,
)
from generador_dataset.generador_multimodal import (
    MultimodalScenarioConfig,
    bayes_optimal_error_multimodal,
    generate_samples_multimodal,
)
from metricas.metricas import evaluate_model
from modelos.modelo_bayesiano import BayesianGDAClassifier
from modelos.modelo_fuzzy import TSKClassifier
from modelos.modelo_hibrido import HybridClassifier

# Se normaliza para que se mantenga entre 0 y 1
TSK_DEFUZZIFICATION = "normalized"
TSK_PROBA_FLOOR = 0.0  # desactivado, ver modelos/modelo_fuzzy.py

# Se establecen los valores seleccionados en eleccion_tsk.py y eleccion_alpha_tsk.py
TSK_HYPERPARAMS_BY_GEOMETRIA = {
    "gaussiano": {"n_mfs_per_feature": 3, "ridge": 0.1, "overlap_factor": 1.0, "alpha": 0.3},
    "circular": {"n_mfs_per_feature": 2, "ridge": 0.1, "overlap_factor": 1.0, "alpha": 0.1},
    "espiral": {"n_mfs_per_feature": 13, "ridge": 0.1, "overlap_factor": 1.0, "alpha": 0.3},
    "multimodal": {"n_mfs_per_feature": 3, "ridge": 0.1, "overlap_factor": 1.0, "alpha": 0.7},
}

#parametros de los diferentes escenarios del experimetno
MAHALANOBIS_LEVELS = [4.0, 2.0, 1.0, 0.5]
GAUSSIAN_NOISE_LEVELS = [0.0, 0.5, 1.5]
N_REPEATS = 200
N_SAMPLES_PER_CLASS = 300
TEST_SIZE = 0.3
BASE_SEED = 1000  

#perturbaciones del bloque 1
OUTLIER_FRACTION_LEVELS = [0.0, 0.01, 0.05, 0.10]
LABEL_NOISE_LEVELS = [0.0, 0.05, 0.10, 0.20]
HETERO_STD_FLOOR = 0.5
HETERO_EXTRA_LEVELS = [1.5]
LABEL_NOISE_SEED_OFFSET = 500_000

# geometrias del bloque 2
GEOMETRIAS_BLOQUE2 = ["circular", "espiral", "multimodal"]

RESULTS_DIR = Path(__file__).resolve().parent / "resultados"

def build_model(name: str, geometria: str):
    hp = TSK_HYPERPARAMS_BY_GEOMETRIA[geometria]

    def _tsk() -> TSKClassifier:
        """Construye el componente difuso"""
        return TSKClassifier(
            n_mfs_per_feature=hp["n_mfs_per_feature"],
            ridge=hp["ridge"],
            overlap_factor=hp["overlap_factor"],
            defuzzification=TSK_DEFUZZIFICATION,
            proba_floor=TSK_PROBA_FLOOR,
        )

    if name == "bayesiano":
        return BayesianGDAClassifier()
    elif name == "difuso":
        return _tsk()
    elif name == "hibrido":
        return HybridClassifier(alpha=hp["alpha"], fusion="mean", fuzzy_model=_tsk())
    else:
        raise ValueError(f"Modelo desconocido: {name}")


def _hyperparams_used(model_name: str, geometria: str) -> dict:
    """Columnas del CSV final"""

    hp = TSK_HYPERPARAMS_BY_GEOMETRIA[geometria]
    n_mfs = hp["n_mfs_per_feature"]
    n_reglas = n_mfs**2
    n_params = n_reglas * 3 * 2

    base = {"k_used": np.nan, "m_used": np.nan}
    if model_name == "bayesiano":
        # El bayesiano no utiliza el componente difuso.
        return {
            **base, "alpha_used": np.nan,
            "tsk_n_mfs_used": np.nan, "tsk_ridge_used": np.nan,
            "tsk_defuzz_used": np.nan,
            "tsk_n_reglas_used": np.nan, "tsk_n_params_used": np.nan,
        }
    elif model_name == "difuso":
        return {
            **base, "alpha_used": np.nan,
            "tsk_n_mfs_used": n_mfs, "tsk_ridge_used": hp["ridge"],
            "tsk_defuzz_used": TSK_DEFUZZIFICATION,
            "tsk_n_reglas_used": n_reglas, "tsk_n_params_used": n_params,
        }
    else:  #hibrido
        return {
            **base, "alpha_used": hp["alpha"],
            "tsk_n_mfs_used": n_mfs, "tsk_ridge_used": hp["ridge"],
            "tsk_defuzz_used": TSK_DEFUZZIFICATION,
            "tsk_n_reglas_used": n_reglas, "tsk_n_params_used": n_params,
        }


MODEL_NAMES = ["bayesiano", "difuso", "hibrido"]


# bloque 1

def build_scenario_list_bloque1() -> list[dict]:
    """Para cada valor de solapamiento se realiza un barrido
    de ruido gaussiano otro de outliers, otro de etiquetas y 
    un ultimo de heterocedastico."""
    scenarios = []
    for d_m in MAHALANOBIS_LEVELS:
        for g_noise in GAUSSIAN_NOISE_LEVELS:
            scenarios.append({"mahalanobis_dist": d_m, "noise_type": "gaussian", "noise_level": g_noise})
        for out_frac in OUTLIER_FRACTION_LEVELS:
            if out_frac == 0.0:
                continue
            scenarios.append({"mahalanobis_dist": d_m, "noise_type": "outliers", "noise_level": out_frac})
        for label_frac in LABEL_NOISE_LEVELS:
            if label_frac == 0.0:
                continue
            scenarios.append({"mahalanobis_dist": d_m, "noise_type": "label_noise", "noise_level": label_frac})
        for extra_std in HETERO_EXTRA_LEVELS:
            scenarios.append({"mahalanobis_dist": d_m, "noise_type": "heterocedastico_x1", "noise_level": extra_std})
            scenarios.append({"mahalanobis_dist": d_m, "noise_type": "heterocedastico_x2", "noise_level": extra_std})
    return scenarios


def _generate_bloque1(scenario: dict, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Genera los datos del escenario del bloque 1. 
    y_train ya tiene el ruido de etiquetas aplicado."""
    d_m = scenario["mahalanobis_dist"]
    noise_type = scenario["noise_type"]
    noise_level = scenario["noise_level"]

    if noise_type == "gaussian":
        config = ScenarioConfig(
            mahalanobis_dist=d_m, n_samples_per_class=N_SAMPLES_PER_CLASS,
            gaussian_noise_std=noise_level, outlier_fraction=0.0, random_state=seed,
        )
    elif noise_type == "outliers":
        config = ScenarioConfig(
            mahalanobis_dist=d_m, n_samples_per_class=N_SAMPLES_PER_CLASS,
            gaussian_noise_std=0.0, outlier_fraction=noise_level, random_state=seed,
        )
    elif noise_type == "heterocedastico_x1":
        config = ScenarioConfig(
            mahalanobis_dist=d_m, n_samples_per_class=N_SAMPLES_PER_CLASS,
            gaussian_noise_std=0.0, gaussian_noise_std_per_feature=(noise_level, HETERO_STD_FLOOR),
            outlier_fraction=0.0, random_state=seed,
        )
    elif noise_type == "heterocedastico_x2":
        config = ScenarioConfig(
            mahalanobis_dist=d_m, n_samples_per_class=N_SAMPLES_PER_CLASS,
            gaussian_noise_std=0.0, gaussian_noise_std_per_feature=(HETERO_STD_FLOOR, noise_level),
            outlier_fraction=0.0, random_state=seed,
        )
    else:  # "label_noise"
        config = ScenarioConfig(
            mahalanobis_dist=d_m, n_samples_per_class=N_SAMPLES_PER_CLASS,
            gaussian_noise_std=0.0, outlier_fraction=0.0, random_state=seed,
        )

    X, y = generate_samples(config, apply_gaussian_noise=True, apply_outliers=True)
    X_train, X_test, y_train, y_test = train_test_split_reproducible(X, y, test_size=TEST_SIZE, random_state=seed)

    if noise_type == "label_noise" and noise_level > 0.0:
        label_noise_rng = np.random.default_rng(LABEL_NOISE_SEED_OFFSET + seed)
        y_train = apply_label_noise(y_train, noise_level, label_noise_rng)

    return X_train, X_test, y_train, y_test


def run_bloque1(verbose: bool = True) -> pd.DataFrame:
    scenarios = build_scenario_list_bloque1()
    rows = []
    t0 = time.time()
    total_runs = len(scenarios) * N_REPEATS * len(MODEL_NAMES)
    run_counter = 0

    for scenario in scenarios:
        d_m = scenario["mahalanobis_dist"]
        theo_bayes_error = bayes_optimal_error(ScenarioConfig(mahalanobis_dist=d_m))

        for rep in range(N_REPEATS):
            seed = BASE_SEED + rep
            X_train, X_test, y_train, y_test = _generate_bloque1(scenario, seed)
            classes = np.unique(y_test)

            for model_name in MODEL_NAMES:
                model = build_model(model_name, "gaussiano")
                model.fit(X_train, y_train)
                result = evaluate_model(model, X_test, y_test, classes, theo_bayes_error)
                rows.append({
                    "bloque": 1, "geometria": "gaussiano",
                    "mahalanobis_dist": d_m, "bayes_error_theoretical": theo_bayes_error,
                    "noise_type": scenario["noise_type"], "noise_level": scenario["noise_level"],
                    "repeat": rep, "seed": seed, "model": model_name,
                    **_hyperparams_used(model_name, "gaussiano"),
                    **result,
                })
                run_counter += 1

        if verbose:
            elapsed = time.time() - t0
            print(
                f"  [Bloque 1] d_M={d_m}, {scenario['noise_type']}={scenario['noise_level']} "
                f"completado ({run_counter}/{total_runs} runs, {elapsed:.1f}s transcurridos)"
            )

    return pd.DataFrame(rows)


# bloque 2
GEOMETRIA_DISPATCH = {
    "circular": (CircularScenarioConfig, generate_samples_circular, bayes_optimal_error_circular),
    "espiral": (SpiralScenarioConfig, generate_samples_spiral, bayes_optimal_error_spiral),
    "multimodal": (MultimodalScenarioConfig, generate_samples_multimodal, bayes_optimal_error_multimodal),
}


def build_scenario_list_bloque2() -> list[dict]:
    """Para cada geometria no gaussiana, d_M cruzado con ruido gaussiano, que
    es el unico eje de ruido de Bloque 2."""
    scenarios = []
    for geometria in GEOMETRIAS_BLOQUE2:
        for d_m in MAHALANOBIS_LEVELS:
            for g_noise in GAUSSIAN_NOISE_LEVELS:
                scenarios.append({"geometria": geometria, "mahalanobis_dist": d_m, "noise_level": g_noise})
    return scenarios


def run_bloque2(verbose: bool = True) -> pd.DataFrame:
    scenarios = build_scenario_list_bloque2()
    rows = []
    t0 = time.time()
    total_runs = len(scenarios) * N_REPEATS * len(MODEL_NAMES)
    run_counter = 0

    # El error de bayes se ejecuta por geometria y solapamiento no por repeticion
    theo_cache: dict[tuple[str, float], float] = {}

    for scenario in scenarios:
        geometria = scenario["geometria"]
        d_m = scenario["mahalanobis_dist"]
        g_noise = scenario["noise_level"]
        config_cls, generate_fn, bayes_error_fn = GEOMETRIA_DISPATCH[geometria]

        cache_key = (geometria, d_m)
        if cache_key not in theo_cache:
            theo_cache[cache_key] = bayes_error_fn(config_cls(d=d_m))
        theo_bayes_error = theo_cache[cache_key]

        for rep in range(N_REPEATS):
            seed = BASE_SEED + rep
            config = config_cls(
                d=d_m, n_samples_per_class=N_SAMPLES_PER_CLASS,
                gaussian_noise_std=g_noise, random_state=seed,
            )
            X, y = generate_fn(config, apply_gaussian_noise=True)
            X_train, X_test, y_train, y_test = train_test_split_reproducible(
                X, y, test_size=TEST_SIZE, random_state=seed
            )
            classes = np.unique(y_test)

            for model_name in MODEL_NAMES:
                model = build_model(model_name, geometria)
                model.fit(X_train, y_train)
                result = evaluate_model(model, X_test, y_test, classes, theo_bayes_error)
                rows.append({
                    "bloque": 2, "geometria": geometria,
                    "mahalanobis_dist": d_m, "bayes_error_theoretical": theo_bayes_error,
                    "noise_type": "gaussian", "noise_level": g_noise,
                    "repeat": rep, "seed": seed, "model": model_name,
                    **_hyperparams_used(model_name, geometria),
                    **result,
                })
                run_counter += 1

        if verbose:
            elapsed = time.time() - t0
            print(
                f"  [Bloque 2] {geometria}, d={d_m}, gaussian={g_noise} completado "
                f"({run_counter}/{total_runs} runs, {elapsed:.1f}s transcurridos)"
            )

    return pd.DataFrame(rows)




def run_full_experiment(verbose: bool = True) -> pd.DataFrame:
    """Ejecuta Bloque 1 y Bloque 2 y devuelve un unico DataFrame
    combinado"""
    if verbose:
        print("BLOQUE 1: gaussiano")
        print("\n")
    df1 = run_bloque1(verbose=verbose)

    if verbose:
        print("\n")
        print("BLOQUE 2: circular / espiral / multimodal")
        print("\n")
    df2 = run_bloque2(verbose=verbose)

    df = pd.concat([df1, df2], ignore_index=True)
    return df


if __name__ == "__main__":

    print("Ejecutando experimento completo")

    df = run_full_experiment(verbose=True)

    output_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS_DIR / "csv"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "resultados_experimento_tsk.csv"    
    df.to_csv(output_path, index=False)
    print(f"\nResultados guardados en {output_path}")
    print(f"Total de filas: {len(df)}")
    print(df.groupby(["bloque", "geometria"]).size())