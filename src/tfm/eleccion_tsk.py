"""
Busca los mejores hiperparametros del modelo difuso probando 
todas las combinaciones de una rejilla por separado para cada 
una de las geometrías.

Cada una de las geometrias usa su propio bloque de semillas para
que no compartan datos.

Se selecciona por indice de Brier y no por accuracy.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from generador_dataset.generador import (
    ScenarioConfig,
    generate_samples,
    train_test_split_reproducible,
)
from generador_dataset.generador_circular import (
    CircularScenarioConfig,
    generate_samples_circular,
)
from generador_dataset.generador_espiral import (
    SpiralScenarioConfig,
    generate_samples_spiral,
)
from generador_dataset.generador_multimodal import (
    MultimodalScenarioConfig,
    generate_samples_multimodal,
)
from metricas.metricas import accuracy, brier_score
from modelos.fuzzy_tsk_grid_fast import tsk_grid_vectorized

#Datos para el barrido
N_MFS_LEVELS = [2, 3, 4, 5, 6, 7, 9, 11, 13, 15, 17]
RIDGE_LEVELS = [1e-4, 1e-3, 1e-2, 1e-1]
OVERLAP_FACTOR = 1.0  # Esta variable no se barre, es el que menos depende de la forma de los datos
# Barrer el overlap factor incrementaria el tiempo de ejecución
MAHALANOBIS_LEVELS = [4.0, 2.0, 1.0, 0.5]
N_REPEATS = 50
N_SAMPLES_PER_CLASS = 300
TEST_SIZE = 0.3

# Normalizamos los valores entre 0 y 1
DEFUZZIFICATION = "normalized"
PROBA_FLOOR = 0.0

# Indice de brier
SELECTION_METRIC = "brier_score"

# En accuracy el valor mas alto es mejor, en brier es al contrario, si obtuviesemos el mayor 
# de ambos casos, estariamos eligiendo la peor combinacion
METRIC_LOWER_IS_BETTER = {
    "accuracy": False,
    "brier_score": True,
}

# Limite que establecemos el cual indica la frontera para seleccionar una nueva mejor combinación.
# Si no se supera este limite se mantiene el mejor anterior.
PLATEAU_TOL_BY_METRIC = {
    "accuracy": 0.005,
    "brier_score": 0.005,
}

# Escenario bloque 1
SCENARIOS_RUIDO_GAUSSIANO = [
    {"noise_type": "none", "noise_level": 0.0},
    {"noise_type": "gaussian", "noise_level": 1.5},
    {"noise_type": "outliers", "noise_level": 0.10},
]
SEED_BASE_GAUSSIANO = 4000

# Escenario bloque 2
GAUSSIAN_NOISE_LEVELS_BLOQUE2 = [0.0, 1.5]
GEOMETRIAS_BLOQUE2 = ["circular", "espiral", "multimodal"]
GEOMETRIA_DISPATCH = {
    "circular": (CircularScenarioConfig, generate_samples_circular),
    "espiral": (SpiralScenarioConfig, generate_samples_spiral),
    "multimodal": (MultimodalScenarioConfig, generate_samples_multimodal),
}
SEED_BASE_BLOQUE2 = {"circular": 4100, "espiral": 4200, "multimodal": 4300}

RESULTS_DIR = Path(__file__).resolve().parent / "resultados"

def run_tsk_sweep_gaussiano(verbose: bool = True) -> pd.DataFrame:
    rows = []
    t0 = time.time()

    for d_m in MAHALANOBIS_LEVELS:
        for ruido in SCENARIOS_RUIDO_GAUSSIANO:
            noise_type, noise_level = ruido["noise_type"], ruido["noise_level"]

            for rep in range(N_REPEATS):
                seed = SEED_BASE_GAUSSIANO + rep

                if noise_type == "none":
                    config = ScenarioConfig(
                        mahalanobis_dist=d_m, n_samples_per_class=N_SAMPLES_PER_CLASS,
                        gaussian_noise_std=0.0, outlier_fraction=0.0, random_state=seed,
                    )
                elif noise_type == "gaussian":
                    config = ScenarioConfig(
                        mahalanobis_dist=d_m, n_samples_per_class=N_SAMPLES_PER_CLASS,
                        gaussian_noise_std=noise_level, outlier_fraction=0.0, random_state=seed,
                    )
                else:  #outliers
                    config = ScenarioConfig(
                        mahalanobis_dist=d_m, n_samples_per_class=N_SAMPLES_PER_CLASS,
                        gaussian_noise_std=0.0, outlier_fraction=noise_level, random_state=seed,
                    )

                X, y = generate_samples(config, apply_gaussian_noise=True, apply_outliers=True)
                X_train, X_test, y_train, y_test = train_test_split_reproducible(
                    X, y, test_size=TEST_SIZE, random_state=seed
                )
                classes = np.unique(y)

                grid = tsk_grid_vectorized(
                    X_train, y_train, X_test, classes, N_MFS_LEVELS, RIDGE_LEVELS,
                    OVERLAP_FACTOR, defuzzification=DEFUZZIFICATION, proba_floor=PROBA_FLOOR,
                )
                for (n_mfs, ridge), proba in grid.items():
                    y_pred = classes[np.argmax(proba, axis=1)]
                    #guardamos las dos metricas aunque solo seleccionemos por una de ellas para ver si
                    #ha costado acierto
                    rows.append({
                        "geometria": "gaussiano", "mahalanobis_dist": d_m,
                        "noise_type": noise_type, "noise_level": noise_level,
                        "repeat": rep, "seed": seed, "n_mfs": n_mfs, "ridge": ridge,
                        "accuracy": accuracy(y_test, y_pred),
                        "brier_score": brier_score(y_test, proba, classes),
                    })

        if verbose:
            print(f"  [gaussiano] d_M={d_m} completado ({time.time() - t0:.1f}s transcurridos)")

    return pd.DataFrame(rows)


def run_tsk_sweep_bloque2(geometria: str, verbose: bool = True) -> pd.DataFrame:
    config_cls, generate_fn = GEOMETRIA_DISPATCH[geometria]
    seed_base = SEED_BASE_BLOQUE2[geometria]
    rows = []
    t0 = time.time()

    for d_m in MAHALANOBIS_LEVELS:
        for noise_level in GAUSSIAN_NOISE_LEVELS_BLOQUE2:
            for rep in range(N_REPEATS):
                seed = seed_base + rep
                config = config_cls(
                    d=d_m, n_samples_per_class=N_SAMPLES_PER_CLASS,
                    gaussian_noise_std=noise_level, random_state=seed,
                )
                X, y = generate_fn(config, apply_gaussian_noise=True)
                X_train, X_test, y_train, y_test = train_test_split_reproducible(
                    X, y, test_size=TEST_SIZE, random_state=seed
                )
                classes = np.unique(y)

                grid = tsk_grid_vectorized(
                    X_train, y_train, X_test, classes, N_MFS_LEVELS, RIDGE_LEVELS,
                    OVERLAP_FACTOR, defuzzification=DEFUZZIFICATION, proba_floor=PROBA_FLOOR,
                )
                for (n_mfs, ridge), proba in grid.items():
                    y_pred = classes[np.argmax(proba, axis=1)]
                    rows.append({
                        "geometria": geometria, "mahalanobis_dist": d_m,
                        "noise_type": "gaussian", "noise_level": noise_level,
                        "repeat": rep, "seed": seed, "n_mfs": n_mfs, "ridge": ridge,
                        "accuracy": accuracy(y_test, y_pred),
                        "brier_score": brier_score(y_test, proba, classes),
                    })

        if verbose:
            print(f"  [{geometria}] d={d_m} completado ({time.time() - t0:.1f}s transcurridos)")

    return pd.DataFrame(rows)


def select_tsk_hyperparams(geometria: str,df: pd.DataFrame,metric: str = SELECTION_METRIC,tol: float | None = None,) -> dict:
    """ Elige el valor de regularización de ridge y las funciones de 
    pertenencia para cada una de las geometrias.

    En lugar de quedarse con la mejor se toman todas las que 
    estan por debajo de `tol` y se elige la mas simple.
    """
    if metric not in METRIC_LOWER_IS_BETTER:
        raise ValueError(
            f"La metrica seleccionada no es valida: {metric!r}."
        )
    if metric not in df.columns:
        raise ValueError(
            f"La columna {metric!r} no es valida"
        )
    if tol is None:
        tol = PLATEAU_TOL_BY_METRIC[metric]

    lower_is_better = METRIC_LOWER_IS_BETTER[metric]

    stats = df.groupby(["n_mfs", "ridge"])[["accuracy", "brier_score"]].mean().reset_index()

    if lower_is_better:
        best_value = stats[metric].min()
        en_meseta = stats[metric] <= best_value + tol
    else:
        best_value = stats[metric].max()
        en_meseta = stats[metric] >= best_value - tol

    meseta = stats[en_meseta].copy()
    #De las opciones nos quedamos con la mas conservadora
    meseta = meseta.sort_values(["n_mfs", "ridge"], ascending=[True, False])
    elegido = meseta.iloc[0]

    n_mfs_elegido = int(elegido["n_mfs"])
    return {
        "geometria": geometria,
        "n_mfs_per_feature": n_mfs_elegido,
        "ridge": float(elegido["ridge"]),
        "overlap_factor": OVERLAP_FACTOR,
        "defuzzification": DEFUZZIFICATION,
        "metrica_seleccion": metric,
        "tolerancia_meseta": float(tol),
        f"{metric}_elegido": float(elegido[metric]),
        f"{metric}_optimo_barrido": float(best_value),
        #aunque no la utilizamos para seleccionar sirve para ver la perdida de acierto si se pierde
        "accuracy_elegido": float(elegido["accuracy"]),
        "accuracy_maxima_barrido": float(stats["accuracy"].max()),
        "brier_elegido": float(elegido["brier_score"]),
        "brier_minimo_barrido": float(stats["brier_score"].min()),
        "n_combinaciones_en_meseta": len(meseta),
        #numero de reglas que acaba teniendo el sistema
        "n_reglas": n_mfs_elegido**2,
        "n_params_consecuente": n_mfs_elegido**2 * 3 * 2,
    }


if __name__ == "__main__":

    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS_DIR / "csv_tsk"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Calibrando hiperparametros de modelo difuso por geometria")
    print(f"  metrica de seleccion : {SELECTION_METRIC} ")
    print(f"  tolerancia de meseta : {PLATEAU_TOL_BY_METRIC[SELECTION_METRIC]}")
    print(f"  defuzzificacion      : {DEFUZZIFICATION} (proba_floor={PROBA_FLOOR})")
    print("\n\n\n")

    all_raw = []
    resultados = []

    print("\n[gaussiano]")
    df_gauss = run_tsk_sweep_gaussiano(verbose=True)
    all_raw.append(df_gauss)
    resultados.append(select_tsk_hyperparams("gaussiano", df_gauss))

    for geometria in GEOMETRIAS_BLOQUE2:
        print(f"\n[{geometria}]")
        df_g = run_tsk_sweep_bloque2(geometria, verbose=True)
        all_raw.append(df_g)
        resultados.append(select_tsk_hyperparams(geometria, df_g))

    df_all = pd.concat(all_raw, ignore_index=True)
    df_all.to_csv(out_dir / "resultados_tsk_sweep_raw.csv", index=False)

    summary = pd.DataFrame(resultados)
    summary.to_csv(out_dir / "tsk_seleccionado_por_geometria.csv", index=False)

    print("\n" + "=" * 70)
    print(f"(n_mfs_per_feature, ridge) seleccionados por geometria: {SELECTION_METRIC}")
    print("=" * 70)
    print(summary.to_string(index=False))