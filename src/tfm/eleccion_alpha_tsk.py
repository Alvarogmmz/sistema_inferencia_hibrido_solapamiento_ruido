"""
Modulo que realiza un barrido del alpha utilizado en el modelo hibrido 
para elegir el mejor valor correspondiente a cada geometría.

Se debe ejecutar eleccion_tsk.py para indicar los valores necesarios
de la regularización de ridge y las funciones de pertenencia de cada
uno de los modelos.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from generador_dataset.generador import (
    ScenarioConfig,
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
from metricas.metricas import accuracy, brier_score, gap_to_bayes_error, log_loss
from modelos.modelo_bayesiano import BayesianGDAClassifier
from modelos.modelo_fuzzy import TSKClassifier
from modelos.modelo_hibrido import fuse_probabilities

# Salida de eleccion_tsk.py
TSK_HP_BY_GEOMETRIA = {
    "gaussiano": {"n_mfs_per_feature": 3, "ridge": 0.1},
    "circular": {"n_mfs_per_feature": 2, "ridge": 0.1},
    "espiral": {"n_mfs_per_feature": 13, "ridge": 0.1},
    "multimodal": {"n_mfs_per_feature": 3, "ridge": 0.1},
}
OVERLAP_FACTOR = 1.0

# Normalizamos para que los valores queden entre 0 y 1
DEFUZZIFICATION = "normalized"
PROBA_FLOOR = 0.0

# Indice de Brier en lugar de accuracy
SELECTION_METRIC = "brier_score"
METRIC_LOWER_IS_BETTER = {
    "accuracy": False,
    "brier_score": True,
    "log_loss": True,
    "gap_to_bayes_error": True,
}

# Los valores de alpha posibles
ALPHA_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
# Solapamiento distribucional representado por la distancia de Mahalanobis
MAHALANOBIS_LEVELS = [4.0, 2.0, 1.0, 0.5]
N_REPEATS = 50
N_SAMPLES_PER_CLASS = 300
TEST_SIZE = 0.3
# utilizamos semillas diferentes para que el modelo no se sobre ajuste
SEED_BASE = 5000 

# Escenario bloque 1
SCENARIOS_RUIDO_BLOQUE1 = [
    {"noise_type": "gaussian", "noise_level": 1.5},
    {"noise_type": "outliers", "noise_level": 0.10},
]

#Escenario bloque 2
GAUSSIAN_NOISE_LEVELS_BLOQUE2 = [0.0, 1.5]
GEOMETRIAS_BLOQUE2 = ["circular", "espiral", "multimodal"]
GEOMETRIA_DISPATCH = {
    "circular": (CircularScenarioConfig, generate_samples_circular, bayes_optimal_error_circular),
    "espiral": (SpiralScenarioConfig, generate_samples_spiral, bayes_optimal_error_spiral),
    "multimodal": (MultimodalScenarioConfig, generate_samples_multimodal, bayes_optimal_error_multimodal),
}


RESULTS_DIR = Path(__file__).resolve().parent / "resultados"

def _evaluate_point( X_train, X_test, y_train, y_test, geometria: str, d_m: float,
                    noise_type: str, noise_level: float, rep: int, seed: int, theo_bayes_error: float,) -> list[dict]:
    """Entrena bayesiano y difuso una vez, y genera una fila por modelo puro y una por cada alpha del barrido."""
    classes = np.unique(y_test)
    rows = []

    hp = TSK_HP_BY_GEOMETRIA[geometria]
    bayes_model = BayesianGDAClassifier().fit(X_train, y_train)
    fuzzy_model = TSKClassifier(
        n_mfs_per_feature=hp["n_mfs_per_feature"], ridge=hp["ridge"],
        overlap_factor=OVERLAP_FACTOR,
        defuzzification=DEFUZZIFICATION, proba_floor=PROBA_FLOOR,
    ).fit(X_train, y_train)
    p_bayes = bayes_model.predict_proba(X_test)
    p_fuzzy = fuzzy_model.predict_proba(X_test)

    base_row = {
        "geometria": geometria, "mahalanobis_dist": d_m, "bayes_error_theoretical": theo_bayes_error,
        "noise_type": noise_type, "noise_level": noise_level, "repeat": rep, "seed": seed,
    }

    for model_name, proba in [("bayesiano", p_bayes), ("difuso", p_fuzzy)]:
        y_pred = classes[np.argmax(proba, axis=1)]
        rows.append({
            **base_row, "model": model_name, "alpha": np.nan,
            "accuracy": accuracy(y_test, y_pred),
            "brier_score": brier_score(y_test, proba, classes),
            "log_loss": log_loss(y_test, proba, classes),
            "gap_to_bayes_error": gap_to_bayes_error(y_test, y_pred, theo_bayes_error),
        })

    for alpha in ALPHA_LEVELS:
        proba = fuse_probabilities(p_bayes, p_fuzzy, alpha=alpha, fusion="mean")
        y_pred = classes[np.argmax(proba, axis=1)]
        rows.append({
            **base_row, "model": "hibrido", "alpha": alpha,
            "accuracy": accuracy(y_test, y_pred),
            "brier_score": brier_score(y_test, proba, classes),
            "log_loss": log_loss(y_test, proba, classes),
            "gap_to_bayes_error": gap_to_bayes_error(y_test, y_pred, theo_bayes_error),
        })

    return rows


def run_alpha_sweep(verbose: bool = True) -> pd.DataFrame:
    rows = []

    # bloque 1
    for d_m in MAHALANOBIS_LEVELS:
        theo_bayes_error = bayes_optimal_error(ScenarioConfig(mahalanobis_dist=d_m))
        for ruido in SCENARIOS_RUIDO_BLOQUE1:
            noise_type, noise_level = ruido["noise_type"], ruido["noise_level"]
            for rep in range(N_REPEATS):
                seed = SEED_BASE + rep
                if noise_type == "gaussian":
                    config = ScenarioConfig(
                        mahalanobis_dist=d_m, n_samples_per_class=N_SAMPLES_PER_CLASS,
                        gaussian_noise_std=noise_level, outlier_fraction=0.0, random_state=seed,
                    )
                else:
                    config = ScenarioConfig(
                        mahalanobis_dist=d_m, n_samples_per_class=N_SAMPLES_PER_CLASS,
                        gaussian_noise_std=0.0, outlier_fraction=noise_level, random_state=seed,
                    )
                X, y = generate_samples(config, apply_gaussian_noise=True, apply_outliers=True)
                X_train, X_test, y_train, y_test = train_test_split_reproducible(X, y, test_size=TEST_SIZE, random_state=seed)
                rows.extend(_evaluate_point(
                    X_train, X_test, y_train, y_test, "gaussiano", d_m,
                    noise_type, noise_level, rep, seed, theo_bayes_error,
                ))
        if verbose:
            print(f"  [gaussiano] d_M={d_m} completado")

    # bloque 2
    for geometria in GEOMETRIAS_BLOQUE2:
        config_cls, generate_fn, bayes_error_fn = GEOMETRIA_DISPATCH[geometria]
        for d_m in MAHALANOBIS_LEVELS:
            theo_bayes_error = bayes_error_fn(config_cls(d=d_m))
            for noise_level in GAUSSIAN_NOISE_LEVELS_BLOQUE2:
                for rep in range(N_REPEATS):
                    seed = SEED_BASE + rep
                    config = config_cls(
                        d=d_m, n_samples_per_class=N_SAMPLES_PER_CLASS,
                        gaussian_noise_std=noise_level, random_state=seed,
                    )
                    X, y = generate_fn(config, apply_gaussian_noise=True)
                    X_train, X_test, y_train, y_test = train_test_split_reproducible(X, y, test_size=TEST_SIZE, random_state=seed)
                    rows.extend(_evaluate_point(
                        X_train, X_test, y_train, y_test, geometria, d_m,
                        "gaussian", noise_level, rep, seed, theo_bayes_error,
                    ))
            if verbose:
                print(f"  [{geometria}] d={d_m} completado")

    return pd.DataFrame(rows)


def select_alpha_por_geometria(df: pd.DataFrame, metric: str = SELECTION_METRIC) -> pd.DataFrame:
    """ Selecciona alpha por geometria. Cada bloque de medidas repetidas se centra por su media antes de calcular
    el error estandar, para no confundir la varianza entre niveles de d_M con el efecto de alpha
    """
    if metric not in METRIC_LOWER_IS_BETTER:
        raise ValueError(
            f"Metrica de seleccion desconocida: {metric!r}. Anadirla a "
            "METRIC_LOWER_IS_BETTER indicando su sentido antes de usarla."
        )
    lower_is_better = METRIC_LOWER_IS_BETTER[metric]
    sign = -1.0 if lower_is_better else 1.0

    hibrido = df[df.model == "hibrido"].copy()
    resultados = []

    for geometria in sorted(hibrido["geometria"].unique()):
        sub = hibrido[hibrido.geometria == geometria].copy()

        block_cols = ["mahalanobis_dist", "noise_level", "repeat"]
        sub["block_mean"] = sub.groupby(block_cols)[metric].transform("mean")
        sub["centered"] = sub[metric] - sub["block_mean"]

        metrica_real = sub.groupby("alpha")[metric].mean()
        stats = sub.groupby("alpha")["centered"].agg(media_centrada="mean", std="std", n="count")
        stats["se"] = stats["std"] / np.sqrt(stats["n"])
        stats["metrica_media"] = metrica_real

        # Mas alto es mejor para que la logica de meseta sea unica
        stats["score_orientado"] = sign * stats["media_centrada"]

        alpha_opt = stats["score_orientado"].idxmax()
        score_opt = stats.loc[alpha_opt, "score_orientado"]
        se_opt = stats.loc[alpha_opt, "se"]

        meseta = stats[stats["score_orientado"] >= score_opt - se_opt]
        alpha_elegido = min(meseta.index, key=lambda a: abs(a - 0.5))

        # Modelos puros en el mismo ambito, para el contraste.
        puros = df[(df.geometria == geometria) & (df.model != "hibrido")]
        metrica_puros = puros.groupby("model")[metric].mean()

        # Los extremos son los modelos puros (alpha=0.0 y alpha=1.0) asi que 
        # mojera_sobre_extremos > 0
        extremos = [a for a in (0.0, 1.0) if a in stats.index]
        if extremos:
            mejor_extremo = max(stats.loc[extremos, "score_orientado"])
            mejora_sobre_extremos = float(score_opt - mejor_extremo)
            optimo_es_interior = bool(alpha_opt not in (0.0, 1.0))
            # Un extremo dentro de la meseta indica que el hibrido no se puede
            # dintinguir de un componente puro
            extremo_en_meseta = bool(any(a in meseta.index for a in extremos))
        else:
            mejora_sobre_extremos = np.nan
            optimo_es_interior = np.nan
            extremo_en_meseta = np.nan

        resultados.append({
            "geometria": geometria,
            "alpha": alpha_elegido,
            "metrica_seleccion": metric,
            "defuzzification": DEFUZZIFICATION,
            f"{metric}_alpha_elegido": float(stats.loc[alpha_elegido, "metrica_media"]),
            "alpha_del_optimo": float(alpha_opt),
            f"{metric}_optimo": float(stats.loc[alpha_opt, "metrica_media"]),
            "se_centrado_en_optimo": float(se_opt),
            "alphas_en_meseta": sorted(float(a) for a in meseta.index),
            "optimo_es_interior": optimo_es_interior,
            "mejora_sobre_mejor_extremo": mejora_sobre_extremos,
            "extremo_en_meseta": extremo_en_meseta,
            f"{metric}_bayesiano_puro": float(metrica_puros.get("bayesiano", np.nan)),
            f"{metric}_difuso_puro": float(metrica_puros.get("difuso", np.nan)),
        })

    return pd.DataFrame(resultados).sort_values("geometria").reset_index(drop=True)


if __name__ == "__main__":

    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS_DIR / "csv_alpha_tsk"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Ejecutando barrido de alpha")
    df = run_alpha_sweep(verbose=True)
    output_path = out_dir / "resultados_alpha_tsk_sweep.csv"
    df.to_csv(output_path, index=False)
    print(f"\nGuardado en {output_path}")
    print(f"Total filas: {len(df)}")

    seleccion = select_alpha_por_geometria(df, metric=SELECTION_METRIC)
    seleccion.to_csv(out_dir / "alpha_tsk_seleccionado_por_geometria.csv", index=False)
    sentido = "menor es mejor" if METRIC_LOWER_IS_BETTER[SELECTION_METRIC] else "mayor es mejor"
    print(f"\nAlpha elegido por geometria ({SELECTION_METRIC}, {sentido}, meseta = 1 SE del optimo):")
    print(seleccion.to_string(index=False))

    # Si coinciden los criterios o divergen, estamos ante un indicio de la robustez de la eleccion.
    seleccion_acc = select_alpha_por_geometria(df, metric="accuracy")
    print("\n[referencia, NO usado para seleccionar] alpha que habria elegido el criterio antiguo (accuracy):")
    print(seleccion_acc[["geometria", "alpha"]].to_string(index=False))