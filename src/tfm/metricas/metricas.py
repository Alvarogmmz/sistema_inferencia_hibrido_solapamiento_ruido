"""
Metricas de evaluacion del TFM. Como los tres modelos devuelven un grado de
confianza por clase y no solo una etiqueta, se usan metricas de clasificacion
probabilistica en vez de MSE/MAE
"""

import json

import numpy as np

# Numero de intervalos de confianza por defecto
N_CALIBRATION_BINS = 10


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


def brier_score(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> float:
    """Puntuacion de Brier multiclase.
    """
    y_onehot = np.zeros_like(proba)
    for i, c in enumerate(classes):
        y_onehot[:, i] = (y_true == c).astype(float)
    return float(np.mean(np.sum((proba - y_onehot) ** 2, axis=1)))


def log_loss(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray, eps: float = 1e-12) -> float:
    """Log-loss multiclase. La probabilidad se recorta a [eps, 1-eps] porque
    un modelo puede declarar certeza total y el logaritmo de 0 no existe."""
    proba_clipped = np.clip(proba, eps, 1 - eps)
    y_idx = np.array([np.where(classes == yi)[0][0] for yi in y_true])
    picked = proba_clipped[np.arange(len(y_true)), y_idx]
    return float(-np.mean(np.log(picked)))


def gap_to_bayes_error(y_true: np.ndarray, y_pred: np.ndarray, bayes_error: float) -> float:
    """Cuanto se aleja el modelo del error teorico de ese escenario."""
    model_error = 1.0 - accuracy(y_true, y_pred)
    return float(model_error - bayes_error)


def _positive_class_scores(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deja el problema en una sola probabilidad: la de la ultima clase.
    """
    if len(classes) != 2:
        raise ValueError("La descomposicion de Murphy implementada aqui es binaria ")
    pos_idx = len(classes) - 1
    p = np.asarray(proba)[:, pos_idx].astype(float)
    o = (np.asarray(y_true) == classes[pos_idx]).astype(float)
    return p, o


def calibration_bin_stats(
    y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray,
    n_bins: int = N_CALIBRATION_BINS,
) -> dict:
    """Conteos por intervalo de confianza, en un formato que se puede sumar
    entre repeticiones.
    """
    p, o = _positive_class_scores(y_true, proba, classes)
    # El clip evita que un p=1.0 exacto se salga del ultimo intervalo.
    bin_idx = np.clip((p * n_bins).astype(int), 0, n_bins - 1)

    counts = np.bincount(bin_idx, minlength=n_bins).astype(float)
    sum_pred = np.bincount(bin_idx, weights=p, minlength=n_bins)
    sum_obs = np.bincount(bin_idx, weights=o, minlength=n_bins)

    return {
        "n_bins": n_bins,
        "counts": counts,
        "sum_pred": sum_pred,
        "sum_obs": sum_obs,
        "n_total": float(len(p)),
        "sum_obs_total": float(o.sum()),
    }


def brier_decomposition(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray,n_bins: int = N_CALIBRATION_BINS,) -> dict:
    """Descomposicion de Murphy del Brier score binario. BS = fiabilidad - resolucion + incertidumbre.

    Formulas:

        fiabilidad    = (1/N) * suma_k n_k * (pred_k - obs_k)^2
        resolucion    = (1/N) * suma_k n_k * (obs_k - obs_base)^2
        incertidumbre = obs_base * (1 - obs_base)
    """
    p, o = _positive_class_scores(y_true, proba, classes)
    stats = calibration_bin_stats(y_true, proba, classes, n_bins=n_bins)

    counts = stats["counts"]
    n_total = stats["n_total"]
    obs_base = stats["sum_obs_total"] / n_total

    nonempty = counts > 0
    pred_k = np.zeros(n_bins)
    obs_k = np.zeros(n_bins)
    pred_k[nonempty] = stats["sum_pred"][nonempty] / counts[nonempty]
    obs_k[nonempty] = stats["sum_obs"][nonempty] / counts[nonempty]

    reliability = float(np.sum(counts[nonempty] * (pred_k[nonempty] - obs_k[nonempty]) ** 2) / n_total)
    resolution = float(np.sum(counts[nonempty] * (obs_k[nonempty] - obs_base) ** 2) / n_total)
    uncertainty = float(obs_base * (1.0 - obs_base))

    # Se calcula sin intervalos
    brier_binary = float(np.mean((p - o) ** 2))
    brier_from_decomp = reliability - resolution + uncertainty

    return {
        "reliability": reliability,
        "resolution": resolution,
        "uncertainty": uncertainty,
        "brier_binary": brier_binary,
        "brier_from_decomposition": float(brier_from_decomp),
        "decomposition_residual": float(brier_binary - brier_from_decomp),
        "brier_multiclass_equivalent": float(2.0 * brier_binary),
    }


def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray,n_bins: int = N_CALIBRATION_BINS,) -> float:
    """Desviacion media entre la confianza que declara el modelo y la
    frecuencia real con que acierta.

        ECE = (1/N) * suma_k n_k * |pred_k - obs_k|
    """
    stats = calibration_bin_stats(y_true, proba, classes, n_bins=n_bins)
    counts = stats["counts"]
    nonempty = counts > 0
    pred_k = stats["sum_pred"][nonempty] / counts[nonempty]
    obs_k = stats["sum_obs"][nonempty] / counts[nonempty]
    return float(np.sum(counts[nonempty] * np.abs(pred_k - obs_k)) / stats["n_total"])


def calibration_bins_to_json(stats: dict) -> str:
    """Empaqueta los bins en un JSON que cabe en una sola columna del CSV.
    """
    return json.dumps({
        "n_bins": int(stats["n_bins"]),
        "counts": [int(c) for c in stats["counts"]],
        "sum_pred": [round(float(v), 4) for v in stats["sum_pred"]],
        "sum_obs": [int(v) for v in stats["sum_obs"]],
    })


def pool_calibration_bins(json_series) -> dict:
    """Junta los bins de varias repeticiones y devuelve la curva de
    calibracion resultante.
    """
    counts = None
    sum_pred = None
    sum_obs = None
    n_bins = None

    for raw in json_series.dropna():
        d = json.loads(raw) if isinstance(raw, str) else raw
        if counts is None:
            n_bins = int(d["n_bins"])
            counts = np.zeros(n_bins)
            sum_pred = np.zeros(n_bins)
            sum_obs = np.zeros(n_bins)
        counts += np.asarray(d["counts"], dtype=float)
        sum_pred += np.asarray(d["sum_pred"], dtype=float)
        sum_obs += np.asarray(d["sum_obs"], dtype=float)

    if counts is None:
        raise ValueError("No hay bins de calibracion que agregar.")

    n_total = counts.sum()
    obs_base = sum_obs.sum() / n_total
    nonempty = counts > 0

    conf = np.full(n_bins, np.nan)
    obs = np.full(n_bins, np.nan)
    conf[nonempty] = sum_pred[nonempty] / counts[nonempty]
    obs[nonempty] = sum_obs[nonempty] / counts[nonempty]

    reliability = float(np.sum(counts[nonempty] * (conf[nonempty] - obs[nonempty]) ** 2) / n_total)
    resolution = float(np.sum(counts[nonempty] * (obs[nonempty] - obs_base) ** 2) / n_total)
    uncertainty = float(obs_base * (1.0 - obs_base))

    edges = np.linspace(0, 1, n_bins + 1)
    return {
        "bin_center": (edges[:-1] + edges[1:]) / 2.0,
        "conf": conf,
        "obs": obs,
        "count": counts,
        "n_total": float(n_total),
        "obs_base": float(obs_base),
        "reliability_pooled": reliability,
        "resolution_pooled": resolution,
        "uncertainty_pooled": uncertainty,
    }

def evaluate_model(
    model, X_test: np.ndarray, y_test: np.ndarray, classes: np.ndarray,
    bayes_error: float, n_bins: int = N_CALIBRATION_BINS,
    include_calibration: bool = True,
) -> dict:
    """Calcula todas las metricas de un modelo ya entrenado. Existe para no
    repetir la logica de evaluacion en cada experimento.
    """
    proba = model.predict_proba(X_test)
    y_pred = model.predict(X_test)

    result = {
        "accuracy": accuracy(y_test, y_pred),
        "brier_score": brier_score(y_test, proba, classes),
        "log_loss": log_loss(y_test, proba, classes),
        "gap_to_bayes_error": gap_to_bayes_error(y_test, y_pred, bayes_error),
    }

    if include_calibration:
        decomp = brier_decomposition(y_test, proba, classes, n_bins=n_bins)
        result.update({
            "brier_reliability": decomp["reliability"],
            "brier_resolution": decomp["resolution"],
            "brier_uncertainty": decomp["uncertainty"],
            "brier_binary": decomp["brier_binary"],
            "brier_decomp_residual": decomp["decomposition_residual"],
            "ece": expected_calibration_error(y_test, proba, classes, n_bins=n_bins),
            # Una sola columna de texto por fila
            "calibration_bins": calibration_bins_to_json(
                calibration_bin_stats(y_test, proba, classes, n_bins=n_bins)
            ),
        })

    return result