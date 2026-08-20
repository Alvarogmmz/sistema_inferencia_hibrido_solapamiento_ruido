"""
generador.py

Modulo para la generacion de datos sinteticos del sistema de estimación
en presencia de ruido y solapamiento distribucional.

Se ha optado por una estructura de clasificacion binaria en R, con dos
clases que siguen una distribucion normal, con covarianza compartida:
    C_0 ~ N(mu_0, sigma^2 * I)
    C_1 ~ N(mu_1, sigma^2 * I)
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import norm
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class ScenarioConfig:
    """Clase que contiene la configuración del escenario sintético.
    """

    mahalanobis_dist: float
    sigma2: float = 1.0
    n_samples_per_class: int = 300
    gaussian_noise_std: float = 0.0
    gaussian_noise_std_per_feature: tuple[float, float] | None = None
    outlier_fraction: float = 0.0
    outlier_scale: float = 8.0
    random_state: int = 42

    def __post_init__(self):
        if self.gaussian_noise_std_per_feature is not None:
            if self.gaussian_noise_std > 0:
                raise ValueError("No se puede fijar gaussian_noise_std_per_feature junto con gaussian_noise_std > 0")
            if len(self.gaussian_noise_std_per_feature) != 2:
                raise ValueError("gaussian_noise_std_per_feature debe tener longitud 2 ")

    def with_overrides(self, **kwargs) -> "ScenarioConfig":
        """Devuelve una copia de la configuracion con los campos indicados sobreescritos."""
        return replace(self, **kwargs)


def class_means(config: ScenarioConfig) -> tuple[np.ndarray, np.ndarray]:
    """Calcula mu_0, mu_1 en R^2 separadas por la distancia de Mahalanobis
    especificada en la configuracion.
    """
    sigma = np.sqrt(config.sigma2)
    half_dist = (config.mahalanobis_dist * sigma) / 2.0
    mu0 = np.array([-half_dist, 0.0])
    mu1 = np.array([half_dist, 0.0])
    return mu0, mu1


def bayes_optimal_error(config: ScenarioConfig) -> float:
    """Error de Bayes optimo teorico para el solapamiento puro
    entre las dos gaussianas, sin ruido añadido ni outliers y con clases
    equiprobables.
    """
    return float(norm.cdf(-config.mahalanobis_dist / 2.0))


def bayes_optimal_error_x1_noise(
    mahalanobis_dist: float, sigma2: float, extra_std_x1: float
) -> float:
    """Error de Bayes teorico cuando se añade ruido gaussiano extra sobre x1
    """
    d_m_eff = mahalanobis_dist / np.sqrt(1.0 + (extra_std_x1**2) / sigma2)
    return float(norm.cdf(-d_m_eff / 2.0))


def _apply_secondary_noise_and_shuffle(
    X: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    gaussian_noise_std: float = 0.0,
    gaussian_noise_std_per_feature: tuple[float, float] | None = None,
    outlier_fraction: float = 0.0,
    outlier_range: float = 0.0,
    apply_gaussian_noise: bool = True,
    apply_outliers: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Aplica ruido gaussiano secundario, outliers y barajado, sobre unas features (X, y).
    """
    if apply_gaussian_noise and gaussian_noise_std_per_feature is not None:
        noise_stds = np.asarray(gaussian_noise_std_per_feature, dtype=float)
        if np.any(noise_stds > 0):
            X = X + rng.normal(loc=0.0, scale=noise_stds, size=X.shape)
    elif apply_gaussian_noise and gaussian_noise_std > 0:
        X = X + rng.normal(loc=0.0, scale=gaussian_noise_std, size=X.shape)

    if apply_outliers and outlier_fraction > 0:
        n_total = X.shape[0]
        n_outliers = int(round(outlier_fraction * n_total))
        if n_outliers > 0:
            outlier_idx = rng.choice(n_total, size=n_outliers, replace=False)
            X[outlier_idx] = rng.uniform(
                low=-outlier_range, high=outlier_range, size=(n_outliers, 2)
            )
    perm = rng.permutation(X.shape[0])
    return X[perm], y[perm]


def generate_samples(config: ScenarioConfig,apply_gaussian_noise: bool = True,apply_outliers: bool = True,) -> tuple[np.ndarray, np.ndarray]:
    """Genera un dataset sintetico segun la configuracion dada."""
    rng = np.random.default_rng(config.random_state)
    mu0, mu1 = class_means(config)
    sigma = np.sqrt(config.sigma2)
    n = config.n_samples_per_class

    X0 = rng.normal(loc=mu0, scale=sigma, size=(n, 2))
    X1 = rng.normal(loc=mu1, scale=sigma, size=(n, 2))
    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(n), np.ones(n)]).astype(int)

    return _apply_secondary_noise_and_shuffle(
        X, y, rng,
        gaussian_noise_std=config.gaussian_noise_std,
        gaussian_noise_std_per_feature=config.gaussian_noise_std_per_feature,
        outlier_fraction=config.outlier_fraction,
        outlier_range=config.outlier_scale * sigma,
        apply_gaussian_noise=apply_gaussian_noise,
        apply_outliers=apply_outliers,
    )


def apply_label_noise(
    y: np.ndarray, fraction: float, rng: np.random.Generator
) -> np.ndarray:
    """Aplica ruido de etiquetas simetrico (symmetric label noise)."""
    if not 0.0 <= fraction < 0.5:
        raise ValueError(f"fraction debe estar en [0, 0.5), recibido {fraction}. ")

    y_noisy = y.copy()
    if fraction == 0.0:
        return y_noisy

    n = len(y)
    n_flip = int(round(fraction * n))
    if n_flip == 0:
        return y_noisy

    classes = np.unique(y)
    flip_idx = rng.choice(n, size=n_flip, replace=False)
    for idx in flip_idx:
        other_classes = classes[classes != y[idx]]
        y_noisy[idx] = rng.choice(other_classes)

    return y_noisy


def train_test_split_reproducible(
    X: np.ndarray, y: np.ndarray, test_size: float = 0.3, random_state: int = 0
):
    """Divide el conjutno de datos en train y test
    """

    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )