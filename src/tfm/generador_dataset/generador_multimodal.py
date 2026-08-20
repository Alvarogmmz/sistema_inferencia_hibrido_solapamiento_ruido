"""
Generador de datos sinteticos multimodales, cada clase son dos nubes
gaussianas en esquinas opuestas de un cuadrado, de modo que las dos clases
quedan intercaladas.

    Clase 0: N((+a, +a), sigma^2*I)  y  N((-a, -a), sigma^2*I), peso 1/2 cada una
    Clase 1: N((+a, -a), sigma^2*I)  y  N((-a, +a), sigma^2*I), peso 1/2 cada una"""

from dataclasses import dataclass, replace

import numpy as np
from generador_dataset.generador import _apply_secondary_noise_and_shuffle


@dataclass(frozen=True)
class MultimodalScenarioConfig:
    """Configuracion del escenario multimodal."""

    d: float
    sigma: float = 1.0
    n_samples_per_class: int = 300
    gaussian_noise_std: float = 0.0
    random_state: int = 42

    def __post_init__(self):
        if self.d <= 0:
            raise ValueError(f"d debe ser > 0, recibido {self.d}")
        if self.sigma <= 0:
            raise ValueError(f"sigma debe ser > 0, recibido {self.sigma}")

    @property
    def a(self) -> float:
        """Donde se colocan los 4 componentes"""
        return self.d * self.sigma / 2.0

    @property
    def component_means(self) -> dict[int, list[np.ndarray]]:
        """Media de caad componente de cada clase"""
        a = self.a
        return {
            0: [np.array([a, a]), np.array([-a, -a])],
            1: [np.array([a, -a]), np.array([-a, a])],
        }

    def with_overrides(self, **kwargs) -> "MultimodalScenarioConfig":
        return replace(self, **kwargs)


def _mixture_density(X: np.ndarray, means: list[np.ndarray], sigma: float) -> np.ndarray:
    """Densidad de una mezcla 50/50 de 2 gaussianas con medias conocidas"""
    norm_const = 1.0 / (2.0 * np.pi * sigma**2)
    d2_a = np.sum((X - means[0]) ** 2, axis=1)
    d2_b = np.sum((X - means[1]) ** 2, axis=1)
    dens_a = norm_const * np.exp(-d2_a / (2.0 * sigma**2))
    dens_b = norm_const * np.exp(-d2_b / (2.0 * sigma**2))
    return 0.5 * dens_a + 0.5 * dens_b


def bayes_optimal_decision_multimodal(X: np.ndarray, config: MultimodalScenarioConfig) -> np.ndarray:
    """Regla de decision de bayes conocida para la aproximacion del error
    """
    means = config.component_means
    dens0 = _mixture_density(X, means[0], config.sigma)
    dens1 = _mixture_density(X, means[1], config.sigma)
    return (dens1 > dens0).astype(int)


def bayes_optimal_error_multimodal(config: MultimodalScenarioConfig, n_mc: int = 2_000_000, mc_seed: int = 777) -> float:
    """Estima por Monte Carlo el error de la regla de decision Bayes exacta.
    """
    mc_config = config.with_overrides(n_samples_per_class=n_mc // 2, random_state=mc_seed)
    X, y = generate_samples_multimodal(mc_config, apply_gaussian_noise=False)
    y_pred = bayes_optimal_decision_multimodal(X, config)
    return float(np.mean(y_pred != y))


def generate_samples_multimodal(config: MultimodalScenarioConfig,apply_gaussian_noise: bool = True,):
    """Genera el dataset sintetico del escenario multimodal"""
    rng = np.random.default_rng(config.random_state)
    n = config.n_samples_per_class
    n_a = n // 2
    n_b = n - n_a
    means = config.component_means

    def sample_class(class_means: list[np.ndarray]) -> np.ndarray:
        Xa = rng.normal(loc=class_means[0], scale=config.sigma, size=(n_a, 2))
        Xb = rng.normal(loc=class_means[1], scale=config.sigma, size=(n_b, 2))
        return np.vstack([Xa, Xb])

    X0 = sample_class(means[0])
    X1 = sample_class(means[1])
    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(n), np.ones(n)]).astype(int)

    return _apply_secondary_noise_and_shuffle(
        X, y, rng,
        gaussian_noise_std=config.gaussian_noise_std,
        apply_gaussian_noise=apply_gaussian_noise,
        apply_outliers=False,
    )