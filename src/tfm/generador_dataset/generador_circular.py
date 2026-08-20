"""
Generador de datos sinteticos para el escenario "fronteras circulares"
de Bloque 2, dos clases dispuestas en anillos concentricos.
"""

from dataclasses import dataclass, replace

import numpy as np
from generador_dataset.generador import _apply_secondary_noise_and_shuffle
from scipy.stats import norm


@dataclass(frozen=True)
class CircularScenarioConfig:
    """Configuracion del escenario circular."""

    d: float
    r0: float = 8.0
    sigma_r: float = 1.0
    n_samples_per_class: int = 300
    gaussian_noise_std: float = 0.0
    random_state: int = 42

    def __post_init__(self):
        #Minimo 5 sigmas de diferencia, queda pequeño sino
        if self.r0 < 5 * self.sigma_r:
            raise ValueError(
                f"r0={self.r0} es demasiado pequeño frente a sigma_r=")

    @property
    def r1(self) -> float:
        return self.r0 + self.d * self.sigma_r

    def with_overrides(self, **kwargs) -> "CircularScenarioConfig":
        """Devuelve una copia de la configuracion con los campos
        indicados sobreescritos"""
        return replace(self, **kwargs)


def bayes_optimal_error_circular(config: CircularScenarioConfig) -> float:
    """Error de Bayes optimo teorico del escenario circular limpio

    error_Bayes = Phi(-d / 2)
    """
    return float(norm.cdf(-config.d / 2.0))


def generate_samples_circular(config: CircularScenarioConfig,apply_gaussian_noise: bool = True,) -> tuple[np.ndarray, np.ndarray]:
    """Genera el dataset sintetico del escenario circular
    """
    rng = np.random.default_rng(config.random_state)
    n = config.n_samples_per_class

    radios0 = rng.normal(loc=config.r0, scale=config.sigma_r, size=n)
    thetas0 = rng.uniform(0.0, 2 * np.pi, size=n)
    radios1 = rng.normal(loc=config.r1, scale=config.sigma_r, size=n)
    thetas1 = rng.uniform(0.0, 2 * np.pi, size=n)

    X0 = np.column_stack([radios0 * np.cos(thetas0), radios0 * np.sin(thetas0)])
    X1 = np.column_stack([radios1 * np.cos(thetas1), radios1 * np.sin(thetas1)])
    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(n), np.ones(n)]).astype(int)

    return _apply_secondary_noise_and_shuffle(
        X, y, rng,
        gaussian_noise_std=config.gaussian_noise_std,
        apply_gaussian_noise=apply_gaussian_noise,
        apply_outliers=False,
    )