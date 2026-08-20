"""
Generador de datos sinteticos en espiral: dos clases dispuestas como dos
brazos paralelos de una misma espiral, separados por una distancia que se
puede controlar. La frontera resultante es curva y se enrolla sobre si misma,
lo que la hace especialmente dificil.
"""

from dataclasses import dataclass, replace

import numpy as np
from generador_dataset.generador import _apply_secondary_noise_and_shuffle
from scipy.stats import norm


@dataclass(frozen=True)
class SpiralScenarioConfig:
    """Configuracion del escenario espiral."""

    d: float
    r_start: float = 10.0
    b: float = 3.5
    n_turns: float = 3.0
    sigma_perp: float = 1.0
    n_samples_per_class: int = 300
    gaussian_noise_std: float = 0.0
    random_state: int = 42

    def __post_init__(self):
        min_r_start = self.sigma_perp * (self.d / 2.0 + 5.0)
        if self.r_start < min_r_start:
            raise ValueError(
                f"r_start={self.r_start} es demasiado pequeño para d={self.d}, sigma_perp={self.sigma_perp}")
        min_pitch = self.sigma_perp * (self.d + 10.0) / (2.0 * np.pi)
        if self.b <= min_pitch:
            raise ValueError(
                f"b={self.b} es demasiado pequeño para d={self.d}, sigma_perp={self.sigma_perp}")

    @property
    def t_max(self) -> float:
        return 2.0 * np.pi * self.n_turns

    def with_overrides(self, **kwargs) -> "SpiralScenarioConfig":
        return replace(self, **kwargs)


def bayes_optimal_error_spiral(config: SpiralScenarioConfig) -> float:
    """Error de Bayes optimo teorico del escenario espiral limpio

        error_Bayes = Phi(-d / 2).
    """
    return float(norm.cdf(-config.d / 2.0))


def _spiral_curve_point(t: np.ndarray, r_start: float, b: float):
    """Punto (x, y) sobre la curva base de la espiral"""
    r = r_start + b * t
    return r * np.cos(t), r * np.sin(t)


def _spiral_tangent_normal(t: np.ndarray, r_start: float, b: float):
    """Vector tangente y normal unitarios a la curva base en t"""
    r = r_start + b * t
    dxdt = b * np.cos(t) - r * np.sin(t)
    dydt = b * np.sin(t) + r * np.cos(t)
    speed = np.sqrt(dxdt**2 + dydt**2)
    tx, ty = dxdt / speed, dydt / speed
    nx, ny = -ty, tx
    return (tx, ty), (nx, ny), speed


def generate_samples_spiral(config: SpiralScenarioConfig,apply_gaussian_noise: bool = True,) -> tuple[np.ndarray, np.ndarray]:
    """Genera el dataset sintetico del escenario espiral."""
    rng = np.random.default_rng(config.random_state)
    n = config.n_samples_per_class
    half_offset = config.d * config.sigma_perp / 2.0

    t0 = rng.uniform(0.0, config.t_max, size=n)
    off0 = rng.normal(loc=-half_offset, scale=config.sigma_perp, size=n)
    t1 = rng.uniform(0.0, config.t_max, size=n)
    off1 = rng.normal(loc=half_offset, scale=config.sigma_perp, size=n)

    cx0, cy0 = _spiral_curve_point(t0, config.r_start, config.b)
    (_, _), (nx0, ny0), _ = _spiral_tangent_normal(t0, config.r_start, config.b)
    X0 = np.column_stack([cx0 + off0 * nx0, cy0 + off0 * ny0])

    cx1, cy1 = _spiral_curve_point(t1, config.r_start, config.b)
    (_, _), (nx1, ny1), _ = _spiral_tangent_normal(t1, config.r_start, config.b)
    X1 = np.column_stack([cx1 + off1 * nx1, cy1 + off1 * ny1])

    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(n), np.ones(n)]).astype(int)

    return _apply_secondary_noise_and_shuffle(
        X, y, rng,
        gaussian_noise_std=config.gaussian_noise_std,
        apply_gaussian_noise=apply_gaussian_noise,
        apply_outliers=False,
    )


def _recover_t_and_offset(
    X: np.ndarray, r_start: float, b: float, t_max: float
) -> tuple[np.ndarray, np.ndarray]:
    """Recupera (t, offset perpendicular) a partir de puntos observados (x, y)
    """
    x, y = X[:, 0], X[:, 1]
    phi = np.mod(np.arctan2(y, x), 2.0 * np.pi)
    rho = np.sqrt(x**2 + y**2)

    max_k = int(np.ceil(t_max / (2.0 * np.pi))) + 1
    best_t0 = np.zeros(len(X))
    best_resid = np.full(len(X), np.inf)
    for k in range(max_k):
        t_candidate = phi + 2.0 * np.pi * k
        r_candidate = r_start + b * t_candidate
        resid = np.abs(r_candidate - rho)
        better = resid < best_resid
        best_t0 = np.where(better, t_candidate, best_t0)
        best_resid = np.where(better, resid, best_resid)


    cx0, cy0 = _spiral_curve_point(best_t0, r_start, b)
    (tx0, ty0), (_, _), speed0 = _spiral_tangent_normal(best_t0, r_start, b)
    rx0, ry0 = x - cx0, y - cy0
    delta_t = (rx0 * tx0 + ry0 * ty0) / speed0
    t_hat = best_t0 + delta_t

    cx1, cy1 = _spiral_curve_point(t_hat, r_start, b)
    (_, _), (nx1, ny1), _ = _spiral_tangent_normal(t_hat, r_start, b)
    rx1, ry1 = x - cx1, y - cy1
    offset_hat = rx1 * nx1 + ry1 * ny1

    return t_hat, offset_hat