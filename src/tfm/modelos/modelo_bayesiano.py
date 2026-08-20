"""
Clasificador bayesiano generativo, modela como se distribuyen los datos de
cada clase y despues aplica el teorema de Bayes para decidir a cual pertenece
un punto nuevo.

De cada clase no estima una media y una covarianza fijas, sino una
distribucion sobre cuales pueden ser, partiendo de un prior
Normal-Inversa-Wishart.
"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import multivariate_t


@dataclass
class NIWPrior:
    """Lo que el modelo supone sobre cada clase antes de ver ningun dato."""

    m0: np.ndarray
    kappa0: float
    nu0: float
    psi0: np.ndarray

    @classmethod
    def weakly_informative(cls, dim: int = 2, prior_scale: float = 1.0) -> "NIWPrior":
        """Prior debilmente informativo por defecto"""
        return cls(
            m0=np.zeros(dim),
            kappa0=1.0,
            nu0=dim + 2.0,
            psi0=prior_scale * np.eye(dim),
        )


class _ClassPosterior:
    """Lo que se sabe del centro y la dispersion de una clase despues de
    combinar el prior con sus datos de entrenamiento.."""

    def __init__(self, X_class: np.ndarray, prior: NIWPrior):
        n, d = X_class.shape
        xbar = X_class.mean(axis=0)
        S = (X_class - xbar).T @ (X_class - xbar)

        #actualizacion conjugada NIW
        self.kappa_n = prior.kappa0 + n
        self.nu_n = prior.nu0 + n
        self.m_n = (prior.kappa0 * prior.m0 + n * xbar) / self.kappa_n
        diff = (xbar - prior.m0).reshape(-1, 1)
        self.psi_n = (
            prior.psi0
            + S
            + (prior.kappa0 * n / self.kappa_n) * (diff @ diff.T)
        )
        self.n = n
        self.d = d

    def predictive_distribution(self):
        """Devuelve la distribucion con la que se evalua un punto nuevo. Es una t de student"""
        d = self.d
        df = self.nu_n - d + 1
        scale = self.psi_n * (self.kappa_n + 1) / (self.kappa_n * df)
        return multivariate_t(loc=self.m_n, shape=scale, df=df)


class BayesianGDAClassifier:
    """Clasificador bayesiano generativo: ajusta una distribucion por clase y
    decide con el teorema de Bayes."""

    def __init__(self, prior: NIWPrior | None = None):
        self.prior = prior
        self._posteriors: dict[int, _ClassPosterior] = {}
        self._class_priors: dict[int, float] = {}
        self._classes: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BayesianGDAClassifier":
        self._classes = np.unique(y)
        d = X.shape[1]
        prior = self.prior if self.prior is not None else NIWPrior.weakly_informative(dim=d)

        n_total = len(y)
        for k in self._classes:
            X_k = X[y == k]
            self._posteriors[k] = _ClassPosterior(X_k, prior)
            self._class_priors[k] = len(X_k) / n_total
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probabilidad de cada clase para cada punto, combinando lo probable
        que es el punto bajo cada clase con lo frecuente que es esa clase."""
        if self._classes is None:
            raise RuntimeError("El modelo no ha sido entrenado.")

        densities = np.zeros((X.shape[0], len(self._classes)))
        for i, k in enumerate(self._classes):
            dist = self._posteriors[k].predictive_distribution()
            densities[:, i] = self._class_priors[k] * dist.pdf(X)

        totals = densities.sum(axis=1, keepdims=True)

        safe_totals = np.where(totals[:, 0] == 0, 1.0, totals[:, 0])
        proba = densities / safe_totals[:, None]
        zero_mask = totals[:, 0] == 0
        if np.any(zero_mask):
            proba[zero_mask] = 1.0 / len(self._classes)
        return proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        idx = np.argmax(proba, axis=1)
        return self._classes[idx]