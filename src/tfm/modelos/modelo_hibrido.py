"""
Modelo hibrido bayesiano-difuso: combina las probabilidades que da el modelo
bayesiano generativo con los grados de pertenencia que da el componente
difuso, en una unica salida.

El peso de cada uno lo fija alpha, que es el peso del bayesiano:
- alpha = 1 peso completo de bayesiano
- alpha = 0 nada de peso del bayesiano
"""

import numpy as np

from .modelo_bayesiano import BayesianGDAClassifier, NIWPrior
from .modelo_fuzzy_knn import FuzzyKNNClassifier


def fuse_probabilities(
    p_bayes: np.ndarray, p_fuzzy: np.ndarray, alpha: float, fusion: str = "mean"
) -> np.ndarray:
    """Combina las salidas de los dos modelos con el peso indicado y
    normaliza el resultado para que sume 1..
    """
    if fusion == "mean":
        fused = alpha * p_bayes + (1 - alpha) * p_fuzzy
    elif fusion == "product":
        eps = 1e-12
        fused = np.power(p_bayes + eps, alpha) * np.power(p_fuzzy + eps, 1 - alpha)
    else:
        raise ValueError("fusion debe ser 'mean' o 'product'")

    totals = fused.sum(axis=1, keepdims=True)
    return fused / totals


class HybridClassifier:
    """Entrena un modelo bayesiano y uno difuso sobre los mismos datos y
    combina sus salidas al predecir.
    """

    def __init__(self,alpha: float = 0.5,fusion: str = "mean",bayesian_prior: NIWPrior | None = None,
                 fuzzy_n_neighbors: int = 31,fuzzy_m: float = 4.0,fuzzy_model=None,):
        
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha debe estar en [0, 1]")
        if fusion not in ("mean", "product"):
            raise ValueError("fusion debe ser 'mean' o 'product'")

        self.alpha = alpha
        self.fusion = fusion
        self.bayesian_model = BayesianGDAClassifier(prior=bayesian_prior)
        if fuzzy_model is not None:
            self.fuzzy_model = fuzzy_model
        else:
            self.fuzzy_model = FuzzyKNNClassifier(n_neighbors=fuzzy_n_neighbors, m=fuzzy_m)
        self._classes: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HybridClassifier":
        self.bayesian_model.fit(X, y)
        self.fuzzy_model.fit(X, y)
        self._classes = self.bayesian_model._classes
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._classes is None:
            raise RuntimeError("El modelo no ha sido entrenado")

        p_bayes = self.bayesian_model.predict_proba(X)
        p_fuzzy = self.fuzzy_model.predict_proba(X)
        return fuse_probabilities(p_bayes, p_fuzzy, self.alpha, self.fusion)

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        idx = np.argmax(proba, axis=1)
        return self._classes[idx]