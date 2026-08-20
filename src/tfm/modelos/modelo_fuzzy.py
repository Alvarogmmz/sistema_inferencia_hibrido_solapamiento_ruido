"""
Clsificador basado en un sistema de inferencia difusa 
Takagi-Sugeno de primer orden adaptado a clasificacion.
"""

import numpy as np

VALID_DEFUZZIFICATION = ("normalized", "softmax")


def tsk_scores_to_proba(scores: np.ndarray,defuzzification: str = "normalized",proba_floor: float = 0.0,) -> np.ndarray:
    """Combierte la salidas de TSK en probabilidades por clase
    """
    if defuzzification not in VALID_DEFUZZIFICATION:
        raise ValueError(
            f"defuzzification debe ser uno de {VALID_DEFUZZIFICATION}, "
            f"recibido {defuzzification!r}."
        )
    if not 0.0 <= proba_floor < 0.5:
        raise ValueError(
            f"proba_floor debe estar en [0, 0.5), recibido {proba_floor}. ")

    if defuzzification == "softmax":
        # Restar el maximo por fila evita que la exponencial se desborde
        shifted = scores - scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        return exp_scores / exp_scores.sum(axis=1, keepdims=True)

    # Se ajusta al mismo rango 0-1 contra el que se ajusta el modelo
    clipped = np.clip(scores, 0.0, 1.0)

    if proba_floor > 0.0:
        clipped = np.maximum(clipped, proba_floor)

    totals = clipped.sum(axis=1, keepdims=True)
    # si niunguna clase supero el 0, el sistema no sabe nada de esa zona
    degenerate = totals[:, 0] <= 0.0
    safe_totals = np.where(totals == 0.0, 1.0, totals)
    proba = clipped / safe_totals
    if np.any(degenerate):
        proba[degenerate] = 1.0 / scores.shape[1]
    return proba


class TSKClassifier:
    """Clasificador Takagi-Sugeno de primer orden

    Attributes:
        n_mfs_per_feature: conjuntos difusos por feature.
        ridge: regularizacion del ajuste por minimos cuadrados.
        overlap_factor: anchura de las gaussianas como multiplo de la
            distancia entre centros.
        defuzzification: "normalized" o "softmax".
        proba_floor: suelo de probabilidad por clase, solo en "normalized".
    """

    def __init__(
        self,
        n_mfs_per_feature: int = 3,
        ridge: float = 1e-3,
        overlap_factor: float = 1.0,
        defuzzification: str = "normalized",
        proba_floor: float = 0.0,
    ):
        if n_mfs_per_feature < 2:
            raise ValueError(
                "n_mfs_per_feature debe ser >= 2"
            )
        if ridge < 0:
            raise ValueError("ridge debe ser >= 0")
        if overlap_factor <= 0:
            raise ValueError("overlap_factor debe ser > 0")
        if defuzzification not in VALID_DEFUZZIFICATION:
            raise ValueError(
                f"defuzzification debe ser uno de {VALID_DEFUZZIFICATION}, "
                f"recibido {defuzzification!r}."
            )
        if not 0.0 <= proba_floor < 0.5:
            raise ValueError(f"proba_floor debe estar en [0, 0.5), recibido {proba_floor}")

        self.n_mfs_per_feature = n_mfs_per_feature
        self.ridge = ridge
        self.overlap_factor = overlap_factor
        self.defuzzification = defuzzification
        self.proba_floor = proba_floor

        self._classes: np.ndarray | None = None
        self._centers: list[np.ndarray] | None = None
        self._sigmas: list[float] | None = None
        self._rule_indices: np.ndarray | None = None
        self._consequent_params: dict | None = None


    def _fuzzify(self, X: np.ndarray) -> list[np.ndarray]:
        """Pertenencia de cada muestra a cada conjunto difuso"""
        memberships = []
        for j in range(X.shape[1]):
            c = self._centers[j]
            sigma = self._sigmas[j]
            diff = X[:, j : j + 1] - c[None, :]
            mu = np.exp(-(diff**2) / (2.0 * sigma**2))
            memberships.append(mu)
        return memberships

    def _rule_firing_strengths(self, X: np.ndarray) -> np.ndarray:
        """Activacion normalizada de cada regla para cada muestra."""
        memberships = self._fuzzify(X)
        n_samples = X.shape[0]
        n_rules = self._rule_indices.shape[0]

        firing = np.ones((n_samples, n_rules))
        for j in range(X.shape[1]):
            mf_idx_j = self._rule_indices[:, j]
            firing *= memberships[j][:, mf_idx_j]

        totals = firing.sum(axis=1, keepdims=True)
        safe_totals = np.where(totals == 0, 1.0, totals)
        firing_norm = firing / safe_totals

        zero_mask = totals[:, 0] == 0
        if np.any(zero_mask):
            # Un punto muy alejado que no activa se hace reparto uniforme
            firing_norm[zero_mask] = 1.0 / n_rules
        return firing_norm

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TSKClassifier":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self._classes = np.unique(y)
        n_features = X.shape[1]

        #Antecedente: particion en rejilla por feature
        self._centers = []
        self._sigmas = []
        for j in range(n_features):
            lo, hi = float(X[:, j].min()), float(X[:, j].max())
            if hi <= lo:
                hi = lo + 1.0
            centers_j = np.linspace(lo, hi, self.n_mfs_per_feature)
            spacing = centers_j[1] - centers_j[0] if self.n_mfs_per_feature > 1 else (hi - lo)
            self._centers.append(centers_j)
            self._sigmas.append(self.overlap_factor * spacing)

        #Una regla por combinacion
        grids = np.meshgrid(
            *[np.arange(self.n_mfs_per_feature) for _ in range(n_features)], indexing="ij"
        )
        self._rule_indices = np.stack([g.ravel() for g in grids], axis=1)
        n_rules = self._rule_indices.shape[0]


        w = self._rule_firing_strengths(X) 
        x_aug = np.hstack([np.ones((X.shape[0], 1)), X])
        design_blocks = [w[:, [i]] * x_aug for i in range(n_rules)]
        design = np.hstack(design_blocks)

        gram = design.T @ design + self.ridge * np.eye(design.shape[1])

        self._consequent_params = {}
        for k in self._classes:
            target = (y == k).astype(float)
            rhs = design.T @ target
            params = np.linalg.solve(gram, rhs)
            self._consequent_params[k] = params.reshape(n_rules, n_features + 1)

        return self

    # ------------------------------------------------------------------
    # Prediccion
    # ------------------------------------------------------------------

    def decision_scores(self, X: np.ndarray) -> np.ndarray:
        """Salida cruda del sistema difuso, antes de convertirla en
        probabilidades.
        """
        if self._classes is None:
            raise RuntimeError("El modelo no ha sido entrenado.")

        X = np.asarray(X, dtype=float)
        w = self._rule_firing_strengths(X)
        x_aug = np.hstack([np.ones((X.shape[0], 1)), X])

        scores = np.zeros((X.shape[0], len(self._classes)))
        for ci, k in enumerate(self._classes):
            params = self._consequent_params[k]
            rule_outputs = x_aug @ params.T
            scores[:, ci] = np.sum(w * rule_outputs, axis=1)
        return scores

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probabilidad por clase, segun el modo de `defuzzification`."""
        scores = self.decision_scores(X)
        return tsk_scores_to_proba(
            scores, defuzzification=self.defuzzification, proba_floor=self.proba_floor
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Clase predicha.
        """
        proba = self.predict_proba(X)
        idx = np.argmax(proba, axis=1)
        return self._classes[idx]

    # ------------------------------------------------------------------
    # Trazabilidad / complejidad del modelo
    # ------------------------------------------------------------------

    def n_rules(self) -> int:
        """Numero de reglas del sistema."""
        if self._rule_indices is None:
            raise RuntimeError("El modelo no ha sido entrenado.")
        return int(self._rule_indices.shape[0])

    def n_consequent_params(self) -> int:
        """Parametros totales del consecuente..
        """
        if self._rule_indices is None or self._consequent_params is None:
            raise RuntimeError("El modelo no ha sido entrenado.")
        n_rules, n_features = self._rule_indices.shape
        return int(n_rules * (n_features + 1) * len(self._classes))