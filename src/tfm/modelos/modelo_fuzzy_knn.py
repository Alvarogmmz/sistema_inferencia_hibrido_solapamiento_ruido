"""
Clasificador Fuzzy K-Nearest Neighbors. Es un metodo local y sin supuestos 
sobre la forma de los datos: para decidir la clase de un punto solo mira 
sus k vecinos mas cercanos entre los datos de entrenamiento, dando mas 
peso a los que estan mas cerca. En vez de devolver una etiqueta a secas, 
devuelve un grado de pertenencia a cada clase, que es lo que permite 
fusionarlo con la salida del modelo bayesiano.

Modelo no utilizado finalmente en el proyecto pero lo dejo por que ya 
lo he hecho
"""

import numpy as np
from scipy.spatial.distance import cdist


def _fuzzy_knn_proba_from_distances(dist: np.ndarray,y_train: np.ndarray,classes: np.ndarray,
                                    k: int,m: float,eps: float = 1e-12,):
    """Calcula la pertenencia a cada clase partiendo de unas distancias ya
    calculadas.
    """
    n_query = dist.shape[0]
    n_classes = len(classes)
    proba = np.zeros((n_query, n_classes))
    exponent = 2.0 / (m - 1.0)


    nn_idx = np.argpartition(dist, kth=k - 1, axis=1)[:, :k]

    for q in range(n_query):
        idx = nn_idx[q]
        d = dist[q, idx]
        neighbor_labels = y_train[idx]

        zero_mask = d <= eps
        if np.any(zero_mask):

            w = zero_mask.astype(float)
        else:
            w = 1.0 / (d**exponent)

        w_sum = w.sum()
        for ci, c in enumerate(classes):
            crisp_membership = (neighbor_labels == c).astype(float)
            proba[q, ci] = np.sum(crisp_membership * w) / w_sum

    return proba


class FuzzyKNNClassifier:
    """Clasificador Fuzzy-KNN, en el que cada vecino vota entero por su propia
    clase """

    def __init__(self, n_neighbors: int = 31, m: float = 4.0, eps: float = 1e-12):
        
        if n_neighbors < 1:
            raise ValueError("n_neighbors debe ser >= 1")
        if m <= 1.0:
            raise ValueError("m debe ser > 1")
        self.n_neighbors = n_neighbors
        self.m = m
        self.eps = eps
        self._X_train: np.ndarray | None = None
        self._y_train: np.ndarray | None = None
        self._classes: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Guarda los datos de entrenamiento."""
        self._X_train = np.asarray(X, dtype=float)
        self._y_train = np.asarray(y)
        self._classes = np.unique(y)
        if self.n_neighbors > len(self._y_train):
            raise ValueError(
                f"n_neighbors={self.n_neighbors} es mayor que el numero de "
                f"muestras de entrenamiento ({len(self._y_train)})."
            )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Devuelve el grado de pertenencia de cada punto a cada clase."""
        if self._X_train is None:
            raise RuntimeError("El modelo no ha sido entrenado")

        X = np.asarray(X, dtype=float)
        dist = cdist(X, self._X_train, metric="euclidean")
        return _fuzzy_knn_proba_from_distances(
            dist, self._y_train, self._classes, self.n_neighbors, self.m, self.eps
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        idx = np.argmax(proba, axis=1)
        return self._classes[idx]