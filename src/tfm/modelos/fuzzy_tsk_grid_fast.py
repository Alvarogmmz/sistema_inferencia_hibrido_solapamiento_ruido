"""
Version acelerada del ajuste de TSK, usada solo para el barrido de
hiperparametros de eleccion_tsk.py. El modelo del pipeline sigue siendo
TSKClassifier; este modulo produce exactamente los mismos numeros, y
test_equivalencia() lo comprueba.
"""

import numpy as np

from modelos.modelo_fuzzy import tsk_scores_to_proba


def tsk_antecedent(X: np.ndarray, n_mfs_per_feature: int, overlap_factor: float):
    """Centros, sigmas y matriz de indices de regla -- identico al
    calculo que hace TSKClassifier.fit() al construir el antecedente,
    expuesto aqui como funcion pura para poder reutilizarlo."""
    n_features = X.shape[1]
    centers, sigmas = [], []
    for j in range(n_features):
        lo, hi = float(X[:, j].min()), float(X[:, j].max())
        if hi <= lo:
            hi = lo + 1.0
        centers_j = np.linspace(lo, hi, n_mfs_per_feature)
        spacing = centers_j[1] - centers_j[0] if n_mfs_per_feature > 1 else (hi - lo)
        centers.append(centers_j)
        sigmas.append(overlap_factor * spacing)

    grids = np.meshgrid(*[np.arange(n_mfs_per_feature) for _ in range(n_features)], indexing="ij")
    rule_indices = np.stack([g.ravel() for g in grids], axis=1)
    return centers, sigmas, rule_indices


def tsk_firing_strengths(X: np.ndarray, centers, sigmas, rule_indices: np.ndarray) -> np.ndarray:
    """Grado de activacion normalizado de cada regla -- identico a
    TSKClassifier._rule_firing_strengths, como funcion pura."""
    n_samples = X.shape[0]
    n_rules = rule_indices.shape[0]

    memberships = []
    for j in range(X.shape[1]):
        diff = X[:, j : j + 1] - centers[j][None, :]
        memberships.append(np.exp(-(diff**2) / (2.0 * sigmas[j] ** 2)))

    firing = np.ones((n_samples, n_rules))
    for j in range(X.shape[1]):
        firing *= memberships[j][:, rule_indices[:, j]]

    totals = firing.sum(axis=1, keepdims=True)
    safe_totals = np.where(totals == 0, 1.0, totals)
    firing_norm = firing / safe_totals
    zero_mask = totals[:, 0] == 0
    if np.any(zero_mask):
        firing_norm[zero_mask] = 1.0 / n_rules
    return firing_norm


def tsk_grid_vectorized(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    classes: np.ndarray,
    n_mfs_levels: list[int],
    ridge_levels: list[float],
    overlap_factor: float = 1.0,
    defuzzification: str = "normalized",
    proba_floor: float = 0.0,
) -> dict[tuple[int, float], np.ndarray]:
    """Barre TODAS las combinaciones (n_mfs_per_feature, ridge), calculando
    el antecedente UNA vez por n_mfs y reutilizandolo para todos los
    ridge. Devuelve {(n_mfs, ridge): proba_test (n_test, n_classes)}.

    Args:
        defuzzification: se propaga tal cual a tsk_scores_to_proba. DEBE
            coincidir con el modo que usara el pipeline (main_tsk.py); en
            caso contrario se estarian eligiendo hiperparametros para un
            modelo distinto del que luego se ejecuta.
        proba_floor: idem, solo aplica en modo "normalized".
    """
    n_features = X_train.shape[1]
    results = {}

    for n_mfs in n_mfs_levels:
        centers, sigmas, rule_indices = tsk_antecedent(X_train, n_mfs, overlap_factor)
        n_rules = rule_indices.shape[0]

        w_train = tsk_firing_strengths(X_train, centers, sigmas, rule_indices)
        w_test = tsk_firing_strengths(X_test, centers, sigmas, rule_indices)

        x_aug_train = np.hstack([np.ones((X_train.shape[0], 1)), X_train])
        x_aug_test = np.hstack([np.ones((X_test.shape[0], 1)), X_test])

        design_blocks = [w_train[:, [i]] * x_aug_train for i in range(n_rules)]
        design = np.hstack(design_blocks)
        gram_base = design.T @ design
        rhs_by_class = {k: design.T @ (y_train == k).astype(float) for k in classes}
        identity = np.eye(design.shape[1])

        for ridge in ridge_levels:
            gram = gram_base + ridge * identity
            scores = np.zeros((X_test.shape[0], len(classes)))
            for ci, k in enumerate(classes):
                params = np.linalg.solve(gram, rhs_by_class[k]).reshape(n_rules, n_features + 1)
                rule_outputs = x_aug_test @ params.T
                scores[:, ci] = np.sum(w_test * rule_outputs, axis=1)

            # Misma funcion que usa TSKClassifier.predict_proba: la
            # equivalencia entre barrido y pipeline queda garantizada por
            # construccion, no por inspeccion visual de dos bloques de
            # codigo gemelos.
            results[(n_mfs, ridge)] = tsk_scores_to_proba(
                scores, defuzzification=defuzzification, proba_floor=proba_floor
            )

    return results


def test_equivalencia(n_train=200, n_test=80, seed=0):
    """Compara tsk_grid_vectorized contra TSKClassifier (fit+predict_proba
    directo) en una rejilla de (n_mfs, ridge) y en LOS DOS modos de
    defuzzificacion. Lanza AssertionError si hay cualquier discrepancia
    > 1e-8."""
    from modelos.modelo_fuzzy import VALID_DEFUZZIFICATION, TSKClassifier

    rng = np.random.default_rng(seed)
    X_train = rng.uniform(-3, 3, size=(n_train, 2))
    y_train = (X_train[:, 0] + 0.5 * X_train[:, 1] > 0).astype(int)
    X_test = rng.uniform(-3, 3, size=(n_test, 2))
    classes = np.array([0, 1])

    n_mfs_levels = [2, 3, 5]
    ridge_levels = [1e-4, 1e-2, 1.0]

    n_checks = 0
    max_diff_global = 0.0
    for defuzz in VALID_DEFUZZIFICATION:
        fast = tsk_grid_vectorized(
            X_train, y_train, X_test, classes, n_mfs_levels, ridge_levels,
            overlap_factor=1.0, defuzzification=defuzz,
        )
        for n_mfs in n_mfs_levels:
            for ridge in ridge_levels:
                model = TSKClassifier(
                    n_mfs_per_feature=n_mfs, ridge=ridge, overlap_factor=1.0,
                    defuzzification=defuzz,
                )
                model.fit(X_train, y_train)
                diff = np.max(np.abs(model.predict_proba(X_test) - fast[(n_mfs, ridge)]))
                max_diff_global = max(max_diff_global, diff)
                n_checks += 1
                assert diff < 1e-8, (
                    f"Discrepancia en n_mfs={n_mfs}, ridge={ridge}, "
                    f"defuzzification={defuzz}: max_diff={diff}"
                )

    print(f"Equivalencia verificada en {n_checks} combinaciones (n_mfs, ridge, defuzzification).")
    print(f"Diferencia maxima absoluta frente a TSKClassifier: {max_diff_global:.2e}")


if __name__ == "__main__":
    test_equivalencia()