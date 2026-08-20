"""
Convierte el CSV del barrido de alpha en la figura y la tabla que responden a
la pregunta central del TFM: si merece la pena un estimador hibrido
bayesiano-difuso bajo ruido y solapamiento, o basta con los componentes por
separado.


    python3 figura_curva_alpha.py resultados/csv_alpha_tsk/resultados_alpha_tsk_sweep.csv

"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

#para saber como comparar
METRIC_LOWER_IS_BETTER = {
    "accuracy": False,
    "brier_score": True,
    "log_loss": True,
    "gap_to_bayes_error": True,
}

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "brier_score": "Puntuación Brier",
    "log_loss": "Log-loss",
    "gap_to_bayes_error": "Gap al error de Bayes",
}

#nombres en las columnas
NOISE_LABELS = {
    "gaussian": "ruido gaussiano",
    "outliers": "ruido impulsivo",
    "label_noise": "ruido de etiquetas",
    "heterocedastico_x1": "ruido heteroc. en $x_1$",
    "heterocedastico_x2": "ruido heteroc. en $x_2$",
}

#por tema de 'geometria gaussiano' cambiamos a guiassiana. Tonteria mia
GEOM_LABELS = {"gaussiano": "gaussiana"}

#extremos de alpha
EXTREMO_LABELS = {0.0: "difuso puro (TSK)", 1.0: "bayesiano puro"}


def load_alpha_sweep(csv_path: str) -> pd.DataFrame:
    """Carga el CSV del barrido y comprueba que trae las columnas necesarias.
    """
    df = pd.read_csv(csv_path)
    faltan = {"geometria", "mahalanobis_dist", "noise_type", "noise_level", "repeat", "model", "alpha"} - set(df.columns)
    if faltan:
        raise ValueError(f"Faltan columnas esperadas en el CSV: {faltan}")
    return df


def check_extremos(df: pd.DataFrame, metric: str, tol: float = 1e-9) -> None:
    """Comprueba por pantalla que los extremos de la curva coinciden con los
    modelos puros correspondientes.
    """
    hib = df[df.model == "hibrido"]
    key = ["geometria", "mahalanobis_dist", "noise_type", "noise_level", "repeat"]

    for alpha_ext, model_puro in [(1.0, "bayesiano"), (0.0, "difuso")]:
        sub = hib[np.isclose(hib.alpha, alpha_ext)]
        if sub.empty:
            print(
                f"El CSV no contiene alpha={alpha_ext:g}."
            )
            continue
        puro = df[df.model == model_puro]
        merged = sub.merge(puro, on=key, suffixes=("_hib", "_puro"))
        diff = np.abs(merged[f"{metric}_hib"] - merged[f"{metric}_puro"]).max()
        estado = "OK" if diff < tol else "DISCREPANCIA"
        print(f"extremo alpha={alpha_ext:g} vs '{model_puro}' puro: diferencia max = {diff:.2e}  {estado}\n")


def build_curve_summary(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Resume las repeticiones en un punto por cada combinacion de geometria,
    separacion, nivel de ruido y alpha, con su intervalo de confianza."""
    hib = df[df.model == "hibrido"].copy()
    g = (
        hib.groupby(["geometria", "mahalanobis_dist", "noise_type", "noise_level", "alpha"])[metric]
        .agg(media="mean", std="std", n="count")
        .reset_index()
    )
    g["se"] = g["std"] / np.sqrt(g["n"])
    g["ci95"] = 1.96 * g["se"]
    return g


def build_verdict_table(curve: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Informa, escenario a escenario, si la hibridacion aporta algo.
    """
    lower_is_better = METRIC_LOWER_IS_BETTER[metric]
    filas = []

    claves = ["geometria", "mahalanobis_dist", "noise_type", "noise_level"]
    for clave, sub in curve.groupby(claves):
        sub = sub.set_index("alpha").sort_index()
        extremos = [a for a in (0.0, 1.0) if a in sub.index]
        if not extremos:
            continue

        if lower_is_better:
            alpha_opt = sub["media"].idxmin()
            mejor_extremo = min(extremos, key=lambda a: sub.loc[a, "media"])
            mejora = float(sub.loc[mejor_extremo, "media"] - sub.loc[alpha_opt, "media"])
            separados = bool(
                sub.loc[alpha_opt, "media"] + sub.loc[alpha_opt, "ci95"]
                < sub.loc[mejor_extremo, "media"] - sub.loc[mejor_extremo, "ci95"]
            )
        else:
            alpha_opt = sub["media"].idxmax()
            mejor_extremo = max(extremos, key=lambda a: sub.loc[a, "media"])
            mejora = float(sub.loc[alpha_opt, "media"] - sub.loc[mejor_extremo, "media"])
            separados = bool(
                sub.loc[alpha_opt, "media"] - sub.loc[alpha_opt, "ci95"]
                > sub.loc[mejor_extremo, "media"] + sub.loc[mejor_extremo, "ci95"]
            )

        es_interior = alpha_opt not in (0.0, 1.0)
        filas.append({
            **dict(zip(claves, clave)),
            "metrica": metric,
            "alpha_optimo": float(alpha_opt),
            "optimo_es_interior": es_interior,
            f"{metric}_optimo": float(sub.loc[alpha_opt, "media"]),
            f"{metric}_difuso_puro": float(sub.loc[0.0, "media"]) if 0.0 in sub.index else np.nan,
            f"{metric}_bayesiano_puro": float(sub.loc[1.0, "media"]) if 1.0 in sub.index else np.nan,
            "mejor_extremo": float(mejor_extremo),
            "mejora_sobre_mejor_extremo": mejora,
            "ic_separados": separados,
            "hibridacion_aporta": bool(es_interior and separados),
        })

    return pd.DataFrame(filas).sort_values(claves).reset_index(drop=True)


def plot_alpha_curves(
    curve: pd.DataFrame, metric: str, geometria: str, output_path: str, n_repeats: int
):
    """Dibuja el plot de curva de la métrica frente a alpha, para una geometria dada.
    """
    sub_geo = curve[curve.geometria == geometria]
    if sub_geo.empty:
        return

    d_levels = sorted(sub_geo["mahalanobis_dist"].unique(), reverse=True)
    escenarios = sorted(sub_geo.groupby(["noise_type", "noise_level"]).groups.keys())

    #La cabecera ocupa una altura fija, pero el numero de filas cambia segun la geometria
    header_in = 1.0
    body_in = 3.6 * len(escenarios)
    fig_h = body_in + header_in
    frac_body = body_in / fig_h
    fig, axes = plt.subplots(
        len(escenarios), len(d_levels),
        figsize=(4.0 * len(d_levels), fig_h),
        sharex=True, squeeze=False,
    )

    for row, (noise_type, noise_level) in enumerate(escenarios):
        for col, d in enumerate(d_levels):
            ax = axes[row, col]
            s = sub_geo[
                (sub_geo.noise_type == noise_type)
                & (sub_geo.noise_level == noise_level)
                & (sub_geo.mahalanobis_dist == d)
            ].sort_values("alpha")
            if s.empty:
                continue

            ax.plot(s.alpha, s.media, color="tab:green", marker="o", markersize=4, zorder=2,
                    label="híbrido" if (row == 0 and col == 0) else None)
            ax.fill_between(
                s.alpha, s.media - s.ci95, s.media + s.ci95,
                color="tab:green", alpha=0.20, zorder=1,
                label="IC 95%" if (row == 0 and col == 0) else None,
            )

            # Extremos = modelos puros.
            for alpha_ext, color in [(0.0, "tab:orange"), (1.0, "tab:blue")]:
                fila = s[np.isclose(s.alpha, alpha_ext)]
                if fila.empty:
                    continue
                ax.plot(
                    alpha_ext, fila["media"].iloc[0], marker="s", markersize=9,
                    color=color, zorder=3, linestyle="none",
                    label=EXTREMO_LABELS[alpha_ext] if (row == 0 and col == 0) else None,
                )
                ax.axhline(fila["media"].iloc[0], color=color, linestyle=":", linewidth=1, zorder=0)

            ax.set_title(
                f"{NOISE_LABELS.get(noise_type, noise_type)} = {noise_level:g},  d = {d:g}",
                fontsize=10,
            )
            if col == 0:
                ax.set_ylabel(METRIC_LABELS.get(metric, metric))
            if row == len(escenarios) - 1:
                ax.set_xlabel(r"$\alpha$  (peso del componente bayesiano)")

    #Una sola leyenda para toda la figura
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=10,
               bbox_to_anchor=(0.5, frac_body + 0.55 * (1 - frac_body)),
               framealpha=0.9)

    fig.suptitle(
        f"{METRIC_LABELS.get(metric, metric)} en función del valor "
        r"$\alpha$"
        f" seleccionado en la geometría {GEOM_LABELS.get(geometria, geometria)}",
        fontsize=13, y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, frac_body))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run(csv_path: str, metric: str = "brier_score", output_dir: str | None = None):
    csv_path = Path(csv_path)
    out_dir = Path(output_dir) if output_dir else csv_path.parent
    (out_dir / "figuras").mkdir(parents=True, exist_ok=True)

    df = load_alpha_sweep(str(csv_path))
    n_repeats = df["repeat"].nunique()
    print(f"Cargado {csv_path.name}: {len(df)} filas, {n_repeats} repeticiones.\n")
    print(f"Metrica: {metric} ({'menor es mejor' if METRIC_LOWER_IS_BETTER[metric] else 'mayor es mejor'})")

    print("\nComprobacion de consistencia de los extremos")
    check_extremos(df, metric)

    curve = build_curve_summary(df, metric)
    curve.to_csv(out_dir / f"curva_alpha_puntos_{metric}.csv", index=False)

    veredicto = build_verdict_table(curve, metric)
    veredicto.to_csv(out_dir / f"curva_alpha_resumen_{metric}.csv", index=False)

    print("\nFiguras por geometria")
    for geometria in sorted(df["geometria"].unique()):
        path = out_dir / f"figuras/curva_alpha_{metric}_{geometria}.pdf"
        plot_alpha_curves(curve, metric, geometria, str(path), n_repeats)
        print(f"{path.name}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python3 figura_curva_alpha.py <csv_barrido_alpha> [metrica] [dir_salida]")
        sys.exit(1)
    csv_arg = sys.argv[1]
    metric_arg = sys.argv[2] if len(sys.argv) > 2 else "brier_score"
    out_arg = sys.argv[3] if len(sys.argv) > 3 else None
    run(csv_arg, metric_arg, out_arg)