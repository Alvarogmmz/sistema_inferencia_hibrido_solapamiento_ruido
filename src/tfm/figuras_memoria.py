"""
Genera figuras necesarias para poder analizar los resultados el experimneto.

    python3 figuras_memoria.py resultados/csv/resultados_experimento_tsk.csv
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_COLORS = {"bayesiano": "tab:blue", "difuso": "tab:orange", "hibrido": "tab:green"}
MODEL_LABELS = {"bayesiano": "Bayesiano (GDA)", "difuso": "Difuso (TSK)", "hibrido": "Híbrido"}
MODEL_ORDER = ["bayesiano", "difuso", "hibrido"]

#no se entiende el plot si no se cambian las lineas
MODEL_LINESTYLES = {"bayesiano": "-", "difuso": "--", "hibrido": ":"}
MODEL_MARKERS = {"bayesiano": "o", "difuso": "s", "hibrido": "^"}
JITTER_FRAC = 0.012

GEOMETRIAS = ["gaussiano", "circular", "espiral", "multimodal"]
D_LEVELS = [4.0, 2.0, 1.0, 0.5]

#pdf queda mas bonito en la memoria
FIG_EXT = "pdf"

SEED_FIGURAS = 9000


def _generar(geometria: str, d: float, noise: float, seed: int, n_per_class: int = 300):
    """Genera una muestra de la geometria indicada para ver como son"""
    from generador_dataset.generador import ScenarioConfig, generate_samples
    from generador_dataset.generador_circular import (
        CircularScenarioConfig,
        generate_samples_circular,
    )
    from generador_dataset.generador_espiral import (
        SpiralScenarioConfig,
        generate_samples_spiral,
    )
    from generador_dataset.generador_multimodal import (
        MultimodalScenarioConfig,
        generate_samples_multimodal,
    )
    dispatch = {
        "gaussiano": (ScenarioConfig, generate_samples),
        "circular": (CircularScenarioConfig, generate_samples_circular),
        "espiral": (SpiralScenarioConfig, generate_samples_spiral),
        "multimodal": (MultimodalScenarioConfig, generate_samples_multimodal),
    }
    config_cls, generate_fn = dispatch[geometria]
    kwargs = dict(n_samples_per_class=n_per_class, gaussian_noise_std=noise, random_state=seed)
    if geometria == "gaussiano":
        config = config_cls(mahalanobis_dist=d, **kwargs)
        return generate_fn(config, apply_gaussian_noise=True, apply_outliers=True)
    config = config_cls(d=d, **kwargs)
    return generate_fn(config, apply_gaussian_noise=True)


def _leyenda_modelos(ax, fontsize=9):
    ax.legend(fontsize=fontsize, framealpha=0.9)


def _linea_sin_capacidad(ax, valor=0.5):
    """Linea de referencia que marca el azar"""
    ax.axhline(valor, color="gray", linestyle="-.", linewidth=1.0, zorder=0)


# figura 1

def figura_datasets(output_path: str, noise: float = 0.0):
    """Dibuja una nube de puntos para cada geometria.
    """
    fig, axes = plt.subplots(
        len(GEOMETRIAS), len(D_LEVELS),
        figsize=(3.1 * len(D_LEVELS), 3.0 * len(GEOMETRIAS)), squeeze=False,
    )
    for row, geometria in enumerate(GEOMETRIAS):
        for col, d in enumerate(D_LEVELS):
            ax = axes[row, col]
            X, y = _generar(geometria, d, noise, SEED_FIGURAS, n_per_class=250)
            for cls, color in [(0, "tab:blue"), (1, "tab:red")]:
                m = y == cls
                ax.scatter(X[m, 0], X[m, 1], s=5, alpha=0.55, color=color,
                           label=f"Clase {cls}" if (row == 0 and col == 0) else None)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("equal", adjustable="datalim")
            if row == 0:
                ax.set_title(f"d = {d:g}", fontsize=12)
            if col == 0:
                ax.set_ylabel(geometria, fontsize=12)

    axes[0, 0].legend(fontsize=9, loc="upper right", markerscale=2)
    fig.suptitle("Escenarios sintéticos generados para el experimento", fontsize=13,)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# figura 2

def figura_fronteras(geometria: str, d: float, noise: float, output_path: str, grid_res: int = 220):
    """Pinta como reparte cada modelo la probabilidad por el plano y donde
    traza su frontera, con los tres sobre los mismos datos."""


    from generador_dataset.generador import train_test_split_reproducible
    from main_tsk import (
        TSK_DEFUZZIFICATION,
        TSK_HYPERPARAMS_BY_GEOMETRIA,
        TSK_PROBA_FLOOR,
    )
    from modelos.modelo_bayesiano import BayesianGDAClassifier
    from modelos.modelo_fuzzy import TSKClassifier
    from modelos.modelo_hibrido import HybridClassifier

    X, y = _generar(geometria, d, noise, SEED_FIGURAS)
    X_train, X_test, y_train, y_test = train_test_split_reproducible(X, y, 0.3, SEED_FIGURAS)
    hp = TSK_HYPERPARAMS_BY_GEOMETRIA[geometria]

    def _tsk():
        return TSKClassifier(
            n_mfs_per_feature=hp["n_mfs_per_feature"], ridge=hp["ridge"],
            overlap_factor=hp["overlap_factor"],
            defuzzification=TSK_DEFUZZIFICATION, proba_floor=TSK_PROBA_FLOOR,
        )

    modelos = {
        "bayesiano": BayesianGDAClassifier(),
        "difuso": _tsk(),
        "hibrido": HybridClassifier(alpha=hp["alpha"], fusion="mean", fuzzy_model=_tsk()),
    }

    margen = 0.6
    x1 = np.linspace(X[:, 0].min() - margen, X[:, 0].max() + margen, grid_res)
    x2 = np.linspace(X[:, 1].min() - margen, X[:, 1].max() + margen, grid_res)
    xx, yy = np.meshgrid(x1, x2)
    grid = np.column_stack([xx.ravel(), yy.ravel()])

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), squeeze=False)
    for col, name in enumerate(MODEL_ORDER):
        ax = axes[0, col]
        modelo = modelos[name].fit(X_train, y_train)
        p1 = modelo.predict_proba(grid)[:, 1].reshape(xx.shape)

        im = ax.pcolormesh(xx, yy, p1, cmap="RdBu_r", vmin=0, vmax=1, shading="auto")
        ax.contour(xx, yy, p1, levels=[0.5], colors="black", linewidths=1.8)
        for cls, color in [(0, "tab:blue"), (1, "tab:red")]:
            m = y_test == cls
            ax.scatter(X_test[m, 0], X_test[m, 1], s=9, color=color,
                       edgecolors="white", linewidths=0.3, alpha=0.9)

        acc = float(np.mean(modelo.predict(X_test) == y_test))

        ax.set_title(f"{MODEL_LABELS[name]}\naccuracy = {acc:.3f}", fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])

    cbar = fig.colorbar(im, ax=axes[0, :], fraction=0.02, pad=0.01)
    cbar.set_label("P(Clase 1 | x)")

    fig.suptitle(
        f"Superficie de probabilidad y frontera de decisión de los tres modelos en la geometría {geometria}",
        fontsize=12, y=0.99,
    )
    fig.subplots_adjust(top=0.80)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# figura 3 y 4

def _panel_degradacion(ax, sub: pd.DataFrame, mean_col: str, std_col: str):
    """Dibuja las curvas de los modelos en un panel"""
    niveles = sorted(sub.noise_level.unique())
    rango = (max(niveles) - min(niveles)) or 1.0
    for i, model in enumerate(MODEL_ORDER):
        sm = sub[sub.model == model].sort_values("noise_level")
        if sm.empty:
            continue
        x = sm.noise_level + (i - 1) * JITTER_FRAC * rango
        ax.plot(x, sm[mean_col], marker=MODEL_MARKERS[model], markersize=5,
                linestyle=MODEL_LINESTYLES[model], linewidth=1.6,
                color=MODEL_COLORS[model], label=MODEL_LABELS[model])
        if std_col in sm.columns:
            ax.fill_between(x, sm[mean_col] - sm[std_col], sm[mean_col] + sm[std_col],
                            color=MODEL_COLORS[model], alpha=0.12)


def figura_degradacion_fila(summary: pd.DataFrame, seleccion: pd.DataFrame, output_path: str, titulo: str,
                            metric: str = "brier_score", ylabel: str = "Brier score (menor = mejor)",linea_base: bool = True,):
    """Dibuja cuatro paneles, uno por nivel de separacion entre clases, con
    la metrica frente al nivel de ruido y una curva por modelo.
    """
    mean_col, std_col = f"{metric}_mean", f"{metric}_std"
    
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.8), squeeze=False)
    for k, d in enumerate(D_LEVELS):
        ax = axes[k // 2, k % 2]
        sub_d = seleccion[seleccion.mahalanobis_dist == d]
        _panel_degradacion(ax, sub_d, mean_col, std_col)
        
        lo = float((sub_d[mean_col] - sub_d.get(std_col, 0)).min())
        hi = float((sub_d[mean_col] + sub_d.get(std_col, 0)).max())
        margen_y = 0.08 * (hi - lo) if hi > lo else 0.01
        ax.set_ylim(lo - margen_y, hi + margen_y)
        if linea_base:
            _linea_sin_capacidad(ax)
        ax.set_title(f"d = {d:g}  (solapamiento {'minimo' if d == 4 else 'bajo' if d == 2 else 'alto' if d == 1 else 'severo'})",
                     fontsize=12)
        ax.tick_params(labelsize=10)
        if k // 2 == 1:
            ax.set_xlabel("Nivel de ruido", fontsize=11)
        if k % 2 == 0:
            ax.set_ylabel(ylabel, fontsize=11)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if linea_base:
        from matplotlib.lines import Line2D
        handles.append(Line2D([], [], color="gray", linestyle="-.", linewidth=1))
        labels.append("Sin capacidad predictiva")
    
    fig.suptitle(titulo, fontsize=13, y=0.98)
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=10,
               bbox_to_anchor=(0.5, 0.93), framealpha=0.9)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def figura_heterocedastico(summary: pd.DataFrame, output_path: str,metric: str = "brier_score",ylabel: str = "Brier score (menor = mejor)"):
    """Compara con barras cuatro situaciones de ruido
    """
    mean_col = f"{metric}_mean"
    sub = summary[summary.geometria == "gaussiano"]
    condiciones = [
        ("Sin ruido", ("gaussian", 0.0)),
        ("Ruido en $x_1$ (señal)", ("heterocedastico_x1", 1.5)),
        ("Ruido en $x_2$ (irrelevante)", ("heterocedastico_x2", 1.5)),
        ("Isotrópico", ("gaussian", 1.5)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.8), squeeze=False)
    ancho = 0.26
    xs = np.arange(len(condiciones))
    for k, d in enumerate(D_LEVELS):
        ax = axes[k // 2, k % 2]
        for i, model in enumerate(MODEL_ORDER):
            vals = []
            for _, (nt, nl) in condiciones:
                fila = sub[(sub.noise_type == nt) & (sub.noise_level == nl)
                           & (sub.mahalanobis_dist == d) & (sub.model == model)]
                vals.append(float(fila[mean_col].iloc[0]) if not fila.empty else np.nan)
            ax.bar(xs + (i - 1) * ancho, vals, width=ancho, color=MODEL_COLORS[model],
                   label=MODEL_LABELS[model] if k == 0 else None)
        _linea_sin_capacidad(ax)
        ax.set_xticks(xs)
        ax.set_xticklabels([c for c, _ in condiciones], fontsize=10, rotation=15, ha="right")
        ax.set_title(f"d = {d:g}", fontsize=12)
        if k % 2 == 0:
            ax.set_ylabel(ylabel, fontsize=11)
        if k == 0:
            ax.legend(fontsize=9, framealpha=0.9)

    fig.suptitle(
        "Degradación frente al ruido heterocedástico ($\\sigma_n=1.5$) "
        "en la geometría gaussiana en función del nivel de solapamiento",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


#figura 5

def figura_componente_brier(summary: pd.DataFrame, output_path: str,col_name: str, titulo: str, ylabel: str):
    """Dibuja uno de los componentes del Brier descompuesto, con un panel por
    geometria y una barra por modelo y nivel de separacion.
    """
    if col_name not in summary.columns:
        print(f"  [omitida] {output_path}: el CSV no tiene {col_name}.")
        return
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.8), squeeze=False)
    ancho = 0.26
    xs = np.arange(len(D_LEVELS))
    for k, geometria in enumerate(GEOMETRIAS):
        ax = axes[k // 2, k % 2]
        sub = summary[summary.geometria == geometria]
        
        agg = sub.groupby(["model", "mahalanobis_dist"])[col_name].mean().reset_index()
        for i, model in enumerate(MODEL_ORDER):
            vals = [agg[(agg.model == model) & (agg.mahalanobis_dist == d)][col_name].mean()
                    for d in D_LEVELS]
            ax.bar(xs + (i - 1) * ancho, vals, width=ancho, color=MODEL_COLORS[model],
                   label=MODEL_LABELS[model] if k == 0 else None)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"d={d:g}" for d in D_LEVELS], fontsize=10)
        ax.set_title(geometria, fontsize=12)
        if k % 2 == 0:
            ax.set_ylabel(ylabel, fontsize=11)
        if k == 0:
            ax.legend(fontsize=9, framealpha=0.9)
    fig.suptitle(titulo, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def figura_plano_fiabilidad_resolucion(summary: pd.DataFrame, output_path: str):
    """Cruza en un mismo grafico los dos componentes del Brier: un punto por
    modelo y nivel de separacion, con el tamano del punto indicando cuanto se
    separan las clases.
    """
    req = {"brier_reliability_mean", "brier_resolution_mean"}
    if not req <= set(summary.columns):
        print(f"  [omitida] {output_path}: faltan columnas de calibracion.")
        return
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.6), squeeze=False)
    sizes = {4.0: 110, 2.0: 60, 1.0: 30, 0.5: 14}
    for k, geometria in enumerate(GEOMETRIAS):
        ax = axes[k // 2, k % 2]
        sub = summary[summary.geometria == geometria]
        agg = (sub.groupby(["model", "mahalanobis_dist"])
               [["brier_reliability_mean", "brier_resolution_mean"]].mean().reset_index())
        for model in MODEL_ORDER:
            am = agg[agg.model == model].sort_values("mahalanobis_dist")
            ax.plot(am.brier_resolution_mean, am.brier_reliability_mean,
                    color=MODEL_COLORS[model], linewidth=1.0, alpha=0.7,
                    label=MODEL_LABELS[model] if k == 0 else None)
            for _, r in am.iterrows():
                ax.scatter(r.brier_resolution_mean, r.brier_reliability_mean,
                           s=sizes[r.mahalanobis_dist], color=MODEL_COLORS[model],
                           edgecolors="white", linewidths=0.4, zorder=3)
        ax.axvline(0.01, color="gray", linestyle=":", linewidth=1)
        ax.set_title(geometria, fontsize=12)
        if k // 2 == 1:
            ax.set_xlabel("Resolución $\\rightarrow$ discrimina más", fontsize=10)
        if k % 2 == 0:
            ax.set_ylabel("Fiabilidad $\\rightarrow$ peor calibrado", fontsize=10)
        if k == 0:
            ax.legend(fontsize=8, framealpha=0.9)
    
    fig.suptitle(
        "Plano fiabilidad–resolución por modelo y geometría (tamaño del punto ∝ separación $d$)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# figura6

def figura_diagramas_fiabilidad_geometria(df: pd.DataFrame, geometria: str, output_path: str,d_levels: list[float] | None = None,):
    """Enfrenta la confianza que declara cada modelo con la frecuencia real
    con que acierta, juntando todas las repeticiones.
    """
    from metricas.metricas import pool_calibration_bins

    if "calibration_bins" not in df.columns:
        print("El CSV no tiene 'calibration_bins'.")
        return
    d_levels = d_levels or D_LEVELS
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 10.0),
                             sharex=True, sharey=True, squeeze=False)
    for k, d in enumerate(d_levels):
        ax = axes[k // 2, k % 2]
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
        sub = df[(df.geometria == geometria) & (df.mahalanobis_dist == d)]
        for model in MODEL_ORDER:
            sm = sub[sub.model == model]
            if sm.empty:
                continue
            try:
                pooled = pool_calibration_bins(sm["calibration_bins"])
            except ValueError:
                continue
            ok = pooled["count"] > 0
            ax.plot(pooled["conf"][ok], pooled["obs"][ok],
                    marker=MODEL_MARKERS[model], markersize=4.5,
                    linestyle=MODEL_LINESTYLES[model], linewidth=1.5,
                    color=MODEL_COLORS[model],
                    label=MODEL_LABELS[model] if k == 0 else None)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_title(f"d = {d:g}", fontsize=12)
        if k // 2 == 1:
            ax.set_xlabel("Confianza declarada", fontsize=10)
        if k % 2 == 0:
            ax.set_ylabel("Frecuencia observada", fontsize=10)
        if k == 0:
            ax.legend(fontsize=9, framealpha=0.9)

    fig.suptitle(f"Diagramas de fiabilidad de la geometría {geometria}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)



ESCENARIOS_FRONTERA = [
    ("gaussiano", 2.0, 0.0),
    ("espiral", 1.0, 0.5),
]

EJES_RUIDO_B1 = [
    ("gaussian", "ruido_gaussiano",
     "Degradación frente al ruido gaussiano en la geometría gaussiana en función del nivel de solapamiento"),
    ("outliers", "outliers",
     "Degradación frente al ruido impulsivo en la geometría gaussiana en función del nivel de solapamiento"),
    ("label_noise", "ruido_etiquetas",
     "Degradación frente al ruido de etiquetas en la geometría gaussiana en función del nivel de solapamiento"),
]


def run(csv_path: str | None = None, output_dir: str | None = None, incluir_f1_f2: bool = True):
    out_dir = Path(output_dir) if output_dir else (
        Path(csv_path).parent.parent / "figuras_memoria" if csv_path else Path("resultados/figuras_memoria")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    def ruta(nombre):
        return str(out_dir / f"{nombre}.{FIG_EXT}")

    if incluir_f1_f2:
        print("F1 - Escenarios sinteticos")
        figura_datasets(ruta("F1_datasets"))

        print("F2 - Fronteras de decision")
        for geometria, d, noise in ESCENARIOS_FRONTERA:
            nombre = f"F2_fronteras_{geometria}_d{d:g}_ruido{noise:g}".replace(".", "_")
            figura_fronteras(geometria, d, noise, ruta(nombre))
            print(f"  -> {nombre}.{FIG_EXT}")

    if csv_path is None:
        print("\nSin CSV: F3-F6 omitidas. necesario el CSV de main_tsk.py para generarlas.")
        return

    df = pd.read_csv(csv_path)
    from analisis import build_summary
    summary = build_summary(df)

    print("F3 - Degradacion Bloque 1")
    b1 = summary[summary.geometria == "gaussiano"]
    for noise_type, sufijo, titulo in EJES_RUIDO_B1:
        figura_degradacion_fila(summary, b1[b1.noise_type == noise_type],
                                ruta(f"F3_degradacion_b1_{sufijo}"), titulo)
        print(f"F3_degradacion_b1_{sufijo}.{FIG_EXT}")
    figura_heterocedastico(summary, ruta("F3_degradacion_b1_heterocedastico"))
    print(f"F3_degradacion_b1_heterocedastico.{FIG_EXT}")

    print("F4 - Degradacion Bloque 2")
    for geometria in ("circular", "espiral", "multimodal"):
        sel = summary[(summary.geometria == geometria) & (summary.noise_type == "gaussian")]
        figura_degradacion_fila(
            summary, sel, ruta(f"F4_degradacion_{geometria}"),
            f"Degradación frente al ruido gaussiano en la geometría {geometria} en función del nivel de solapamiento"
        )
        print(f"F4_degradacion_{geometria}.{FIG_EXT}")

    print("F5 - Descomposicion de Brier")
    figura_componente_brier(
        summary, ruta("F5_fiabilidad"), "brier_reliability_mean",
        "Fiabilidad obtenida de la descomposición de la puntuación Brier para cada uno de los modelos y geometrías",
        "Fiabilidad",
    )
    figura_componente_brier(
        summary, ruta("F5_resolucion"), "brier_resolution_mean",
        "Resolución obtenida de la descomposición de la puntuación Brier para cada uno de los modelos y geometrías",
        "Resolución",
    )
    figura_plano_fiabilidad_resolucion(summary, ruta("F5b_plano_fiabilidad_resolucion"))
    print(f"F5_fiabilidad.{FIG_EXT}, F5_resolucion.{FIG_EXT}, F5b_plano_fiabilidad_resolucion.{FIG_EXT}")

    print("F6 - Diagramas de fiabilidad")
    for geometria in GEOMETRIAS:
        figura_diagramas_fiabilidad_geometria(df, geometria, ruta(f"F6_diagramas_fiabilidad_{geometria}"))
        print(f"F6_diagramas_fiabilidad_{geometria}.{FIG_EXT}")


if __name__ == "__main__":
    csv_arg = sys.argv[1] if len(sys.argv) > 1 else None
    out_arg = sys.argv[2] if len(sys.argv) > 2 else None
    run(csv_arg, out_arg)