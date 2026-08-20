"""
Convierte el CSV crudo del experimento (una fila por escenario, repeticion y
modelo) en las tablas y figuras con las que se interpretan los resultados

    python3 analisis.py resultados_experimento.csv [directorio_salida]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

METRIC_COLUMNS = ["accuracy", "brier_score", "log_loss", "gap_to_bayes_error"]

#Columnas opcionales: no todos los CSV las tienen.
#Son las que permiten distinguir a los modelos cuando accuracy y Brier
#total los dejan empatados
CALIBRATION_METRIC_COLUMNS = [
    "brier_reliability",
    "brier_resolution",
    "brier_uncertainty",
    "ece",
]

MODEL_COLORS = {"bayesiano": "tab:blue", "difuso": "tab:orange", "hibrido": "tab:green"}

#Para saber como elegir
METRIC_HIGHER_IS_BETTER = {
    "accuracy": True,
    "brier_score": False,
    "log_loss": False,
    "gap_to_bayes_error": False,
    "brier_reliability": False,
    "brier_resolution": True,
    "brier_uncertainty": False,
    "ece": False,
}

#A partir de que diferencia se considera que un modelo gana de verdad. Elegido a mano
MINIMUM_RELEVANT_DIFFERENCE = {
    "accuracy": 0.01,
    "brier_score": 0.01,
    "log_loss": 0.02,
    "gap_to_bayes_error": 0.01,
    "brier_reliability": 0.005,
    "brier_resolution": 0.005,
    "ece": 0.005,
}


METRICS_FOR_PAIRED_TESTS = ["accuracy", "brier_score", "log_loss"]


def load_results(csv_path: str) -> pd.DataFrame:
    """Carga el CSV del experimento y comprueba que tiene las columnas
    minimas y ningun hueco en ellas."""
    df = pd.read_csv(csv_path)
    required_cols = {
        "geometria", "noise_type", "mahalanobis_dist", "noise_level", "repeat", "model",
    } | set(METRIC_COLUMNS)
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas esperadas en el CSV: {missing}")
    if df[list(required_cols)].isnull().any().any():
        raise ValueError("El CSV contiene valores nulos en columnas requeridas.")
    return df


def detect_calibration_columns(df: pd.DataFrame) -> list[str]:
    """Devuelve cuales de las columnas de calibracion trae este CSV."""
    return [c for c in CALIBRATION_METRIC_COLUMNS if c in df.columns]


def check_tanda_coherente(df: pd.DataFrame) -> None:
    """Revisa por pantalla si el CSV es coherente, antes de analizarlo.
    """
    print("\nComprobaciones de coherencia de la tanda")

    if "tsk_defuzz_used" in df.columns:
        modos = sorted(df["tsk_defuzz_used"].dropna().unique())
        if len(modos) == 1:
            print(f"  defuzzificacion: {modos[0]}  OK")
        else:
            print(f"Varias defuzzificaciones en el mismo CSV: {modos}.\n")
    else:
        print("No hay columna 'tsk_defuzz_used': CSV anterior a la correccion\n")

    for col in ("tsk_n_mfs_used", "tsk_ridge_used", "alpha_used"):
        if col not in df.columns:
            continue
        for geometria, sub in df.groupby("geometria"):
            vals = sub[col].dropna().unique()
            if len(vals) > 1:
                print(f"{col} tiene {len(vals)} valores distintos en '{geometria}': {sorted(vals)}\n")

    conteos = df.groupby(["geometria", "noise_type", "mahalanobis_dist", "noise_level", "model"])["repeat"].nunique()
    if conteos.nunique() == 1:
        print(f"repeticiones por escenario: {conteos.iloc[0]}  OK \n")
    else:
        print(f"Numero de repeticiones no uniforme: entre {conteos.min()} y {conteos.max()}.\n")

    cal = detect_calibration_columns(df)
    if cal:
        print(f"Metricas de calibracion disponibles: {cal}")
        if "brier_decomp_residual" in df.columns:
            #un residuo del orden de la fiabilidad significa que los
            #intervalos son demasiado anchos y el reparto no es de fiar.
            res = df["brier_decomp_residual"].abs().mean()
            rel = df["brier_reliability"].abs().mean() if "brier_reliability" in df.columns else np.nan
            estado = "OK" if (not np.isnan(rel) and res < 0.25 * rel) else "REVISAR binning"
            print(f"  residuo medio de la descomposicion: {res:.5f} vs fiabilidad media {rel:.5f}  -> {estado}")
    else:
        print("Sin columnas de calibracion\n")


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Colapsa las repeticiones en media y desviacion tipica de cada metrica,
    para cada combinacion de geometria, tipo de ruido, d_M, nivel de ruido y
    modelo."""
    agg_dict = {}
    for col in METRIC_COLUMNS + detect_calibration_columns(df):
        agg_dict[f"{col}_mean"] = (col, "mean")
        agg_dict[f"{col}_std"] = (col, "std")

    summary = (
        df.groupby(["geometria", "noise_type", "mahalanobis_dist", "noise_level", "model"])
        .agg(**agg_dict)
        .reset_index()
    )
    return summary


def paired_comparison(
    df: pd.DataFrame, model_a: str, model_b: str, metric: str = "accuracy") -> pd.DataFrame:
    """Compara dos modelos escenario a escenario y devuelve una fila por
    escenario con la diferencia media, su intervalo de confianza, el p-valor
    y si la diferencia es significativa y relevante.
    """
    pivot = df.pivot_table(
        index=["geometria", "noise_type", "mahalanobis_dist", "noise_level", "repeat"],
        columns="model",
        values=metric,
    ).reset_index()

    if model_a not in pivot.columns or model_b not in pivot.columns:
        raise ValueError(f"Modelos '{model_a}' o '{model_b}' no encontrados en los datos.\n")

    diff_col = f"diff_{model_a}_minus_{model_b}"
    pivot[diff_col] = pivot[model_a] - pivot[model_b]

    rows = []
    for (geom, nt, d, nl), g in pivot.groupby(["geometria", "noise_type", "mahalanobis_dist", "noise_level"]):
        diffs = g[diff_col].values
        n = len(diffs)
        mean_diff = diffs.mean()
        sd_diff = diffs.std(ddof=1)
        se_diff = sd_diff / np.sqrt(n)
        t_stat, p_val = stats.ttest_rel(g[model_a], g[model_b])

        #Tamano del efecto. Como referencia, 0.2 es pequeño,
        #0.5 medio y 0.8 grande.
        cohens_d = float(mean_diff / sd_diff) if sd_diff > 0 else np.nan

        rows.append(
            {
                "geometria": geom,
                "noise_type": nt,
                "mahalanobis_dist": d,
                "noise_level": nl,
                "n_repeats": n,
                "metric": metric,
                f"mean_diff_{model_a}_minus_{model_b}": mean_diff,
                "sd_diff": sd_diff,
                "se": se_diff,
                "ci95_low": mean_diff - 1.96 * se_diff,
                "ci95_high": mean_diff + 1.96 * se_diff,
                "t_stat": t_stat,
                "p_value": p_val,
                "cohens_d": cohens_d,
            }
        )

    result = pd.DataFrame(rows).sort_values(
        ["geometria", "noise_type", "mahalanobis_dist", "noise_level"]
    ).reset_index(drop=True)

    n_tests = len(result)
    bonferroni_threshold = 0.05 / n_tests
    result["bonferroni_threshold"] = bonferroni_threshold
    result["significant_raw_p05"] = result["p_value"] < 0.05
    result["significant_bonferroni"] = result["p_value"] < bonferroni_threshold

    # Dos columnas distintas porque responden a preguntas distintas
    #una es i la diferencia existe, la otra si es lo bastante grande como para destacar.
    mdr = MINIMUM_RELEVANT_DIFFERENCE.get(metric, np.nan)
    result["minimum_relevant_difference"] = mdr
    result["practically_relevant"] = result[f"mean_diff_{model_a}_minus_{model_b}"].abs() >= mdr
    result["relevante_y_significativo"] = result["practically_relevant"] & result["significant_bonferroni"]
    return result


NOISE_TYPE_LABELS = {
    "gaussian": ("Ruido gaussiano isotropico", "std"),
    "outliers": ("Outliers", "fraccion"),
    "label_noise": ("Ruido de etiquetas (solo train)", "fraccion"),
}
CONTINUOUS_NOISE_TYPES = ["gaussian", "outliers", "label_noise"]


def build_geometria_hyperparam_labels(df: pd.DataFrame) -> dict[str, str]:
    """Construye para cada geometria una etiqueta corta con los hiperparametros
    que se usaron realmente en ella.
    """
    labels = {}
    for geometria in df["geometria"].unique():
        sub = df[df.geometria == geometria]
        alpha_vals = sub["alpha_used"].dropna().unique()

        partes = []

        #En una primera version habia un difuso KNN pero se queda por si acaso
        if "tsk_n_mfs_used" in sub.columns and sub["tsk_n_mfs_used"].notna().any():
            n_mfs_vals = sub["tsk_n_mfs_used"].dropna().unique()
            ridge_vals = sub["tsk_ridge_used"].dropna().unique()
            if len(n_mfs_vals) == 1 and len(ridge_vals) == 1:
                n_mfs = int(n_mfs_vals[0])
                #se muestra el numero de reglas porque es lo que de verdad
                #da idea de la complejidad
                partes.append(f"TSK: n_mfs={n_mfs} ({n_mfs**2} reglas), ridge={ridge_vals[0]:g}")
            else:
                partes.append(f"TSK: n_mfs={sorted(n_mfs_vals)}, ridge={sorted(ridge_vals)}")
            defuzz_vals = sub["tsk_defuzz_used"].dropna().unique() if "tsk_defuzz_used" in sub.columns else []
            if len(defuzz_vals) == 1:
                partes.append(f"defuzz={defuzz_vals[0]}")
        else:
            k_vals = sub["k_used"].dropna().unique() if "k_used" in sub.columns else []
            m_vals = sub["m_used"].dropna().unique() if "m_used" in sub.columns else []
            if len(k_vals) == 1 and len(m_vals) == 1:
                partes.append(f"Fuzzy-KNN: k={int(k_vals[0])}, m={m_vals[0]}")
            elif len(k_vals) > 1 or len(m_vals) > 1:
                partes.append(f"Fuzzy-KNN: k={sorted(k_vals)}, m={sorted(m_vals)}")

        if len(alpha_vals) == 1:
            partes.append(f"hibrido: alpha={alpha_vals[0]}")
        elif len(alpha_vals) > 1:
            partes.append(f"hibrido: alpha={sorted(alpha_vals)}")

        labels[geometria] = " | ".join(partes)
    return labels


def build_degradation_slopes(df: pd.DataFrame, metric: str = "brier_score") -> pd.DataFrame:
    """Mide cuanto empeora cada modelo por unidad de ruido, ajustando una
    recta a la metrica frente al nivel de ruido.
    """
    filas = []
    lower_is_better = not METRIC_HIGHER_IS_BETTER.get(metric, True)

    for (geom, nt, d, model), sub in df.groupby(["geometria", "noise_type", "mahalanobis_dist", "model"]):
        niveles = sub.groupby("noise_level")[metric].mean().sort_index()
        if len(niveles) < 3:
            #con dos puntos la recta siempre encaja perfecta, asi que la
            # pendiente no diria nada
            continue
        x = niveles.index.values.astype(float)
        y = niveles.values.astype(float)
        res = stats.linregress(x, y)
        filas.append({
            "geometria": geom,
            "noise_type": nt,
            "mahalanobis_dist": d,
            "model": model,
            "metric": metric,
            "n_niveles_ruido": len(niveles),
            "valor_sin_ruido": float(y[0]),
            "valor_ruido_max": float(y[-1]),
            "pendiente": float(res.slope),
            "r2": float(res.rvalue**2),
            "pendiente_mejor_es": "menor" if lower_is_better else "mayor",
        })

    return pd.DataFrame(filas).sort_values(
        ["geometria", "noise_type", "mahalanobis_dist", "model"]
    ).reset_index(drop=True)


def plot_metric_grid(summary: pd.DataFrame,metric: str,n_repeats: int,output_path: str,geometria: str = "gaussiano",
                     noise_types: list[str] | None = None,ylabel: str | None = None,hyperparam_label: str = "",):
    """Dibuja, para una geometria, una rejilla de paneles con la metrica
    frente al nivel de ruido: una fila por tipo de ruido y una columna por
    nivel de separacion entre clases, con una curva por modelo e intervalos
    de confianza al 95 %."""
    if noise_types is None:
        noise_types = CONTINUOUS_NOISE_TYPES

    summary = summary[summary.geometria == geometria]

    d_levels = sorted(summary["mahalanobis_dist"].unique(), reverse=True)
    models = sorted(summary["model"].unique())
    mean_col = f"{metric}_mean"
    std_col = f"{metric}_std"

    fig, axes = plt.subplots(
        len(noise_types), len(d_levels),
        figsize=(4.5 * len(d_levels), 4 * len(noise_types)),
        sharey="row", squeeze=False,
    )

    for row, noise_type in enumerate(noise_types):
        label, xlabel = NOISE_TYPE_LABELS[noise_type]
        for col, d in enumerate(d_levels):
            ax = axes[row, col]
            sub = summary[(summary.noise_type == noise_type) & (summary.mahalanobis_dist == d)]
            for m in models:
                s = sub[sub.model == m].sort_values("noise_level")
                if s.empty:
                    continue
                ci95 = 1.96 * s[std_col] / np.sqrt(n_repeats)
                ax.errorbar(
                    s.noise_level, s[mean_col], yerr=ci95, marker="o",
                    label=m, color=MODEL_COLORS.get(m), capsize=3,
                )
            ax.set_title(f"{label}, d_M={d}")
            ax.set_xlabel(xlabel)
            if col == 0:
                ax.set_ylabel(ylabel or metric)

    axes[0, 0].legend(fontsize=9)
    titulo = f"[{geometria}] {ylabel or metric} media (IC 95%, n={n_repeats} repeticiones)"
    if hyperparam_label:
        titulo += f"\n{hyperparam_label}"
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_heterocedastico_comparison(summary: pd.DataFrame,metric: str,n_repeats: int,output_path: str,
                                    base_noise_level: float = 0.5,hetero_extra_level: float = 1.5,ylabel: str | None = None,hyperparam_label: str = "",):
    """dbuja los tres escenarios de ruido desigual entre features, uno al
    lado de otro: ruido repartido por igual (que sirve de referencia), ruido
    concentrado en la feature que separa las clases, y concentrado en la que
    no las separa.
    """
    summary = summary[summary.geometria == "gaussiano"]

    d_levels = sorted(summary["mahalanobis_dist"].unique(), reverse=True)
    models = sorted(summary["model"].unique())
    mean_col = f"{metric}_mean"
    std_col = f"{metric}_std"

    categories = [
        (f"base\n(isotropico {base_noise_level}/{base_noise_level})", "gaussian", base_noise_level),
        (f"x1\n({hetero_extra_level}/{base_noise_level})", "heterocedastico_x1", hetero_extra_level),
        (f"x2\n({base_noise_level}/{hetero_extra_level})", "heterocedastico_x2", hetero_extra_level),
    ]

    fig, axes = plt.subplots(1, len(d_levels), figsize=(4.5 * len(d_levels), 4.5), sharey=True, squeeze=False)
    axes = axes[0]

    for col, d in enumerate(d_levels):
        ax = axes[col]
        n_models = len(models)
        for m_idx, m in enumerate(models):
            xs, ys, errs = [], [], []
            offset = (m_idx - (n_models - 1) / 2) * 0.15
            for cat_idx, (_, nt, nl) in enumerate(categories):
                s = summary[
                    (summary.noise_type == nt)
                    & (summary.mahalanobis_dist == d)
                    & (summary.noise_level == nl)
                    & (summary.model == m)
                ]
                if s.empty:
                    continue
                xs.append(cat_idx + offset)
                ys.append(s[mean_col].values[0])
                errs.append(1.96 * s[std_col].values[0] / np.sqrt(n_repeats))
            ax.errorbar(
                xs, ys, yerr=errs, marker="o", linestyle="none",
                label=m, color=MODEL_COLORS.get(m), capsize=3,
            )
        ax.set_xticks(range(len(categories)))
        ax.set_xticklabels([c[0] for c in categories])
        ax.set_xlim(-0.5, len(categories) - 0.5)
        ax.set_title(f"d_M={d}")
        if col == 0:
            ax.set_ylabel(ylabel or metric)

    axes[0].legend(fontsize=9)
    titulo = (
        f"{ylabel or metric}: ruido concentrado en feature discriminante (x1) vs "
        f"no discriminante (x2), frente al ancla isotropica\n(IC 95%, n={n_repeats} repeticiones)"
    )
    if hyperparam_label:
        titulo += f"\n{hyperparam_label}"
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


NOISE_TYPE_ABBREV = {
    "gaussian": "gauss",
    "outliers": "out",
    "label_noise": "label",
    "heterocedastico_x1": "het-x1",
    "heterocedastico_x2": "het-x2",
}


def plot_pairwise_diff(comparison: pd.DataFrame, model_a: str, model_b: str, output_path: str,metric: str = "accuracy", hyperparam_label: str = "",):
    """Dibuja un punto por escenario con la diferencia entre los dos modelos
    y su intervalo de confianza, coloreado segun quien gane: verde si gana A,
    rojo si gana B y gris si la diferencia no es concluyente."""
    higher_is_better = METRIC_HIGHER_IS_BETTER.get(metric, True)
    diff_col = f"mean_diff_{model_a}_minus_{model_b}"
    comp = comparison.sort_values(["geometria", "noise_type", "mahalanobis_dist", "noise_level"]).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(max(11, 0.5 * len(comp)), 7))
    for i, row in comp.iterrows():
        a_wins = (row[diff_col] > 0) if higher_is_better else (row[diff_col] < 0)
        if row.significant_bonferroni and a_wins:
            color = "tab:green"
        elif row.significant_bonferroni and not a_wins:
            color = "tab:red"
        else:
            color = "lightgray"
        ax.errorbar(
            i, row[diff_col], yerr=1.96 * row.se, fmt="o", color=color,
            ecolor=color, markersize=5, capsize=3, linewidth=1.5,
        )

    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    labels = comp.apply(
        lambda r: f"{NOISE_TYPE_ABBREV.get(r.noise_type, r.noise_type[:6])} d={r.mahalanobis_dist} n={r.noise_level}",
        axis=1,
    )
    ax.set_xticks(range(len(comp)))
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_ylabel(f"Diferencia en {metric} ({model_a} - {model_b})")
    n_repeats = int(comp["n_repeats"].iloc[0])
    threshold = comp["bonferroni_threshold"].iloc[0]
    geometrias_presentes = comp["geometria"].unique()
    geometria_tag = geometrias_presentes[0] if len(geometrias_presentes) == 1 else "+".join(geometrias_presentes)
    sentido = "mayor = mejor" if higher_is_better else "menor = mejor"
    titulo = (
        f"[{geometria_tag}] Diferencia pareada en {metric} ({sentido}), {model_a} vs {model_b}, "
        f"IC 95%, n={n_repeats} repeticiones\n"
        f"(verde/rojo = {model_a} gana/pierde, significativo tras Bonferroni, umbral p<{threshold:.5f}; gris = no concluyente)"
    )
    if hyperparam_label:
        titulo += f"\n{hyperparam_label}"
    ax.set_title(titulo)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


GEOMETRIAS = ["gaussiano", "circular", "espiral", "multimodal"]
# Solo la gaussiana se barre con los tres tipos de ruido
NOISE_TYPES_POR_GEOMETRIA = {
    "gaussiano": CONTINUOUS_NOISE_TYPES,
    "circular": ["gaussian"],
    "espiral": ["gaussian"],
    "multimodal": ["gaussian"],
}


def run_full_analysis(csv_path: str, output_dir: str | None = None):
    """Ejecuta el analisis entero sobre el CSV del experimento y deja en disco
    el resumen agregado, las comparaciones entre modelos, las pendientes de
    degradacion y las figuras.
    """
    csv_path = Path(csv_path)
    out_dir = Path(output_dir) if output_dir else csv_path.parent
    tag = csv_path.stem  # p.ej. "resultados_experimento"

    #see crean si no existen.
    (out_dir / "csv").mkdir(parents=True, exist_ok=True)
    (out_dir / "figuras").mkdir(parents=True, exist_ok=True)

    df = load_results(str(csv_path))
    n_repeats = df["repeat"].nunique()
    print(f"Cargado {csv_path.name}: {len(df)} filas, {n_repeats} repeticiones por escenario.\n")
    print(f"Geometrias presentes: {sorted(df['geometria'].unique())}\n")

    check_tanda_coherente(df)
    cal_cols = detect_calibration_columns(df)

    hp_labels = build_geometria_hyperparam_labels(df)
    print("\nHiperparametros usados por geometria")
    for geometria, label in hp_labels.items():
        print(f"  [{geometria}] {label}")

    summary = build_summary(df)
    summary_path = out_dir / f"csv/resumen_agregado_{tag}.csv"
    summary.to_csv(summary_path, index=False)
    print(f"{summary_path.name}")

    model_pairs = [("hibrido", "bayesiano"), ("hibrido", "difuso"), ("bayesiano", "difuso")]

    metrics_for_tests = METRICS_FOR_PAIRED_TESTS + [
        c for c in cal_cols if c != "brier_uncertainty"
    ]

    #los tests se ejecutan para todas las metricas y pares
    PAIR_PRINCIPAL = ("hibrido", "bayesiano")
    METRICA_PRIMARIA = "brier_score"
    GRID_METRICS = ["brier_score", "accuracy"]

    print("\nTests pareados:")
    resumen_veredictos = []
    for geometria in GEOMETRIAS:
        df_g = df[df.geometria == geometria]
        if df_g.empty:
            continue
        for model_a, model_b in model_pairs:
            for metric in metrics_for_tests:
                comp = paired_comparison(df_g, model_a, model_b, metric=metric)
                comp_path = out_dir / f"csv/comparacion_{model_a}_vs_{model_b}_{metric}_{geometria}_{tag}.csv"
                comp.to_csv(comp_path, index=False)

                n_sig = int(comp["significant_bonferroni"].sum())
                n_rel = int(comp["relevante_y_significativo"].sum())
                resumen_veredictos.append({
                    "geometria": geometria, "model_a": model_a, "model_b": model_b,
                    "metric": metric, "n_escenarios": len(comp),
                    "n_significativos": n_sig, "n_relevantes_y_significativos": n_rel,
                    "cohens_d_medio_abs": float(comp["cohens_d"].abs().mean()),
                    "mdr": MINIMUM_RELEVANT_DIFFERENCE.get(metric, np.nan),
                })

                #Figura solo para contraste principal
                if (model_a, model_b) == PAIR_PRINCIPAL and metric == METRICA_PRIMARIA:
                    diff_plot_path = out_dir / f"figuras/diferencia_{model_a}_vs_{model_b}_{metric}_{geometria}_{tag}.pdf"
                    plot_pairwise_diff(
                        comp, model_a, model_b, str(diff_plot_path),
                        metric=metric, hyperparam_label=hp_labels.get(geometria, ""),
                    )

    #Una fila por geometria, par de modelos y metrica, con cuantos
    # escenarios dan una diferencia significativa y cuantos ademas relevante.
    veredictos = pd.DataFrame(resumen_veredictos)
    veredictos_path = out_dir / f"csv/veredictos_{tag}.csv"
    veredictos.to_csv(veredictos_path, index=False)
    print(f"  -> {veredictos_path.name}  (tabla maestra: {len(veredictos)} contrastes)")
    print("\nResumen (significativos / relevantes+significativos, sobre el total de escenarios)")
    for _, r in veredictos[veredictos.metric == METRICA_PRIMARIA].iterrows():
        print(f"  [{r.geometria:11s}] {r.model_a} vs {r.model_b:11s} {r.metric}: \n"
              f"{r.n_significativos}/{r.n_escenarios} sig., \n"
              f"{r.n_relevantes_y_significativos}/{r.n_escenarios} relevantes  \n"
              f"(|d| medio = {r.cohens_d_medio_abs:.3f})")

    print("\nGrids de diagnostico")
    for geometria in GEOMETRIAS:
        noise_types = NOISE_TYPES_POR_GEOMETRIA[geometria]
        for metric in GRID_METRICS:
            ylabel = {"brier_score": "Brier score", "accuracy": "Accuracy"}[metric]
            plot_path = out_dir / f"figuras/{metric}_{geometria}_{tag}.pdf"
            plot_metric_grid(
                summary, metric, n_repeats, str(plot_path),
                geometria=geometria, noise_types=noise_types, ylabel=ylabel,
                hyperparam_label=hp_labels.get(geometria, ""),
            )

    print("\nPendientes de degradacion")
    for metric in ["brier_score", "accuracy"] + [c for c in cal_cols if c == "brier_reliability"]:
        slopes = build_degradation_slopes(df, metric=metric)
        if slopes.empty:
            continue
        slopes_path = out_dir / f"csv/pendientes_degradacion_{metric}_{tag}.csv"
        slopes.to_csv(slopes_path, index=False)
        print(f"  -> {slopes_path.name}")

    hetero_accuracy_path = out_dir / f"figuras/accuracy_heterocedastico_gaussiano_{tag}.pdf"
    plot_heterocedastico_comparison(
        summary, "accuracy", n_repeats, str(hetero_accuracy_path), ylabel="Accuracy",
        hyperparam_label=hp_labels.get("gaussiano", ""),
    )
    print(f"  -> {hetero_accuracy_path.name}")

    print("\nAnalisis completo.")
    return summary


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python3 analyze_results.py <ruta_csv_resultados> [directorio_salida]")
        sys.exit(1)
    csv_arg = sys.argv[1]
    out_arg = sys.argv[2] if len(sys.argv) > 2 else None
    run_full_analysis(csv_arg, out_arg)