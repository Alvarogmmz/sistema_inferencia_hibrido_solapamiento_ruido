# 🧠 Sistema de Inferencia Híbrido Bayesiano–Difuso

> Estimación robusta bajo **ruido** y **solapamiento distribucional**: ¿merece la pena fusionar un modelo bayesiano generativo con un sistema de inferencia difusa, o basta con cada componente por separado?

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white" alt="SciPy">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/Matplotlib-11557C" alt="Matplotlib">
  <img src="https://img.shields.io/badge/TFM-Investigación-success" alt="TFM">
</p>

---

## 📌 ¿De qué va esto?

Este repositorio contiene el código completo de un **Trabajo Fin de Máster** que compara tres estimadores sobre datos sintéticos controlados:

| Modelo | Idea | Fortaleza esperada |
|---|---|---|
| 🔵 **Bayesiano (GDA)** | Modela cada clase con una distribución y decide con el teorema de Bayes, usando un prior **Normal-Inversa-Wishart** conjugado | Probabilidades bien calibradas cuando el supuesto gaussiano se cumple |
| 🟠 **Difuso (TSK)** | Sistema de inferencia **Takagi–Sugeno de primer orden** adaptado a clasificación, con partición en rejilla y consecuentes ajustados por mínimos cuadrados regularizados | Flexibilidad ante fronteras no lineales |
| 🟢 **Híbrido** | Fusiona ambas salidas con un peso `α` (media ponderada o producto geométrico) | Lo mejor de los dos mundos… ¿o no? |

La pregunta central: **¿en qué condiciones de ruido y solapamiento gana el híbrido?**

```
p_híbrido = α · p_bayes + (1 − α) · p_difuso        (fusión "mean")
p_híbrido ∝ p_bayes^α · p_difuso^(1−α)              (fusión "product")
```

Con `α = 1` el híbrido es puro bayesiano; con `α = 0`, puro difuso. Todo lo interesante ocurre en medio.

---

## 🧪 Diseño experimental

El experimento se organiza en **dos bloques**:

### Bloque 1 — Geometría gaussiana, muchos tipos de ruido

Dos clases $\mathcal{N}(\mu_0,\sigma^2 I)$ y $\mathcal{N}(\mu_1,\sigma^2 I)$ separadas por una **distancia de Mahalanobis** controlada `d_M ∈ {4.0, 2.0, 1.0, 0.5}` (de casi separables a fuertemente solapadas). Sobre esa base se barren cuatro ejes de perturbación:

- 🌫️ **Ruido gaussiano** aditivo — `σ ∈ {0, 0.5, 1.5}`
- 💥 **Outliers** uniformes — `{1 %, 5 %, 10 %}`
- 🏷️ **Ruido de etiquetas** simétrico (solo en train) — `{5 %, 10 %, 20 %}`
- 📐 **Ruido heterocedástico** sobre `x₁` o `x₂` por separado

### Bloque 2 — Geometrías no gaussianas

Donde el supuesto generativo del bayesiano se rompe a propósito:

- ⭕ **Circular** — una clase envuelta por la otra
- 🌀 **Espiral** — dos brazos entrelazados
- 🔀 **Multimodal** — mezcla de 4 gaussianas en configuración XOR

Cada escenario se repite **200 veces** con semillas distintas (300 muestras por clase, 30 % de test estratificado), y en cada geometría se compara además contra el **error de Bayes teórico**, calculado en forma cerrada o por Monte Carlo.

---

## 📊 Métricas

Como los tres modelos devuelven **grados de confianza** y no solo etiquetas, la evaluación es probabilística:

- `accuracy`
- **`brier_score`** — métrica principal de selección
- `log_loss`
- `gap_to_bayes_error` — distancia al óptimo teórico del escenario
- **Descomposición de Murphy** del Brier: `reliability` (calibración), `resolution` (poder discriminante), `uncertainty`
- `ece` — Expected Calibration Error, con bins de confianza agregables entre repeticiones

> 💡 La selección se hace por **Brier** y no por accuracy: dos modelos pueden acertar lo mismo y estar muy desigualmente calibrados.

---

## ⚙️ Instalación

```bash
git clone https://github.com/Alvarogmmz/sistema_inferencia_hibrido_solapamiento_ruido.git
cd sistema_inferencia_hibrido_solapamiento_ruido

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install numpy scipy scikit-learn pandas matplotlib
```

> ⚠️ Los scripts usan importaciones relativas al paquete (`from modelos... import`), así que **ejecútalos desde `src/tfm/`**.

---

## 🚀 Uso

```bash
cd src/tfm
```

### 1️⃣ Elegir los hiperparámetros del componente difuso

Barre la rejilla `n_mfs_per_feature × ridge` para cada geometría, con una regla de meseta que solo cambia de ganador si la mejora supera una tolerancia.

```bash
python3 eleccion_tsk.py                    # → resultados/csv_tsk/
```

### 2️⃣ Elegir el peso de fusión α

```bash
python3 eleccion_alpha_tsk.py              # → resultados/csv_alpha_tsk/
```

Barre `α ∈ {0.0, 0.1, …, 1.0}` reutilizando los hiperparámetros del paso anterior.

### 3️⃣ Lanzar el experimento completo

```bash
python3 main_tsk.py                        # → resultados/csv/resultados_experimento_tsk.csv
```

### 4️⃣ Analizar y graficar

```bash
python3 analisis.py resultados/csv/resultados_experimento_tsk.csv
python3 figuras_memoria.py resultados/csv/resultados_experimento_tsk.csv
python3 figura_curva_alpha.py resultados/csv_alpha_tsk/resultados_alpha_tsk_sweep.csv
```

Salidas: resúmenes agregados, comparaciones pareadas modelo-a-modelo, pendientes de degradación frente al ruido, diagramas de fiabilidad, fronteras de decisión y el plano fiabilidad–resolución.

---

## 👤 Autor

**Álvaro G.** — [@Alvarogmmz](https://github.com/Alvarogmmz)

Trabajo Fin de Máster sobre estimación híbrida bayesiano-difusa en presencia de ruido y solapamiento distribucional.

---

<p align="center"><sub>Si el repositorio te resulta útil, considera dejar una ⭐</sub></p>
