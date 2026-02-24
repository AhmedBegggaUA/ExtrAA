# SMOTE: Balanceo de Clases en Machine Learning

Basado en el ejemplo oficial de imbalanced-learn:  
https://imbalanced-learn.org/stable/auto_examples/over-sampling/plot_comparison_over_sampling.html

---

## 1. El problema del desbalanceo

En problemas como detección de fraude, diagnóstico médico o detección de fallos, una clase suele tener muchos más ejemplos que la otra. Un clasificador entrenado en estas condiciones tiende a ignorar la clase minoritaria, que normalmente es la más importante.

El gráfico siguiente muestra cómo la frontera de decisión de una regresión logística se degrada a medida que aumenta el desbalanceo entre las tres clases:

![Influencia del ratio de desbalanceo](fig1_balancing_ratio.png)

Cuando los pesos son `(0.01, 0.01, 0.98)`, el modelo apenas aprende las dos clases minoritarias. Con pesos equilibrados `(0.33, 0.33, 0.33)`, la frontera de decisión es mucho más limpia.

---

## 2. Dataset de ejemplo

Todos los ejemplos de esta guía usan la siguiente función, que genera datasets sintéticos con distribuciones de clases configurables:

```python
from sklearn.datasets import make_classification

def create_dataset(
    n_samples=1000,
    weights=(0.01, 0.01, 0.98),
    n_classes=3,
    class_sep=0.8,
    n_clusters=1,
):
    return make_classification(
        n_samples=n_samples,
        n_features=2,
        n_informative=2,
        n_redundant=0,
        n_repeated=0,
        n_classes=n_classes,
        n_clusters_per_class=n_clusters,
        weights=list(weights),
        class_sep=class_sep,
        random_state=0,
    )
```

---

## 3. Random Over-Sampling

La forma más sencilla de balancear clases es duplicar muestras de la clase minoritaria al azar (`RandomOverSampler`). A pesar de su simplicidad, ya mejora notablemente la frontera de decisión:

```python
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

X, y = create_dataset(n_samples=100, weights=(0.05, 0.25, 0.7))
clf = LogisticRegression()

sampler = RandomOverSampler(random_state=0)
model = make_pipeline(sampler, clf).fit(X, y)
```

![Random OverSampler vs sin resampling](fig2_random_oversampler.png)

### Bootstrap normal vs. suavizado

`RandomOverSampler` admite un parámetro `shrinkage` que añade una pequeña perturbación a las muestras duplicadas (bootstrap suavizado), evitando puntos exactamente superpuestos:

```python
sampler = RandomOverSampler(shrinkage=0.3, random_state=0)
```

![Bootstrap normal vs suavizado](fig3_bootstrap.png)

---

## 4. SMOTE y ADASYN

En lugar de duplicar muestras, SMOTE genera puntos **sintéticos nuevos** interpolando entre muestras existentes de la clase minoritaria y sus k vecinos más cercanos:

```
x_nuevo = x_ref + lambda * (x_vecino - x_ref),   lambda ~ Uniform(0, 1)
```

ADASYN hace lo mismo pero concentra la generación en las zonas donde la clasificación es más difícil (puntos fronterizos).

```python
from imblearn.over_sampling import SMOTE, ADASYN

X, y = create_dataset(n_samples=150, weights=(0.1, 0.2, 0.7))

X_res, y_res = SMOTE(random_state=0).fit_resample(X, y)
X_res, y_res = ADASYN(random_state=0).fit_resample(X, y)
```

El siguiente gráfico compara las distribuciones resultantes de cada técnica:

![Original vs RandomOverSampler vs SMOTE vs ADASYN](fig4_smote_adasyn.png)

Y su efecto sobre la frontera de decisión del clasificador:

![Frontera de decision con SMOTE y ADASYN](fig5_decision_smote_adasyn.png)

ADASYN puede generar más ruido en zonas de frontera complejas, mientras que SMOTE distribuye los puntos nuevos de forma más uniforme.

---

## 5. Variantes de SMOTE

SMOTE tiene varias variantes que controlan qué muestras se usan como base para la interpolación:

| Variante | Estrategia |
|---|---|
| `SMOTE` | Interpola entre cualquier vecino de la clase minoritaria |
| `BorderlineSMOTE` | Solo usa puntos cerca de la frontera de decisión |
| `KMeansSMOTE` | Agrupa primero con KMeans, luego aplica SMOTE por cluster |
| `SVMSMOTE` | Usa los vectores soporte de una SVM para guiar la generación |

```python
from imblearn.over_sampling import BorderlineSMOTE, SVMSMOTE, KMeansSMOTE
from sklearn.cluster import MiniBatchKMeans

samplers = [
    SMOTE(random_state=0),
    BorderlineSMOTE(random_state=0, kind="borderline-1"),
    BorderlineSMOTE(random_state=0, kind="borderline-2"),
    KMeansSMOTE(
        kmeans_estimator=MiniBatchKMeans(n_clusters=10, n_init=1, random_state=0),
        random_state=0,
    ),
    SVMSMOTE(random_state=0),
]
```

El siguiente gráfico muestra, para cada variante, la frontera de decisión aprendida (columna izquierda) y la distribución de puntos tras el resampling (columna derecha):

![Variantes de SMOTE](fig6_smote_variants.png)

---

## 6. Uso correcto: Pipeline y cross-validation

El error más habitual es aplicar SMOTE antes de dividir el dataset, lo que contamina el test set. La forma correcta es usar el Pipeline de imbalanced-learn, que aplica el resampling solo dentro de cada fold de entrenamiento:

```python
from imblearn.pipeline import Pipeline  # importante: imblearn, no sklearn
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

pipeline = Pipeline([
    ("smote", SMOTE(random_state=0)),
    ("clf", RandomForestClassifier(n_estimators=100, random_state=0)),
])

scores = cross_val_score(pipeline, X, y, cv=5, scoring="f1_macro")
print(f"F1 macro: {scores.mean():.3f} +/- {scores.std():.3f}")
```

---

## 7. Parametros clave de SMOTE

```python
SMOTE(
    sampling_strategy="auto",  # "auto" balancea al 1:1; float = ratio deseado
    k_neighbors=5,             # vecinos usados para la interpolacion
    random_state=0,
)
```

`sampling_strategy` acepta `"auto"`, un float (p.ej. `0.5` para llegar al 50% del tamaño de la clase mayoritaria), o un dict `{clase: n_muestras}` para control total.

---

## Referencias

- Chawla et al. (2002). *SMOTE: Synthetic Minority Over-sampling Technique*. JAIR.  
- https://imbalanced-learn.org/stable/