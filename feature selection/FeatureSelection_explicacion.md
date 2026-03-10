# Feature Selection: Selección de Variables en Machine Learning

Basado en la documentación oficial de scikit-learn:  
https://scikit-learn.org/stable/modules/feature_selection.html

---

## 1. El problema de las features irrelevantes

Disponer de muchas variables no siempre es una ventaja. A diferencia del PCA, que transforma las features en combinaciones lineales nuevas, **Feature Selection elimina directamente las variables que no aportan información útil**, conservando las originales sin modificarlas. Esto mejora tres cosas a la vez:

- **Rendimiento del modelo**: las features con ruido o irrelevantes introducen señal falsa que el modelo aprende como si fuera real, degradando su capacidad de generalización.
- **Velocidad de entrenamiento**: menos columnas implica menos cómputo en cada paso del ajuste.
- **Interpretabilidad**: un modelo con 5 variables relevantes es mucho más explicable que uno con 80.

El gráfico siguiente muestra cómo la accuracy de una regresión logística cae progresivamente al añadir features de ruido puro, y cómo un RandomForest ya entrenado asigna importancias muy bajas a esas mismas variables:

![Degradación del modelo al añadir features irrelevantes](fig1_fs_problema.png)

---

## 2. Dataset de ejemplo

Todos los ejemplos de esta guía usan la siguiente función, que genera datasets con un número controlado de features informativas, redundantes e irrelevantes:

```python
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler

def create_dataset(n_samples=500, n_features=15, n_informative=3, random_state=0):
    return make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,  # features realmente útiles
        n_redundant=4,                # combinaciones lineales de las informativas
        n_repeated=0,
        n_classes=2,
        random_state=random_state,
    )

X, y = create_dataset()
X_scaled = StandardScaler().fit_transform(X)
```

---


## 3. VarianceThreshold: eliminar features casi constantes

Antes de aplicar cualquier selector basado en la relación con `y`, conviene hacer una limpieza previa: eliminar features que apenas varían en el dataset. Una feature cuasi-constante no puede aportar información discriminante a ningún modelo.

```python
from sklearn.feature_selection import VarianceThreshold

# Elimina features cuya varianza esté por debajo del umbral
selector_vt = VarianceThreshold(threshold=0.05)
X_limpio = selector_vt.fit_transform(X)

# Ejemplo típico: feature binaria con 98% de ceros
# Varianza = p*(1-p) = 0.02*0.98 ≈ 0.02 → por debajo del umbral → eliminada
```

El gráfico siguiente muestra la varianza de cada feature antes del filtro, marcando en rojo las que quedan por debajo del umbral y serán eliminadas:

![VarianceThreshold: eliminar features con varianza casi nula](fig3_fs_variance_threshold.png)

> **Nota:** `VarianceThreshold` no usa la variable objetivo `y`. Es un paso de preprocesado puro que se puede aplicar antes del escalado o justo después.

---

## 4. RFE: Recursive Feature Elimination

RFE es un método **wrapper**: en lugar de evaluar features por separado, entrena un modelo completo, elimina la feature menos importante, vuelve a entrenar, y repite el proceso hasta quedarse con `k` features. El resultado es una selección que tiene en cuenta las interacciones entre variables.

```python
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression

rfe = RFE(
    estimator=LogisticRegression(random_state=0, max_iter=1000),
    n_features_to_select=5,  # número final de features
    step=1,                  # features a eliminar en cada iteración
)
X_rfe = rfe.fit_transform(X_scaled, y)

# Ver qué features fueron seleccionadas
print(rfe.support_)   # [True, False, True, ...]
print(rfe.ranking_)   # [1, 3, 1, ...] — 1 = seleccionada
```

El gráfico siguiente muestra cómo varía la accuracy al ir reduciendo el número de features, y el ranking final asignado por RFE a cada una:

![RFE: accuracy y ranking de features](fig4_fs_rfe.png)

La curva de accuracy tiene un máximo claro: añadir más features a partir de ese punto solo introduce ruido. El ranking de RFE permite identificar exactamente cuáles son las más relevantes para el modelo.

---

## 5. SelectFromModel: selección basada en importancias

`SelectFromModel` es la opción más flexible: extrae las importancias o coeficientes de cualquier estimador ya entrenado y selecciona las features que superan un umbral. Funciona con cualquier modelo que exponga `coef_` (modelos lineales, Lasso) o `feature_importances_` (árboles, RandomForest).

```python
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Lasso

# Con RandomForest — usa feature_importances_
rf = RandomForestClassifier(n_estimators=200, random_state=0).fit(X_scaled, y)
selector_rf = SelectFromModel(rf, prefit=True, threshold="mean")
X_rf_sel = selector_rf.transform(X_scaled)

# Con Lasso — usa |coef_| (penalización L1 lleva coeficientes a cero)
lasso = Lasso(alpha=0.01, random_state=0).fit(X_scaled, y)
selector_lasso = SelectFromModel(lasso, prefit=True, threshold="mean")
X_lasso_sel = selector_lasso.transform(X_scaled)
```

El gráfico siguiente compara las features seleccionadas por cada estimador base, marcando el umbral por encima del cual se retiene la variable:

![SelectFromModel con Lasso y con RandomForest](fig5_fs_selectfrommodel.png)

Lasso aplica regularización L1, que fuerza directamente los coeficientes de las features irrelevantes a cero. RandomForest mide la reducción media de impureza (Gini). Ambos enfoques llegan a selecciones parecidas, pero no idénticas.

---

## 8. Comparación de métodos

No existe un único método óptimo: la elección depende del tamaño del dataset, del tipo de modelo y de si la interpretabilidad es prioritaria.

| Método | Tipo | Usa el modelo | Coste computacional | Interpreta interacciones |
|---|---|---|---|---|
| `VarianceThreshold` | Filtro | No | Muy bajo | No |
| `RFE` | Wrapper | Sí | Alto | Parcialmente |
| `SelectFromModel` | Embedded | Sí | Medio | Sí |
| `SequentialFeatureSelector` | Wrapper | Sí | Muy alto | Sí |

El gráfico siguiente compara la accuracy (CV=10) y el número de features retenidas por cada método, sobre un dataset con 200 muestras y 60 features de las cuales solo 3 son realmente informativas. Este escenario —pocas muestras, muchas columnas irrelevantes— es el más habitual en la práctica y donde la selección de features tiene mayor impacto:

![Comparación de métodos de Feature Selection](fig6_fs_comparacion.png)

La diferencia entre el baseline (0.695) y los mejores métodos (0.825) es de +0.13 puntos de accuracy, lo que en este contexto representa una mejora sustancial. Sin selección, la regresión logística aprende sobre 60 features de las cuales 57 son ruido puro, lo que dispersa los coeficientes y dificulta la generalización.

---

## 8. Uso correcto: Pipeline y cross-validation

El error más habitual es ajustar el selector sobre todo el dataset antes de la validación cruzada, lo que filtra información del test set hacia el entrenamiento (**data leakage**). La forma correcta es incluir el selector dentro de un Pipeline de sklearn, de modo que el ajuste del selector ocurra únicamente sobre cada fold de entrenamiento:

```python
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

pipeline = Pipeline([
    ("scaler", StandardScaler()),          # paso 1: escalar
    ("selector", SelectKBest(f_classif, k=5)),  # paso 2: seleccionar
    ("clf", RandomForestClassifier(n_estimators=100, random_state=0)),  # paso 3: clasificar
])

scores = cross_val_score(pipeline, X, y, cv=5, scoring="f1_macro")
print(f"F1 macro: {scores.mean():.3f} +/- {scores.std():.3f}")
```

> **Nota:** El `k` óptimo también se puede buscar con `GridSearchCV` dentro del Pipeline pasando `selector__k` como hiperparámetro, exactamente igual que cualquier otro parámetro del pipeline.

---

## 9. Parámetros clave

```python
SelectKBest(
    score_func=f_classif,  # f_classif, chi2 (solo valores ≥0), mutual_info_classif
    k=10,                  # número de features a conservar; "all" para ver scores sin filtrar
)

VarianceThreshold(
    threshold=0.0,  # 0.0 elimina solo features constantes; aumentar para ser más agresivo
)

RFE(
    estimator=...,            # cualquier modelo con coef_ o feature_importances_
    n_features_to_select=5,   # int o float (fracción del total)
    step=1,                   # features eliminadas por iteración; int o fracción
)

SelectFromModel(
    estimator=...,        # modelo preentrenado (prefit=True) o a entrenar en el fit
    threshold="mean",     # "mean", "median", float, o "1.25*mean"
    max_features=None,    # limitar el número máximo de features seleccionadas
    prefit=False,         # True si el estimador ya está ajustado
)
```

---

## Referencias

- Guyon, I. & Elisseeff, A. (2003). *An Introduction to Variable and Feature Selection*. JMLR.
- https://scikit-learn.org/stable/modules/feature_selection.html
