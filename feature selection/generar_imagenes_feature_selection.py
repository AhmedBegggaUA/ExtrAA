"""
Genera las imágenes para FeatureSelection_explicacion.md
Basado en: https://scikit-learn.org/stable/modules/feature_selection.html
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.datasets import make_classification, load_diabetes
from sklearn.feature_selection import (
    SelectKBest, f_classif, chi2, mutual_info_classif,
    RFE, SelectFromModel, SequentialFeatureSelector,
    VarianceThreshold,
)
from sklearn.linear_model import LogisticRegression, Lasso
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import cross_val_score
from sklearn.inspection import DecisionBoundaryDisplay
import warnings
warnings.filterwarnings("ignore")

sns.set_context("poster")
rng = np.random.RandomState(0)


# ──────────────────────────────────────────────
# Dataset base: 15 features, solo 3 informativas
# ──────────────────────────────────────────────
def create_dataset(n_samples=500, n_features=15, n_informative=3, random_state=0):
    return make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=4,
        n_repeated=0,
        n_classes=2,
        random_state=random_state,
    )


# ──────────────────────────────────────────────
# Fig 1: El problema — features irrelevantes degradan el modelo
# Accuracy vs número de features ruidosas añadidas
# ──────────────────────────────────────────────
X_base, y_base = make_classification(
    n_samples=500, n_features=3, n_informative=3,
    n_redundant=0, n_repeated=0, random_state=0
)

clf_ref = LogisticRegression(random_state=0)
ruido_range = [0, 2, 5, 10, 20, 40, 80]
scores_ruido = []

for n_noise in ruido_range:
    X_noisy = np.hstack([X_base, rng.randn(500, n_noise)])
    sc = StandardScaler().fit_transform(X_noisy)
    score = cross_val_score(clf_ref, sc, y_base, cv=5, scoring="accuracy").mean()
    scores_ruido.append(score)

fig, axs = plt.subplots(1, 2, figsize=(16, 7))

axs[0].plot([3 + n for n in ruido_range], scores_ruido,
            marker="o", linewidth=2.5, color="firebrick", markersize=9)
axs[0].fill_between([3 + n for n in ruido_range], scores_ruido,
                    min(scores_ruido) - 0.01, alpha=0.15, color="firebrick")
axs[0].set_xlabel("Número total de features (informativas + ruido)")
axs[0].set_ylabel("Accuracy (CV=5)")
axs[0].set_title("Degradación del modelo\nal añadir features irrelevantes")
axs[0].set_ylim(min(scores_ruido) - 0.03, max(scores_ruido) + 0.03)
sns.despine(ax=axs[0], offset=10)

# Importancias de un RF sobre dataset con 15 features
X15, y15 = create_dataset()
rf = RandomForestClassifier(n_estimators=200, random_state=0).fit(X15, y15)
importancias = rf.feature_importances_
indices = np.argsort(importancias)[::-1]
colors_bar = ["steelblue" if importancias[i] > np.percentile(importancias, 70)
              else "lightgray" for i in indices]

axs[1].bar(range(15), importancias[indices], color=colors_bar, edgecolor="k", alpha=0.9)
axs[1].set_xticks(range(15))
axs[1].set_xticklabels([f"F{i}" for i in indices], fontsize=11)
axs[1].set_xlabel("Feature")
axs[1].set_ylabel("Importancia (Gini)")
axs[1].set_title("Importancia de features — RandomForest\n(azul: relevantes, gris: ruido)")
sns.despine(ax=axs[1], offset=10)

fig.suptitle("El problema: features irrelevantes perjudican el rendimiento y la interpretabilidad",
             y=1.01)
fig.tight_layout()
plt.savefig("fig1_fs_problema.png", dpi=130, bbox_inches="tight")
plt.close()
print("fig1_fs_problema.png")


# ──────────────────────────────────────────────
# Fig 2: Filtros univariantes — f_classif vs mutual_info
# ──────────────────────────────────────────────
X, y = create_dataset(n_samples=600, n_features=15, n_informative=3)
X_scaled = StandardScaler().fit_transform(X)

selector_f = SelectKBest(f_classif, k="all").fit(X_scaled, y)
selector_mi = SelectKBest(mutual_info_classif, k="all").fit(X_scaled, y)

scores_f = selector_f.scores_
scores_f_norm = scores_f / scores_f.max()
scores_mi = selector_mi.scores_
scores_mi_norm = scores_mi / scores_mi.max()

x = np.arange(15)
width = 0.38

fig, axs = plt.subplots(1, 2, figsize=(18, 7))

axs[0].bar(x - width/2, scores_f_norm, width, label="f_classif (ANOVA F)", color="steelblue",
           alpha=0.85, edgecolor="k")
axs[0].bar(x + width/2, scores_mi_norm, width, label="mutual_info_classif", color="darkorange",
           alpha=0.85, edgecolor="k")
axs[0].axhline(0.2, color="firebrick", linestyle="--", linewidth=1.8, label="Umbral ejemplo (0.2)")
axs[0].set_xticks(x)
axs[0].set_xticklabels([f"F{i}" for i in range(15)], fontsize=11)
axs[0].set_xlabel("Feature")
axs[0].set_ylabel("Score normalizado")
axs[0].set_title("Filtros univariantes: score por feature\n(ambos métodos)")
axs[0].legend(fontsize=12)
sns.despine(ax=axs[0], offset=10)

# p-valores
pvalues = selector_f.pvalues_
colors_p = ["firebrick" if p < 0.05 else "lightgray" for p in pvalues]
axs[1].bar(x, -np.log10(pvalues + 1e-10), color=colors_p, edgecolor="k", alpha=0.9)
axs[1].axhline(-np.log10(0.05), color="gray", linestyle="--", linewidth=2,
               label="p = 0.05")
axs[1].set_xticks(x)
axs[1].set_xticklabels([f"F{i}" for i in range(15)], fontsize=11)
axs[1].set_xlabel("Feature")
axs[1].set_ylabel("-log10(p-valor)")
axs[1].set_title("Significancia estadística por feature\n(rojo: p < 0.05 → seleccionada)")
axs[1].legend(fontsize=12)
sns.despine(ax=axs[1], offset=10)

fig.suptitle("Selección por filtro univariante")
fig.tight_layout()
plt.savefig("fig2_fs_filtros.png", dpi=130, bbox_inches="tight")
plt.close()
print("fig2_fs_filtros.png")


# ──────────────────────────────────────────────
# Fig 3: VarianceThreshold — eliminar features casi constantes
# ──────────────────────────────────────────────
X_var, y_var = create_dataset(n_samples=400, n_features=12, n_informative=4)

# Añadir features casi constantes artificialmente
X_var[:, 8] = 1.0                                   # completamente constante
X_var[:, 9] = rng.choice([0, 1], 400, p=[0.98, 0.02])  # 98% ceros
X_var[:, 10] = rng.normal(0, 0.01, 400)             # varianza casi nula
X_var[:, 11] = rng.normal(0, 0.005, 400)            # varianza casi nula

variances = np.var(X_var, axis=0)
threshold = 0.05
selected_mask = variances > threshold

fig, axs = plt.subplots(1, 2, figsize=(18, 7))

bar_colors = ["steelblue" if sel else "lightcoral" for sel in selected_mask]
axs[0].bar(range(12), variances, color=bar_colors, edgecolor="k", alpha=0.9)
axs[0].axhline(threshold, color="firebrick", linestyle="--", linewidth=2,
               label=f"Umbral de varianza ({threshold})")
axs[0].set_xticks(range(12))
axs[0].set_xticklabels([f"F{i}" for i in range(12)], fontsize=11)
axs[0].set_xlabel("Feature")
axs[0].set_ylabel("Varianza")
axs[0].set_title("VarianceThreshold\n(rojo: eliminadas por baja varianza)")
axs[0].legend(fontsize=12)
sns.despine(ax=axs[0], offset=10)

# Antes y después
n_antes = X_var.shape[1]
selector_vt = VarianceThreshold(threshold=threshold)
X_var_sel = selector_vt.fit_transform(X_var)
n_despues = X_var_sel.shape[1]

etiquetas = ["Features\noriginales", "Features\ntras VarianceThreshold"]
valores = [n_antes, n_despues]
bar_c = ["steelblue", "darkorange"]
bars = axs[1].bar(etiquetas, valores, color=bar_c, edgecolor="k", alpha=0.9, width=0.45)
for bar, val in zip(bars, valores):
    axs[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                str(val), ha="center", va="bottom", fontsize=16, fontweight="bold")
axs[1].set_ylim(0, n_antes + 3)
axs[1].set_ylabel("Número de features")
axs[1].set_title(f"Reducción: {n_antes} → {n_despues} features\n(eliminadas {n_antes - n_despues} casi constantes)")
sns.despine(ax=axs[1], offset=10)

fig.suptitle("VarianceThreshold: eliminar features con varianza casi nula")
fig.tight_layout()
plt.savefig("fig3_fs_variance_threshold.png", dpi=130, bbox_inches="tight")
plt.close()
print("fig3_fs_variance_threshold.png")


# ──────────────────────────────────────────────
# Fig 4: RFE — Recursive Feature Elimination
# Accuracy vs número de features seleccionadas
# ──────────────────────────────────────────────
X_rfe, y_rfe = create_dataset(n_samples=500, n_features=15, n_informative=4)
X_rfe_scaled = StandardScaler().fit_transform(X_rfe)

clf_rfe = LogisticRegression(random_state=0, max_iter=1000)
n_features_range = range(1, 16)
scores_rfe = []

for k in n_features_range:
    rfe = RFE(estimator=LogisticRegression(random_state=0, max_iter=1000), n_features_to_select=k)
    pipe = Pipeline([("rfe", rfe), ("clf", LogisticRegression(random_state=0, max_iter=1000))])
    score = cross_val_score(pipe, X_rfe_scaled, y_rfe, cv=5, scoring="accuracy").mean()
    scores_rfe.append(score)

best_k = n_features_range[np.argmax(scores_rfe)]

fig, axs = plt.subplots(1, 2, figsize=(18, 7))

axs[0].plot(list(n_features_range), scores_rfe, marker="o", linewidth=2.5,
            color="steelblue", markersize=8)
axs[0].axvline(best_k, color="firebrick", linestyle="--", linewidth=2,
               label=f"Óptimo: {best_k} features")
axs[0].scatter([best_k], [scores_rfe[best_k - 1]], color="firebrick", s=150, zorder=5)
axs[0].set_xlabel("Número de features seleccionadas")
axs[0].set_ylabel("Accuracy (CV=5)")
axs[0].set_title("RFE: accuracy según número de features\n(se elimina una en cada iteración)")
axs[0].legend(fontsize=13)
axs[0].set_xticks(list(n_features_range))
sns.despine(ax=axs[0], offset=10)

# Ranking de features por RFE
rfe_final = RFE(estimator=LogisticRegression(random_state=0, max_iter=1000),
                n_features_to_select=best_k).fit(X_rfe_scaled, y_rfe)
ranking = rfe_final.ranking_
colors_rfe = ["steelblue" if r == 1 else "lightgray" for r in ranking]

axs[1].bar(range(15), ranking, color=colors_rfe, edgecolor="k", alpha=0.9)
axs[1].axhline(1, color="firebrick", linestyle="--", linewidth=1.5, label="Seleccionada (rank=1)")
axs[1].set_xticks(range(15))
axs[1].set_xticklabels([f"F{i}" for i in range(15)], fontsize=11)
axs[1].set_xlabel("Feature")
axs[1].set_ylabel("Ranking RFE (1 = seleccionada)")
axs[1].set_title(f"Ranking final de RFE\n(azul: las {best_k} features seleccionadas)")
axs[1].legend(fontsize=12)
sns.despine(ax=axs[1], offset=10)

fig.suptitle("RFE: Eliminación Recursiva de Features")
fig.tight_layout()
plt.savefig("fig4_fs_rfe.png", dpi=130, bbox_inches="tight")
plt.close()
print("fig4_fs_rfe.png")


# ──────────────────────────────────────────────
# Fig 5: SelectFromModel — Lasso vs RandomForest
# ──────────────────────────────────────────────
X_sfm, y_sfm = create_dataset(n_samples=600, n_features=15, n_informative=5)
X_sfm_scaled = StandardScaler().fit_transform(X_sfm)

lasso = Lasso(alpha=0.01, random_state=0).fit(X_sfm_scaled, y_sfm)
rf_sfm = RandomForestClassifier(n_estimators=200, random_state=0).fit(X_sfm_scaled, y_sfm)

sel_lasso = SelectFromModel(lasso, prefit=True)
sel_rf = SelectFromModel(rf_sfm, prefit=True)

mask_lasso = sel_lasso.get_support()
mask_rf = sel_rf.get_support()

coefs_lasso = np.abs(lasso.coef_)
importancias_rf = rf_sfm.feature_importances_

# Calcular umbrales manualmente (media de importancias, comportamiento por defecto)
threshold_lasso = np.mean(coefs_lasso)
threshold_rf = np.mean(importancias_rf)

fig, axs = plt.subplots(1, 2, figsize=(18, 7))

colors_l = ["steelblue" if m else "lightgray" for m in mask_lasso]
axs[0].bar(range(15), coefs_lasso, color=colors_l, edgecolor="k", alpha=0.9)
axs[0].axhline(threshold_lasso, color="firebrick", linestyle="--", linewidth=2,
               label=f"Umbral (media): {threshold_lasso:.3f}")
axs[0].set_xticks(range(15))
axs[0].set_xticklabels([f"F{i}" for i in range(15)], fontsize=11)
axs[0].set_xlabel("Feature")
axs[0].set_ylabel("|Coeficiente Lasso|")
axs[0].set_title(f"SelectFromModel + Lasso\n({mask_lasso.sum()} features seleccionadas — azul)")
axs[0].legend(fontsize=12)
sns.despine(ax=axs[0], offset=10)

colors_rf2 = ["steelblue" if m else "lightgray" for m in mask_rf]
axs[1].bar(range(15), importancias_rf, color=colors_rf2, edgecolor="k", alpha=0.9)
axs[1].axhline(threshold_rf, color="firebrick", linestyle="--", linewidth=2,
               label=f"Umbral (media): {threshold_rf:.3f}")
axs[1].set_xticks(range(15))
axs[1].set_xticklabels([f"F{i}" for i in range(15)], fontsize=11)
axs[1].set_xlabel("Feature")
axs[1].set_ylabel("Importancia (Gini)")
axs[1].set_title(f"SelectFromModel + RandomForest\n({mask_rf.sum()} features seleccionadas — azul)")
axs[1].legend(fontsize=12)
sns.despine(ax=axs[1], offset=10)

fig.suptitle("SelectFromModel: selección basada en importancias del modelo")
fig.tight_layout()
plt.savefig("fig5_fs_selectfrommodel.png", dpi=130, bbox_inches="tight")
plt.close()
print("fig5_fs_selectfrommodel.png")


# ──────────────────────────────────────────────
# Fig 6: Comparación final — escenario con mucho ruido
# Dataset: 3 features informativas + 57 de ruido puro = 60 features
# Pocas muestras (200) → el ruido domina sin selección
# ──────────────────────────────────────────────

X_cmp, y_cmp = make_classification(
    n_samples=200,
    n_features=60,
    n_informative=3,
    n_redundant=0,
    n_repeated=0,
    n_classes=2,
    class_sep=0.7,
    random_state=42,
)

k_cmp = 3  # número real de features informativas

metodos = {
    "Sin selección\n(60 features)": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(random_state=0, max_iter=2000)),
    ]),
    "SelectKBest\n(f_classif, k=3)": Pipeline([
        ("scaler", StandardScaler()),
        ("sel", SelectKBest(f_classif, k=k_cmp)),
        ("clf", LogisticRegression(random_state=0, max_iter=2000)),
    ]),
    "SelectKBest\n(mutual_info, k=3)": Pipeline([
        ("scaler", StandardScaler()),
        ("sel", SelectKBest(mutual_info_classif, k=k_cmp)),
        ("clf", LogisticRegression(random_state=0, max_iter=2000)),
    ]),
    "RFE\n(k=3)": Pipeline([
        ("scaler", StandardScaler()),
        ("sel", RFE(LogisticRegression(random_state=0, max_iter=2000),
                    n_features_to_select=k_cmp)),
        ("clf", LogisticRegression(random_state=0, max_iter=2000)),
    ]),
    "SelectFromModel\n(RandomForest)": Pipeline([
        ("scaler", StandardScaler()),
        ("sel", SelectFromModel(RandomForestClassifier(n_estimators=200, random_state=0))),
        ("clf", LogisticRegression(random_state=0, max_iter=2000)),
    ]),
}

nombres = list(metodos.keys())
scores_cmp = []
scores_std = []
for nombre, pipe in metodos.items():
    cv_scores = cross_val_score(pipe, X_cmp, y_cmp, cv=10, scoring="accuracy")
    scores_cmp.append(cv_scores.mean())
    scores_std.append(cv_scores.std())

# Calcular cuántas features elige SelectFromModel
pipe_sfm = metodos["SelectFromModel\n(RandomForest)"]
pipe_sfm.fit(X_cmp, y_cmp)
n_sfm = pipe_sfm.named_steps["sel"].transform(
    StandardScaler().fit_transform(X_cmp)
).shape[1]
n_features_sel = [60, k_cmp, k_cmp, k_cmp, n_sfm]

fig, axs = plt.subplots(1, 2, figsize=(20, 7))

# Panel izquierdo: accuracy con barras de error
bar_colors_cmp = ["lightcoral"] + ["steelblue"] * (len(nombres) - 1)
bars = axs[0].barh(nombres, scores_cmp, xerr=scores_std,
                   color=bar_colors_cmp, edgecolor="k", alpha=0.9,
                   height=0.55, error_kw=dict(ecolor="black", capsize=5, linewidth=2))

for bar, score, std in zip(bars, scores_cmp, scores_std):
    axs[0].text(bar.get_width() + std + 0.008,
                bar.get_y() + bar.get_height() / 2,
                f"{score:.3f}", va="center", fontsize=14, fontweight="bold")

axs[0].axvline(scores_cmp[0], color="firebrick", linestyle="--", linewidth=2,
               label="Baseline sin selección")
axs[0].set_xlabel("Accuracy (CV=10)")
axs[0].set_title("Accuracy con y sin Feature Selection\n(200 muestras, 60 features — solo 3 informativas)")
axs[0].set_xlim(min(scores_cmp) - 0.07, max(scores_cmp) + 0.10)
axs[0].legend(fontsize=12)
sns.despine(ax=axs[0], offset=10)

# Panel derecho: número de features seleccionadas por cada método
colores_n = ["lightcoral"] + ["steelblue"] * (len(nombres) - 1)
bars2 = axs[1].barh(nombres, n_features_sel, color=colores_n,
                    edgecolor="k", alpha=0.9, height=0.55)
for bar, n in zip(bars2, n_features_sel):
    axs[1].text(bar.get_width() + 0.4,
                bar.get_y() + bar.get_height() / 2,
                str(n), va="center", fontsize=14, fontweight="bold")

axs[1].axvline(k_cmp, color="green", linestyle="--", linewidth=2,
               label=f"Features informativas reales ({k_cmp})")
axs[1].set_xlabel("Features seleccionadas")
axs[1].set_title("Features retenidas por cada método\n(verde: número real de features útiles)")
axs[1].set_xlim(0, 75)
axs[1].legend(fontsize=12)
sns.despine(ax=axs[1], offset=10)

fig.suptitle("Comparación de métodos de Feature Selection\n"
             "(200 muestras, 60 features: el ruido domina sin selección)",
             y=1.01)
fig.tight_layout()
plt.savefig("fig6_fs_comparacion.png", dpi=130, bbox_inches="tight")
plt.close()
print("fig6_fs_comparacion.png")


print("\nTodas las imagenes generadas correctamente.")
