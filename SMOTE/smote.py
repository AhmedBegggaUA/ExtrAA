"""
Genera las imágenes para SMOTE_explicacion.md
Basado en: https://imbalanced-learn.org/stable/auto_examples/over-sampling/plot_comparison_over_sampling.html
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import MiniBatchKMeans
from imblearn import FunctionSampler
from imblearn.over_sampling import (
    RandomOverSampler, SMOTE, ADASYN,
    BorderlineSMOTE, SVMSMOTE, KMeansSMOTE,
)
from imblearn.pipeline import make_pipeline

sns.set_context("poster")


# ──────────────────────────────────────────────
# Helpers (igual que en la página oficial)
# ──────────────────────────────────────────────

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


def plot_resampling(X, y, sampler, ax, title=None):
    X_res, y_res = sampler.fit_resample(X, y)
    ax.scatter(X_res[:, 0], X_res[:, 1], c=y_res, alpha=0.8, edgecolor="k")
    if title is None:
        title = f"Resampling con {sampler.__class__.__name__}"
    ax.set_title(title)
    sns.despine(ax=ax, offset=10)


def plot_decision_function(X, y, clf, ax, title=None):
    plot_step = 0.02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, plot_step),
        np.arange(y_min, y_max, plot_step),
    )
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.4)
    ax.scatter(X[:, 0], X[:, 1], alpha=0.8, c=y, edgecolor="k")
    if title is not None:
        ax.set_title(title)
    sns.despine(ax=ax, offset=10)


clf = LogisticRegression()


# ──────────────────────────────────────────────
# Fig 1: Influencia del ratio de desbalanceo
# ──────────────────────────────────────────────
fig, axs = plt.subplots(nrows=2, ncols=2, figsize=(15, 12))

weights_arr = (
    (0.01, 0.01, 0.98),
    (0.01, 0.05, 0.94),
    (0.2, 0.1, 0.7),
    (0.33, 0.33, 0.33),
)
for ax, weights in zip(axs.ravel(), weights_arr):
    X, y = create_dataset(n_samples=300, weights=weights)
    clf.fit(X, y)
    plot_decision_function(X, y, clf, ax, title=f"weights={weights}")

fig.suptitle("Frontera de decision - LogisticRegression\n(mayor desbalanceo = peor clasificacion)", y=1.01)
fig.tight_layout()
plt.savefig("fig1_balancing_ratio.png", dpi=130, bbox_inches="tight")
plt.close()
print("fig1_balancing_ratio.png")


# ──────────────────────────────────────────────
# Fig 2: Random over-sampling vs sin resampling
# ──────────────────────────────────────────────
X, y = create_dataset(n_samples=100, weights=(0.05, 0.25, 0.7))

fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(15, 7))

clf.fit(X, y)
plot_decision_function(X, y, clf, axs[0], title="Sin resampling")

sampler = RandomOverSampler(random_state=0)
model = make_pipeline(sampler, clf).fit(X, y)
plot_decision_function(X, y, model, axs[1], title="Con RandomOverSampler")

fig.suptitle("Frontera de decision - LogisticRegression")
fig.tight_layout()
plt.savefig("fig2_random_oversampler.png", dpi=130, bbox_inches="tight")
plt.close()
print("fig2_random_oversampler.png")


# ──────────────────────────────────────────────
# Fig 3: Bootstrap normal vs suavizado
# ──────────────────────────────────────────────
fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(15, 7))

sampler.set_params(shrinkage=None)
plot_resampling(X, y, sampler, ax=axs[0], title="Bootstrap normal")

sampler.set_params(shrinkage=0.3)
plot_resampling(X, y, sampler, ax=axs[1], title="Bootstrap suavizado (shrinkage=0.3)")

fig.suptitle("Resampling con RandomOverSampler")
fig.tight_layout()
plt.savefig("fig3_bootstrap.png", dpi=130, bbox_inches="tight")
plt.close()
print("fig3_bootstrap.png")


# ──────────────────────────────────────────────
# Fig 4: Original / RandomOS / SMOTE / ADASYN
# ──────────────────────────────────────────────
X, y = create_dataset(n_samples=150, weights=(0.1, 0.2, 0.7))

fig, axs = plt.subplots(nrows=2, ncols=2, figsize=(15, 15))

samplers = [
    FunctionSampler(),
    RandomOverSampler(random_state=0),
    SMOTE(random_state=0),
    ADASYN(random_state=0),
]
titles = [
    "Dataset original",
    "RandomOverSampler",
    "SMOTE",
    "ADASYN",
]
for ax, sampler, title in zip(axs.ravel(), samplers, titles):
    plot_resampling(X, y, sampler, ax, title=title)

fig.suptitle("Comparacion de tecnicas de over-sampling")
fig.tight_layout()
plt.savefig("fig4_smote_adasyn.png", dpi=130, bbox_inches="tight")
plt.close()
print("fig4_smote_adasyn.png")


# ──────────────────────────────────────────────
# Fig 5: Frontera de decision sin sampler / ADASYN / SMOTE
# ──────────────────────────────────────────────
X, y = create_dataset(n_samples=150, weights=(0.05, 0.25, 0.7))

fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(20, 6))

models = {
    "Sin sampler": clf,
    "ADASYN": make_pipeline(ADASYN(random_state=0), clf),
    "SMOTE": make_pipeline(SMOTE(random_state=0), clf),
}
for ax, (title, model) in zip(axs, models.items()):
    model.fit(X, y)
    plot_decision_function(X, y, model, ax=ax, title=title)

fig.suptitle("Frontera de decision - LogisticRegression")
fig.tight_layout()
plt.savefig("fig5_decision_smote_adasyn.png", dpi=130, bbox_inches="tight")
plt.close()
print("fig5_decision_smote_adasyn.png")


# ──────────────────────────────────────────────
# Fig 6: Variantes de SMOTE (5 variantes x 2 columnas)
# ──────────────────────────────────────────────
X, y = create_dataset(n_samples=5000, weights=(0.01, 0.05, 0.94), class_sep=0.8)

fig, axs = plt.subplots(5, 2, figsize=(15, 30))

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

for ax_row, sampler in zip(axs, samplers):
    model = make_pipeline(sampler, clf).fit(X, y)
    plot_decision_function(
        X, y, clf, ax_row[0],
        title=f"Frontera - {sampler.__class__.__name__}"
    )
    plot_resampling(X, y, sampler, ax_row[1])

fig.suptitle("Variantes de SMOTE: frontera de decision y resampling", y=1.005)
fig.tight_layout()
plt.savefig("fig6_smote_variants.png", dpi=130, bbox_inches="tight")
plt.close()
print("fig6_smote_variants.png")

print("\nTodas las imagenes generadas correctamente.")