"""What each algorithm needs from its data, and which local trainer runs it.

Algorithm names arrive as free text. `resolve` maps one to a trainer available in
this environment and says so plainly when that trainer is a stand-in. The profile
describes the columns and hidden signal that suit the algorithm's family, which
is what makes a per-algorithm dataset different from a generic one.
"""
from __future__ import annotations

import re

PROFILES = {
    "linear": {"structure": "linear", "types": ["numeric", "integer", "boolean"], "max_features": 12,
               "needs": "mostly numeric, weakly correlated columns with additive effects"},
    "tree": {"structure": "threshold", "types": ["numeric", "integer", "categorical", "boolean", "datetime"],
             "max_features": 14, "needs": "mixed numeric and categorical columns with cut-offs and interactions"},
    "boosting": {"structure": "interaction", "types": ["numeric", "integer", "categorical", "boolean", "datetime"],
                 "max_features": 14, "needs": "informative numeric and count columns whose effects depend on each other"},
    "distance": {"structure": "smooth", "types": ["numeric"], "max_features": 8,
                 "needs": "few, numeric, similarly scaled columns where nearby rows behave alike"},
    "neural": {"structure": "smooth", "types": ["numeric", "boolean"], "max_features": 12,
               "needs": "numeric columns with smooth non-linear effects"},
    "cluster": {"structure": "linear", "types": ["numeric"], "max_features": 8,
                "needs": "few numeric columns that separate groups by distance"},
}

# (what the name mentions, trainer, kind, names the trainer truly implements)
_SUPERVISED = [
    (r"extra.?tree|extremely random", "extra_trees", "tree", r"extra"),
    (r"random.?forest|bagg", "random_forest", "tree", r"random.?forest"),
    (r"ada.?boost", "adaboost", "boosting", r"."),
    (r"xgb|lightgbm|lgbm|catboost|hist", "hist_gradient_boosting", "boosting", r"hist"),
    (r"boost|gbm|gbdt", "gradient_boosting", "boosting", r"gradient.?boost|gbm|gbdt"),
    (r"tree|cart", "decision_tree", "tree", r"decision|cart"),
    (r"support.?vector|\bsv[mcr]\b", "svm", "distance", r"."),
    (r"neighbo|knn", "k_nearest_neighbors", "distance", r"."),
    (r"neural|mlp|perceptron|network|deep|lstm|transformer|tabnet", "mlp_neural_network", "neural",
     r"mlp|perceptron|^neural"),
    (r"ridge", "ridge", "linear", r"^ridge"),
    (r"logistic|linear|lasso|elastic|ols|regress", "linear", "linear", r"logistic|linear|ols"),
]
_CLUSTER = [
    (r"gaussian|gmm|mixture", "gaussian_mixture", r"."),
    (r"dbscan|density|optics", "dbscan", r"^dbscan"),
    (r"birch", "birch", r"."),
    (r"agglom|hierarch|ward", "agglomerative", r"."),
    (r"k.?means", "kmeans", r"^k.?means$|^k.?means clustering$"),
]


def trainable(task_type: str) -> list[str]:
    """Algorithm names this environment can train for a task."""
    from .clustering import cluster_search_spaces
    from .search import candidate_search_spaces
    if task_type == "clustering":
        return sorted(cluster_search_spaces())
    return [*candidate_search_spaces(task_type), "mlp_neural_network"]


def resolve(name: str, family: str, task_type: str) -> dict:
    """Map a named algorithm to {trainer, kind, modality, stand_in, profile}."""
    text = re.sub(r"[_\-\s]+", " ", name.lower()).strip()
    trainer, kind, exact = None, "tree", False
    for source in (text, re.sub(r"[_\-\s]+", " ", family.lower())):
        if trainer:
            break
        if task_type == "clustering":
            for pattern, target, real in _CLUSTER:
                if re.search(pattern, source):
                    trainer, kind, exact = target, "cluster", bool(re.search(real, text))
                    break
            continue
        for pattern, target, how, real in _SUPERVISED:
            if re.search(pattern, source):
                trainer, kind, exact = target, how, bool(re.search(real, text))
                break
    if trainer is None:
        trainer, kind = ("kmeans", "cluster") if task_type == "clustering" else ("random_forest", "tree")
    regression = task_type == "regression"
    if trainer == "svm":
        trainer = "support_vector_regression" if regression else "support_vector_machine"
    elif trainer == "linear":
        trainer = "linear_regression" if regression else "logistic_regression"
        exact = bool(re.search(r"linear|ols" if regression else r"logistic", text))
        if regression and re.search(r"lasso|elastic", text):
            trainer, exact = "ridge", False
    elif trainer == "ridge" and not regression:
        trainer, exact = "logistic_regression", False
    return {"trainer": trainer, "kind": kind, "modality": "dl" if trainer == "mlp_neural_network" else "ml",
            "stand_in": not exact and trainer != text.replace(" ", "_"), "profile": PROFILES[kind]}
