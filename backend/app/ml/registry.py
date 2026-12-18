"""Algorithm Registry: metadata, builders, and hyperparameter search spaces."""

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from sklearn.cluster import AgglomerativeClustering, Birch, DBSCAN, KMeans, MiniBatchKMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
    RidgeClassifier,
)
from sklearn.mixture import GaussianMixture
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, LocalOutlierFactor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import LinearSVC, OneClassSVM, SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from app.core.config import RANDOM_STATE, SVM_ROW_CAP

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False


@dataclass
class AlgorithmSpec:
    name: str
    family: str
    task_group: str  # "classification" | "regression" | "clustering" | "anomaly_detection"
    requires_scaling: bool
    supports_class_weight: bool
    cost_tier: str  # "fast" | "medium" | "heavy"
    max_rows: Optional[int]
    builder: Callable[..., Any]
    search_space: dict[str, tuple] = field(default_factory=dict)


def _clf_specs(n_train: int, n_classes: int) -> list[AlgorithmSpec]:
    k = min(5, max(1, n_train - 1))
    specs = [
        AlgorithmSpec(
            name="Logistic Regression",
            family="Linear Model",
            task_group="classification",
            requires_scaling=True,
            supports_class_weight=True,
            cost_tier="fast",
            max_rows=None,
            builder=lambda cw=None: LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, class_weight=cw),
            search_space={"C": ("float_log", 0.01, 20.0)},
        ),
        AlgorithmSpec(
            name="Ridge Classifier",
            family="Linear Model",
            task_group="classification",
            requires_scaling=True,
            supports_class_weight=True,
            cost_tier="fast",
            max_rows=None,
            builder=lambda cw=None: RidgeClassifier(random_state=RANDOM_STATE, class_weight=cw),
            search_space={"alpha": ("float_log", 0.01, 50.0)},
        ),
        AlgorithmSpec(
            name="Linear SVM",
            family="Support Vector Machine",
            task_group="classification",
            requires_scaling=True,
            supports_class_weight=True,
            cost_tier="fast",
            max_rows=None,
            builder=lambda cw=None: LinearSVC(max_iter=5000, random_state=RANDOM_STATE, class_weight=cw),
            search_space={"C": ("float_log", 0.01, 10.0)},
        ),
        AlgorithmSpec(
            name="SVM (RBF Kernel)",
            family="Support Vector Machine",
            task_group="classification",
            requires_scaling=True,
            supports_class_weight=True,
            cost_tier="heavy",
            max_rows=SVM_ROW_CAP,
            builder=lambda cw=None: SVC(probability=True, random_state=RANDOM_STATE, class_weight=cw),
            search_space={"C": ("float_log", 0.1, 20.0), "gamma": ("categorical", ["scale", "auto"])},
        ),
        AlgorithmSpec(
            name="Gaussian Naive Bayes",
            family="Probabilistic",
            task_group="classification",
            requires_scaling=True,
            supports_class_weight=False,
            cost_tier="fast",
            max_rows=None,
            builder=lambda cw=None: GaussianNB(),
            search_space={"var_smoothing": ("float_log", 1e-11, 1e-6)},
        ),
        AlgorithmSpec(
            name="K-Nearest Neighbors",
            family="Instance-Based",
            task_group="classification",
            requires_scaling=True,
            supports_class_weight=False,
            cost_tier="medium",
            max_rows=SVM_ROW_CAP,
            builder=lambda cw=None: KNeighborsClassifier(n_neighbors=k),
            search_space={"n_neighbors": ("int", 3, min(15, max(3, n_train // 4))), "weights": ("categorical", ["uniform", "distance"])},
        ),
        AlgorithmSpec(
            name="Decision Tree",
            family="Tree-Based",
            task_group="classification",
            requires_scaling=False,
            supports_class_weight=True,
            cost_tier="fast",
            max_rows=None,
            builder=lambda cw=None: DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight=cw),
            search_space={"max_depth": ("int", 3, 20), "min_samples_split": ("int", 2, 15)},
        ),
        AlgorithmSpec(
            name="Random Forest",
            family="Ensemble",
            task_group="classification",
            requires_scaling=False,
            supports_class_weight=True,
            cost_tier="medium",
            max_rows=None,
            builder=lambda cw=None: RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1, class_weight=cw),
            search_space={"n_estimators": ("int", 100, 300), "max_depth": ("int", 4, 24), "min_samples_split": ("int", 2, 10)},
        ),
        AlgorithmSpec(
            name="Extra Trees",
            family="Ensemble",
            task_group="classification",
            requires_scaling=False,
            supports_class_weight=True,
            cost_tier="medium",
            max_rows=None,
            builder=lambda cw=None: ExtraTreesClassifier(n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1, class_weight=cw),
            search_space={"n_estimators": ("int", 100, 300), "max_depth": ("int", 4, 24)},
        ),
        AlgorithmSpec(
            name="Gradient Boosting",
            family="Boosting",
            task_group="classification",
            requires_scaling=False,
            supports_class_weight=False,
            cost_tier="heavy",
            max_rows=None,
            builder=lambda cw=None: GradientBoostingClassifier(random_state=RANDOM_STATE),
            search_space={"n_estimators": ("int", 80, 220), "learning_rate": ("float_log", 0.02, 0.25), "max_depth": ("int", 2, 6)},
        ),
        AlgorithmSpec(
            name="HistGradientBoosting",
            family="Boosting",
            task_group="classification",
            requires_scaling=False,
            supports_class_weight=True,
            cost_tier="fast",
            max_rows=None,
            builder=lambda cw=None: HistGradientBoostingClassifier(random_state=RANDOM_STATE, class_weight=cw),
            search_space={"learning_rate": ("float_log", 0.02, 0.25), "max_iter": ("int", 80, 250), "max_leaf_nodes": ("int", 15, 63)},
        ),
        AlgorithmSpec(
            name="MLP Neural Network",
            family="Neural Network",
            task_group="classification",
            requires_scaling=True,
            supports_class_weight=False,
            cost_tier="heavy",
            max_rows=None,
            builder=lambda cw=None: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=(n_train >= 100), random_state=RANDOM_STATE),
            search_space={"alpha": ("float_log", 1e-5, 1e-1), "learning_rate_init": ("float_log", 1e-4, 1e-2)},
        ),
        AlgorithmSpec(
            name="Linear Discriminant Analysis",
            family="Linear Model",
            task_group="classification",
            requires_scaling=True,
            supports_class_weight=False,
            cost_tier="fast",
            max_rows=None,
            builder=lambda cw=None: LinearDiscriminantAnalysis(),
            search_space={},
        ),
    ]

    if HAS_XGB:
        specs.append(
            AlgorithmSpec(
                name="XGBoost",
                family="Boosting",
                task_group="classification",
                requires_scaling=False,
                supports_class_weight=False,
                cost_tier="medium",
                max_rows=None,
                builder=lambda cw=None: XGBClassifier(
                    n_estimators=150,
                    learning_rate=0.1,
                    max_depth=5,
                    random_state=RANDOM_STATE,
                    eval_metric="logloss" if n_classes == 2 else "mlogloss",
                    n_jobs=-1,
                ),
                search_space={"n_estimators": ("int", 100, 300), "max_depth": ("int", 3, 9), "learning_rate": ("float_log", 0.02, 0.25)},
            )
        )

    if HAS_LGBM:
        specs.append(
            AlgorithmSpec(
                name="LightGBM",
                family="Boosting",
                task_group="classification",
                requires_scaling=False,
                supports_class_weight=True,
                cost_tier="fast",
                max_rows=None,
                builder=lambda cw=None: LGBMClassifier(
                    n_estimators=150,
                    learning_rate=0.1,
                    random_state=RANDOM_STATE,
                    class_weight=cw,
                    verbose=-1,
                    n_jobs=-1,
                ),
                search_space={"n_estimators": ("int", 100, 300), "num_leaves": ("int", 15, 63), "learning_rate": ("float_log", 0.02, 0.25)},
            )
        )

    return specs


def _reg_specs(n_train: int) -> list[AlgorithmSpec]:
    k = min(5, max(1, n_train - 1))
    specs = [
        AlgorithmSpec(
            name="Linear Regression",
            family="Linear Model",
            task_group="regression",
            requires_scaling=True,
            supports_class_weight=False,
            cost_tier="fast",
            max_rows=None,
            builder=lambda: LinearRegression(),
            search_space={},
        ),
        AlgorithmSpec(
            name="Ridge Regression",
            family="Regularized Linear",
            task_group="regression",
            requires_scaling=True,
            supports_class_weight=False,
            cost_tier="fast",
            max_rows=None,
            builder=lambda: Ridge(random_state=RANDOM_STATE),
            search_space={"alpha": ("float_log", 0.01, 50.0)},
        ),
        AlgorithmSpec(
            name="Lasso Regression",
            family="Regularized Linear",
            task_group="regression",
            requires_scaling=True,
            supports_class_weight=False,
            cost_tier="fast",
            max_rows=None,
            builder=lambda: Lasso(max_iter=3000, random_state=RANDOM_STATE),
            search_space={"alpha": ("float_log", 0.001, 10.0)},
        ),
        AlgorithmSpec(
            name="Elastic Net",
            family="Regularized Linear",
            task_group="regression",
            requires_scaling=True,
            supports_class_weight=False,
            cost_tier="fast",
            max_rows=None,
            builder=lambda: ElasticNet(max_iter=3000, random_state=RANDOM_STATE),
            search_space={"alpha": ("float_log", 0.001, 10.0), "l1_ratio": ("float", 0.1, 0.9)},
        ),
        AlgorithmSpec(
            name="SVR (RBF Kernel)",
            family="Support Vector Machine",
            task_group="regression",
            requires_scaling=True,
            supports_class_weight=False,
            cost_tier="heavy",
            max_rows=SVM_ROW_CAP,
            builder=lambda: SVR(),
            search_space={"C": ("float_log", 0.1, 50.0), "gamma": ("categorical", ["scale", "auto"])},
        ),
        AlgorithmSpec(
            name="K-Nearest Neighbors",
            family="Instance-Based",
            task_group="regression",
            requires_scaling=True,
            supports_class_weight=False,
            cost_tier="medium",
            max_rows=SVM_ROW_CAP,
            builder=lambda: KNeighborsRegressor(n_neighbors=k),
            search_space={"n_neighbors": ("int", 3, min(15, max(3, n_train // 4))), "weights": ("categorical", ["uniform", "distance"])},
        ),
        AlgorithmSpec(
            name="Decision Tree Regressor",
            family="Tree-Based",
            task_group="regression",
            requires_scaling=False,
            supports_class_weight=False,
            cost_tier="fast",
            max_rows=None,
            builder=lambda: DecisionTreeRegressor(random_state=RANDOM_STATE),
            search_space={"max_depth": ("int", 3, 20), "min_samples_split": ("int", 2, 15)},
        ),
        AlgorithmSpec(
            name="Random Forest Regressor",
            family="Ensemble",
            task_group="regression",
            requires_scaling=False,
            supports_class_weight=False,
            cost_tier="medium",
            max_rows=None,
            builder=lambda: RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1),
            search_space={"n_estimators": ("int", 100, 300), "max_depth": ("int", 4, 24), "min_samples_split": ("int", 2, 10)},
        ),
        AlgorithmSpec(
            name="Extra Trees Regressor",
            family="Ensemble",
            task_group="regression",
            requires_scaling=False,
            supports_class_weight=False,
            cost_tier="medium",
            max_rows=None,
            builder=lambda: ExtraTreesRegressor(n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1),
            search_space={"n_estimators": ("int", 100, 300), "max_depth": ("int", 4, 24)},
        ),
        AlgorithmSpec(
            name="Gradient Boosting Regressor",
            family="Boosting",
            task_group="regression",
            requires_scaling=False,
            supports_class_weight=False,
            cost_tier="heavy",
            max_rows=None,
            builder=lambda: GradientBoostingRegressor(random_state=RANDOM_STATE),
            search_space={"n_estimators": ("int", 80, 220), "learning_rate": ("float_log", 0.02, 0.25), "max_depth": ("int", 2, 6)},
        ),
        AlgorithmSpec(
            name="HistGradientBoosting Regressor",
            family="Boosting",
            task_group="regression",
            requires_scaling=False,
            supports_class_weight=False,
            cost_tier="fast",
            max_rows=None,
            builder=lambda: HistGradientBoostingRegressor(random_state=RANDOM_STATE),
            search_space={"learning_rate": ("float_log", 0.02, 0.25), "max_iter": ("int", 80, 250), "max_leaf_nodes": ("int", 15, 63)},
        ),
        AlgorithmSpec(
            name="MLP Regressor",
            family="Neural Network",
            task_group="regression",
            requires_scaling=True,
            supports_class_weight=False,
            cost_tier="heavy",
            max_rows=None,
            builder=lambda: MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=(n_train >= 100), random_state=RANDOM_STATE),
            search_space={"alpha": ("float_log", 1e-5, 1e-1), "learning_rate_init": ("float_log", 1e-4, 1e-2)},
        ),
    ]

    if HAS_XGB:
        specs.append(
            AlgorithmSpec(
                name="XGBoost Regressor",
                family="Boosting",
                task_group="regression",
                requires_scaling=False,
                supports_class_weight=False,
                cost_tier="medium",
                max_rows=None,
                builder=lambda: XGBRegressor(n_estimators=150, learning_rate=0.1, max_depth=5, random_state=RANDOM_STATE, n_jobs=-1),
                search_space={"n_estimators": ("int", 100, 300), "max_depth": ("int", 3, 9), "learning_rate": ("float_log", 0.02, 0.25)},
            )
        )

    if HAS_LGBM:
        specs.append(
            AlgorithmSpec(
                name="LightGBM Regressor",
                family="Boosting",
                task_group="regression",
                requires_scaling=False,
                supports_class_weight=False,
                cost_tier="fast",
                max_rows=None,
                builder=lambda: LGBMRegressor(n_estimators=150, learning_rate=0.1, random_state=RANDOM_STATE, verbose=-1, n_jobs=-1),
                search_space={"n_estimators": ("int", 100, 300), "num_leaves": ("int", 15, 63), "learning_rate": ("float_log", 0.02, 0.25)},
            )
        )

    return specs


def _clustering_specs(n_samples: int) -> list[AlgorithmSpec]:
    k = min(5, max(2, n_samples // 15))
    return [
        AlgorithmSpec("K-Means", "Centroid-Based", "clustering", True, False, "fast", None, lambda: KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)),
        AlgorithmSpec("Mini-Batch K-Means", "Centroid-Based", "clustering", True, False, "fast", None, lambda: MiniBatchKMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=5)),
        AlgorithmSpec("Agglomerative Clustering", "Hierarchical", "clustering", True, False, "medium", 4000, lambda: AgglomerativeClustering(n_clusters=k)),
        AlgorithmSpec("DBSCAN", "Density-Based", "clustering", True, False, "fast", 5000, lambda: DBSCAN(eps=0.8, min_samples=max(3, min(10, n_samples // 20)))),
        AlgorithmSpec("Gaussian Mixture", "Probabilistic", "clustering", True, False, "medium", None, lambda: GaussianMixture(n_components=k, random_state=RANDOM_STATE)),
        AlgorithmSpec("BIRCH", "Hierarchical", "clustering", True, False, "fast", None, lambda: Birch(n_clusters=k)),
    ]


def _anomaly_specs(n_samples: int) -> list[AlgorithmSpec]:
    return [
        AlgorithmSpec("Isolation Forest", "Tree-Based", "anomaly_detection", False, False, "fast", None, lambda: IsolationForest(contamination=0.05, random_state=RANDOM_STATE)),
        AlgorithmSpec("Local Outlier Factor", "Density-Based", "anomaly_detection", True, False, "medium", 5000, lambda: LocalOutlierFactor(n_neighbors=min(20, max(2, n_samples - 1)), novelty=True, contamination=0.05)),
        AlgorithmSpec("One-Class SVM", "Boundary-Based", "anomaly_detection", True, False, "heavy", 4000, lambda: OneClassSVM(gamma="scale", nu=0.05)),
    ]


def get_algorithm_registry(task_type: str, n_train: int, n_classes: int = 2) -> list[AlgorithmSpec]:
    """Return all registered algorithm specs compatible with the given task type."""
    if task_type in ("binary_classification", "multiclass_classification"):
        return _clf_specs(n_train, n_classes)
    if task_type == "regression":
        return _reg_specs(n_train)
    if task_type == "clustering":
        return _clustering_specs(n_train)
    if task_type == "anomaly_detection":
        return _anomaly_specs(n_train)
    return []
