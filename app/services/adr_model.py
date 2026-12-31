"""ADR risk classification algorithms (LogReg, RF, GB, XGBoost, Decision Tree, KNN)."""
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

ADR_ZOO = {
    "logreg": lambda: LogisticRegression(max_iter=500, class_weight="balanced", random_state=42),
    "rf": lambda: RandomForestClassifier(
        n_estimators=150, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1
    ),
    "gb": lambda: GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=42),
    "dt": lambda: DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=42),
    "knn": lambda: KNeighborsClassifier(n_neighbors=7, weights="distance"),
}
if HAS_XGB:
    ADR_ZOO["xgb"] = lambda: XGBClassifier(
        n_estimators=180, max_depth=4, eval_metric="logloss", random_state=42, verbosity=0
    )

PARAM_GRIDS = {
    "logreg": {"C": [0.1, 1.0, 10.0]},
    "rf": {"n_estimators": [100, 150], "max_depth": [6, 8]},
    "gb": {"n_estimators": [120, 180], "max_depth": [2, 3]},
    "dt": {"max_depth": [5, 8, 12], "min_samples_leaf": [3, 5, 10]},
    "knn": {"n_neighbors": [5, 7, 11], "weights": ["uniform", "distance"]},
    "xgb": {"n_estimators": [150, 220], "max_depth": [3, 4]},
}
