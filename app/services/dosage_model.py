"""Dosage regression algorithms (Ridge, RF, GB, XGBoost, Decision Tree, KNN)."""
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

DOSAGE_ZOO = {
    "ridge": lambda: Ridge(alpha=1.0),
    "rf": lambda: RandomForestRegressor(n_estimators=120, max_depth=8, random_state=42, n_jobs=-1),
    "gb": lambda: GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.06, random_state=42),
    "dt": lambda: DecisionTreeRegressor(max_depth=8, min_samples_leaf=5, random_state=42),
    "knn": lambda: KNeighborsRegressor(n_neighbors=7, weights="distance"),
}
if HAS_XGB:
    DOSAGE_ZOO["xgb"] = lambda: XGBRegressor(
        n_estimators=180, max_depth=4, learning_rate=0.06, random_state=42, verbosity=0
    )

PARAM_GRIDS = {
    "ridge": {"alpha": [0.1, 1.0, 10.0]},
    "rf": {"n_estimators": [100, 150], "max_depth": [6, 8]},
    "gb": {"n_estimators": [120, 180], "max_depth": [2, 3]},
    "dt": {"max_depth": [5, 8, 12], "min_samples_leaf": [3, 5, 10]},
    "knn": {"n_neighbors": [5, 7, 11], "weights": ["uniform", "distance"]},
    "xgb": {"n_estimators": [150, 220], "max_depth": [3, 4]},
}
