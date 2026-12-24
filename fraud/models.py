"""The models. All of them only see the payment itself."""

from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODELS = {
    "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(alpha=20, max_iter=500)),
    "logistic, weighted": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(alpha=20, max_iter=500, class_weight="balanced")),
    "boosted trees": lambda: HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=150, max_leaf_nodes=8, min_samples_leaf=40, l2_regularization=10, random_state=0),
    "extra trees": lambda: ExtraTreesClassifier(
        150, min_samples_leaf=2, max_features=8, n_jobs=-1, random_state=0),
}
