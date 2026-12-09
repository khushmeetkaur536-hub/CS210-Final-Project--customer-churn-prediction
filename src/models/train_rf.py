from sklearn.ensemble import RandomForestClassifier

from src.models.model_utils import train_models

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=2
)

train_models(model, "rf")