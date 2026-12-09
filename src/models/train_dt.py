from sklearn.tree import DecisionTreeClassifier

from src.models.model_utils import train_models

model = DecisionTreeClassifier(
    max_depth=8,
    min_samples_leaf=10,
    class_weight="balanced",
    random_state=42
)

train_models(model, "dt")