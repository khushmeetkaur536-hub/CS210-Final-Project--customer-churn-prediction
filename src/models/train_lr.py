from sklearn.linear_model import LogisticRegression

from src.models.model_utils import train_models

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

train_models(model, "lr")
