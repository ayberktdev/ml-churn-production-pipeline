from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import CATEGORICAL_COLS, NUMERIC_COLS, RANDOM_STATE
from src.preprocessing import build_preprocessor, split_data


def evaluate_model(pipeline, X_val, y_val):
    y_proba = pipeline.predict_proba(X_val)[:, 1]
    y_pred = pipeline.predict(X_val)
    return {
        "pr_auc": average_precision_score(y_val, y_proba),
        "roc_auc": roc_auc_score(y_val, y_proba),
        "f1": f1_score(y_val, y_pred),
        "precision": precision_score(y_val, y_pred),
        "recall": recall_score(y_val, y_pred),
    }


def build_model_pipeline(classifier):
    preprocessor = build_preprocessor(NUMERIC_COLS, CATEGORICAL_COLS)
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])


def plot_confusion_matrix(y_true, y_pred, title):
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax)
    ax.set_title(title)
    plt.tight_layout()
    return fig


def train_and_log():
    best_pipeline = None
    mlflow.set_experiment("telco-churn-prediction")
    X_train, X_test, y_train, y_test = split_data()
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    models = {
        "baseline_logreg": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "xgboost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            verbose=-1,
        ),
    }

    best_score = -1.0
    best_run_id = None

    for name, clf in models.items():
        with mlflow.start_run(run_name=name):
            pipeline = build_model_pipeline(clf)
            pipeline.fit(X_train, y_train)
            metrics = evaluate_model(pipeline, X_test, y_test)

            mlflow.log_params(clf.get_params())
            mlflow.log_metrics(metrics)

            fig = plot_confusion_matrix(y_test, pipeline.predict(X_test), title=name)
            mlflow.log_figure(fig, "confusion_matrix.png")
            plt.close(fig)

            mlflow.sklearn.log_model(
                pipeline,
                name="model",
                serialization_format="cloudpickle",
            )

            if metrics["pr_auc"] > best_score:
                best_score = metrics["pr_auc"]
                best_run_id = mlflow.active_run().info.run_id
                best_pipeline = pipeline

            if best_pipeline is not None:
                Path("models").mkdir(exist_ok=True)
                joblib.dump(best_pipeline, "models/churn_pipeline.joblib")

    if best_run_id:
        mlflow.register_model(f"runs:/{best_run_id}/model", "churn-prediction-model")


if __name__ == "__main__":
    train_and_log()
