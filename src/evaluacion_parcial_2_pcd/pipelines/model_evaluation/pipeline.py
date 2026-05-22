"""Pipeline Kedro: Evaluación de Modelos"""
from kedro.pipeline import Pipeline, node
from .nodes import evaluate_classification_models, evaluate_regression_models


def create_pipeline(**kwargs) -> Pipeline:
    """Crea pipeline de evaluación"""
    return Pipeline([
        node(
            evaluate_classification_models,
            inputs="cleaned_data",
            outputs="classification_evaluation",
            name="evaluate_classification_models_node",
        ),
        node(
            evaluate_regression_models,
            inputs="cleaned_data",
            outputs="regression_evaluation",
            name="evaluate_regression_models_node",
        ),
    ])
