"""Pipeline Kedro: Optimización de Hiperparámetros"""
from kedro.pipeline import Pipeline, node
from .nodes import optimize_classification_hyperparameters, optimize_regression_hyperparameters


def create_pipeline(**kwargs) -> Pipeline:
    """Crea pipeline de optimización"""
    return Pipeline([
        node(
            optimize_classification_hyperparameters,
            inputs="cleaned_data",
            outputs="classification_optimization",
            name="optimize_classification_hyperparameters_node",
        ),
        node(
            optimize_regression_hyperparameters,
            inputs="cleaned_data",
            outputs="regression_optimization",
            name="optimize_regression_hyperparameters_node",
        ),
    ])
