"""Pipeline Kedro: Modelos de Regresión"""
from kedro.pipeline import Pipeline, node
from .nodes import prepare_regression_datasets, train_regression_bundle


def create_pipeline(**kwargs) -> Pipeline:
    """Crea pipeline de regresión"""
    return Pipeline([
        node(
            prepare_regression_datasets,
            inputs="cleaned_data",
            outputs="regression_data",
            name="prepare_regression_data_node",
        ),
        node(
            train_regression_bundle,
            inputs="regression_data",
            outputs="regression_results",
            name="train_regression_bundle_node",
        ),
    ])
