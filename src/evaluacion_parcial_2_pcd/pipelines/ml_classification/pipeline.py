"""Pipeline Kedro: Modelos de Clasificación"""
from kedro.pipeline import Pipeline, node
from .nodes import prepare_classification_datasets, train_classification_bundle


def create_pipeline(**kwargs) -> Pipeline:
    """Crea pipeline de clasificación"""
    return Pipeline([
        node(
            prepare_classification_datasets,
            inputs="cleaned_data",
            outputs="classification_data",
            name="prepare_classification_data_node",
        ),
        node(
            train_classification_bundle,
            inputs="classification_data",
            outputs="classification_results",
            name="train_classification_bundle_node",
        ),
    ])
