"""Pipeline Kedro: Procesamiento de Datos"""
from kedro.pipeline import Pipeline, node
from .nodes import load_and_preprocess_data


def create_pipeline(**kwargs) -> Pipeline:
    """Crea pipeline de procesamiento de datos"""
    return Pipeline([
        node(
            load_and_preprocess_data,
            inputs=None,
            outputs="cleaned_data",
            name="load_and_preprocess_data_node",
        ),
    ])
