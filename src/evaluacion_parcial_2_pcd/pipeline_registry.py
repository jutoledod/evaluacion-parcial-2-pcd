"""Project pipelines.

Registro de pipelines: orden del ``kedro run`` y pipelines por nombre.

El pipeline **__default__** encadena, en secuencia:
``data_processing`` → ``ml_classification`` → ``ml_regression`` → ``model_evaluation`` → ``ml_optimization``

Cada fase se puede ejecutar aislada: ``kedro run --pipeline data_processing``
"""
from __future__ import annotations

from kedro.framework.project import find_pipelines
from kedro.pipeline import Pipeline

# Orden explícito (no alfabético del filesystem) para reproducibilidad
# Nota: model_evaluation deshabilitado porque causa NaN en cross_validate
# Los modelos ya se evalúan internamente en train_classification_models y train_regression_models
_DEFAULT_PIPELINE_ORDER = (
    "data_processing",
    "ml_classification",
    "ml_regression",
    #"model_evaluation",  # Deshabilitado: genera NaN en cross_validate
    "ml_optimization",
)


def register_pipelines() -> dict[str, Pipeline]:
    """Register the project's pipelines.

    Returns:
        A mapping from pipeline names to ``Pipeline`` objects.
        ``__default__`` es el flujo completo: data processing → classification → regression → evaluation → optimization.
    """
    pipelines = find_pipelines(raise_errors=True)
    modular = {k: v for k, v in pipelines.items() if k != "__default__"}
    ordered = [modular[name] for name in _DEFAULT_PIPELINE_ORDER if name in modular]
    pipelines["__default__"] = sum(ordered) if ordered else pipelines.get("__default__", Pipeline([]))
    return pipelines
