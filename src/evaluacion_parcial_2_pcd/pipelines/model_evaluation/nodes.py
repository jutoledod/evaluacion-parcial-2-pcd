"""Nodos para evaluación con validación cruzada"""
from typing import Dict, Any
import pandas as pd
from evaluacion_parcial_2_pcd.data_preprocessing import prepare_classification_data, prepare_regression_data
from evaluacion_parcial_2_pcd.model_training import create_classification_pipelines, create_regression_pipelines
from evaluacion_parcial_2_pcd.model_evaluation import (
    compare_models_classification, compare_models_regression
)


def evaluate_classification_models(cleaned_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Evalúa modelos de clasificación con CV 5-Fold"""
    consultas = cleaned_data['consultas']
    examenes = cleaned_data['examenes']
    medicamentos = cleaned_data['medicamentos']
    
    X_scaled, y, _ = prepare_classification_data(consultas, examenes, medicamentos)
    
    pipelines = create_classification_pipelines()
    
    comparison = compare_models_classification(pipelines, X_scaled, y, cv=5)
    return comparison


def evaluate_regression_models(cleaned_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Evalúa modelos de regresión con CV 5-Fold"""
    consultas = cleaned_data['consultas']
    examenes = cleaned_data['examenes']
    medicamentos = cleaned_data['medicamentos']
    
    X_scaled, y, _ = prepare_regression_data(consultas, examenes, medicamentos)
    
    pipelines = create_regression_pipelines()
    
    comparison = compare_models_regression(pipelines, X_scaled, y, cv=5)
    return comparison
